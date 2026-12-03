"""Yemeni Sentiment AI v2 — SOTA 4-Core-Emotion Training Engine.

Implements competition-grade & ACL 2024-2026 NLP best practices while saving 100% native
Hugging Face `AutoModelForSequenceClassification` weights (zero custom-code lock-in!):

  1. Multi-Sample Dropout (5 parallel dropout masks -> mathematically identical to single head at eval!)
  2. Multi-Task Auxiliary Sub-Emotion Head (training-only 9-sub-emotion auxiliary supervision, lambda=0.20)
  3. R-Drop Regularization (bidirectional KL consistency across twin dropout forward passes)
  4. AWP (Adversarial Weight Perturbation on encoder weights starting epoch 2 for flat minima)
  5. EMA (Exponential Moving Average of model weights, decay=0.998, evaluated alongside raw weights)
  6. LLRD (Layer-wise Learning Rate Decay) + Differential Head LR + Cosine Schedule + FP16 + Dynamic Padding
  7. AUM (Area Under the Margin) per-sample training dynamics tracking for Train-only noise auditing
  8. Strict Validation-only model selection & Temperature Scaling calibration
"""

from __future__ import annotations

import gc
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.special import softmax
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

from src.evaluate import apply_temperature, compute_all_metrics, fit_temperature
from src.train import (
    LengthGroupedBatchSampler,
    build_llrd_optimizer_grouped_parameters,
    set_all_seeds,
)
from src.v2_dataset_builder import V2_EMOTION_LABELS, V2_SUB_EMOTION_LABELS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
V2_SPLITS_DIR = PROJECT_ROOT / "data" / "splits_v2"
V2_METRICS_DIR = PROJECT_ROOT / "experiments" / "v2_metrics"
V2_CKPT_DIR = PROJECT_ROOT / "experiments" / "v2_checkpoints"

if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")


@dataclass
class V2TrainConfig:
    run_name: str
    model_name: str = "UBC-NLP/MARBERTv2"
    text_col: str = "text_conservative"
    max_length: int = 128
    batch_size: int = 32
    eval_batch_size: int = 256
    grad_accum_steps: int = 1
    learning_rate: float = 3.0e-5
    head_lr_mult: float = 4.0
    llrd_decay: float = 0.93
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_epochs: int = 5
    early_stopping_patience: int = 2
    max_grad_norm: float = 1.0
    dropout: float = 0.15
    multi_sample_dropouts: int = 5
    label_smoothing: float = 0.03
    use_class_weights: bool = True
    class_weight_power: float = 0.25
    rdrop_alpha: float = 0.5
    aux_loss_weight: float = 0.20
    use_awp: bool = True
    awp_start_epoch: int = 1  # 0-indexed -> starts at Epoch 2
    awp_lr: float = 1e-4
    awp_eps: float = 1e-3
    use_ema: bool = True
    ema_decay: float = 0.995
    gradient_checkpointing: bool = False
    seed: int = 42
    fp16: bool = True
    use_sample_weights: bool = True
    eval_test: bool = True
    save_best_hf_model: bool = True


class V2TokenizedDataset(Dataset):
    """Pre-tokenized v2 dataset carrying primary 4-emotion label, auxiliary 9-sub-emotion label, sample weight & index."""

    def __init__(
        self,
        texts: list[str],
        labels: np.ndarray,
        sub_labels: np.ndarray,
        sample_weights: np.ndarray,
        tokenizer: Any,
        max_length: int,
    ) -> None:
        enc = tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
            padding=False,
            return_attention_mask=True,
        )
        self.input_ids = enc["input_ids"]
        self.attention_mask = enc["attention_mask"]
        self.token_type_ids = enc.get("token_type_ids", None)
        self.lengths = [len(x) for x in self.input_ids]
        self.labels = labels.astype(np.int64)
        self.sub_labels = sub_labels.astype(np.int64)
        self.sample_weights = sample_weights.astype(np.float32)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item: dict[str, Any] = {
            "idx": idx,
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": int(self.labels[idx]),
            "sub_labels": int(self.sub_labels[idx]),
            "sample_weight": float(self.sample_weights[idx]),
        }
        if self.token_type_ids is not None:
            item["token_type_ids"] = self.token_type_ids[idx]
        return item


class V2FastCollator:
    def __init__(self, pad_token_id: int, pad_to_multiple_of: int | None = 8) -> None:
        self.pad_token_id = int(pad_token_id if pad_token_id is not None else 0)
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        if self.pad_to_multiple_of and max_len % self.pad_to_multiple_of != 0:
            max_len = ((max_len // self.pad_to_multiple_of) + 1) * self.pad_to_multiple_of
        bs = len(features)
        input_ids = torch.full((bs, max_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bs, max_len), dtype=torch.long)
        has_tti = "token_type_ids" in features[0]
        token_type_ids = torch.zeros((bs, max_len), dtype=torch.long) if has_tti else None
        labels = torch.empty(bs, dtype=torch.long)
        sub_labels = torch.empty(bs, dtype=torch.long)
        sample_weights = torch.empty(bs, dtype=torch.float32)
        indices = torch.empty(bs, dtype=torch.long)

        for i, f in enumerate(features):
            l = len(f["input_ids"])
            input_ids[i, :l] = torch.as_tensor(f["input_ids"], dtype=torch.long)
            attention_mask[i, :l] = 1
            if has_tti:
                token_type_ids[i, :l] = torch.as_tensor(f["token_type_ids"], dtype=torch.long)
            labels[i] = f["labels"]
            sub_labels[i] = f["sub_labels"]
            sample_weights[i] = f["sample_weight"]
            indices[i] = f["idx"]

        batch: dict[str, torch.Tensor] = {
            "idx": indices,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "sub_labels": sub_labels,
            "sample_weight": sample_weights,
        }
        if has_tti and token_type_ids is not None:
            batch["token_type_ids"] = token_type_ids
        return batch


class AWP:
    """Adversarial Weight Perturbation (Wu et al., NeurIPS) targeting encoder weights for flatter minima."""

    def __init__(self, model: nn.Module, adv_lr: float = 1e-4, adv_eps: float = 1e-3) -> None:
        self.model = model
        self.adv_lr = adv_lr
        self.adv_eps = adv_eps
        self.backup: dict[str, torch.Tensor] = {}
        self.backup_eps: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    def attack_step(self) -> None:
        eps = 1e-6
        for name, param in self.model.named_parameters():
            if param.requires_grad and param.grad is not None and "weight" in name and "LayerNorm" not in name and "embeddings" not in name:
                norm_g = torch.norm(param.grad)
                norm_w = torch.norm(param.data.detach())
                if norm_g != 0 and not torch.isnan(norm_g):
                    self.backup[name] = param.data.clone()
                    r_at = self.adv_lr * param.grad / (norm_g + eps) * (norm_w + eps)
                    param.data.add_(r_at)
                    # Project within adv_eps ball around original weights
                    min_w = self.backup[name] - self.adv_eps * self.backup[name].abs().clamp(min=1e-4)
                    max_w = self.backup[name] + self.adv_eps * self.backup[name].abs().clamp(min=1e-4)
                    param.data = torch.min(torch.max(param.data, min_w), max_w)

    def restore(self) -> None:
        for name, param in self.model.named_parameters():
            if name in self.backup:
                param.data = self.backup[name]
        self.backup.clear()


class ModelEMA:
    """Exponential Moving Average of model parameters for smoother, better-generalizing checkpoints."""

    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
        self.decay = decay
        self.shadow: dict[str, torch.Tensor] = {
            k: v.detach().clone().float()
            for k, v in model.state_dict().items()
            if v.dtype.is_floating_point
        }
        self.backup: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(self.decay).add_(v.detach().float(), alpha=1.0 - self.decay)

    def apply_shadow(self, model: nn.Module) -> None:
        self.backup = {}
        sd = model.state_dict()
        for k, shadow_v in self.shadow.items():
            self.backup[k] = sd[k].detach().clone()
            sd[k].copy_(shadow_v.to(sd[k].dtype))

    def restore(self, model: nn.Module) -> None:
        sd = model.state_dict()
        for k, orig_v in self.backup.items():
            sd[k].copy_(orig_v)
        self.backup.clear()


def forward_with_msd_and_aux(
    model: AutoModelForSequenceClassification,
    aux_head: nn.Linear,
    msd_dropouts: nn.ModuleList,
    inputs: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Forward pass through native HF encoder with Multi-Sample Dropout on `model.classifier` + training-only aux head.

    At eval time (`model.eval()`), standard `model(**inputs).logits` is 100% mathematically equivalent!
    """
    base_prefix = getattr(model, "base_model_prefix", "bert")
    encoder = getattr(model, base_prefix)
    enc_out = encoder(**inputs)

    if hasattr(model, "pooler") and model.pooler is not None:
        # DeBERTa-v2/v3 uses ContextPooler on last_hidden_state
        pooled = model.pooler(enc_out.last_hidden_state)
    elif getattr(enc_out, "pooler_output", None) is not None:
        # BERT / RoBERTa-with-pooler
        pooled = enc_out.pooler_output
    else:
        pooled = enc_out.last_hidden_state[:, 0]

    # Multi-sample dropout applied to native `model.classifier`
    logits_main = sum(model.classifier(dp(pooled)) for dp in msd_dropouts) / len(msd_dropouts)
    logits_aux = aux_head(msd_dropouts[0](pooled))
    return logits_main, logits_aux


def compute_weighted_ce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    sample_weights: torch.Tensor | None = None,
    class_weights: torch.Tensor | None = None,
    label_smoothing: float = 0.03,
) -> torch.Tensor:
    per_sample = F.cross_entropy(
        logits,
        targets,
        weight=class_weights,
        label_smoothing=label_smoothing,
        reduction="none",
    )
    if sample_weights is not None:
        per_sample = per_sample * sample_weights
        return per_sample.sum() / sample_weights.sum().clamp(min=1e-6)
    return per_sample.mean()


def symmetric_kl_loss(logits1: torch.Tensor, logits2: torch.Tensor) -> torch.Tensor:
    p1_log = F.log_softmax(logits1, dim=-1)
    p2_log = F.log_softmax(logits2, dim=-1)
    p1 = torch.exp(p1_log)
    p2 = torch.exp(p2_log)
    return 0.5 * (F.kl_div(p1_log, p2, reduction="batchmean") + F.kl_div(p2_log, p1, reduction="batchmean"))


@torch.no_grad()
def predict_v2_logits(
    model: nn.Module,
    ds: V2TokenizedDataset,
    collator: V2FastCollator,
    batch_size: int,
    device: torch.device,
    use_fp16: bool,
) -> tuple[np.ndarray, float]:
    model.eval()
    order = np.argsort(ds.lengths)
    sorted_subset = torch.utils.data.Subset(ds, order.tolist())
    loader = DataLoader(sorted_subset, batch_size=batch_size, shuffle=False, collate_fn=collator, num_workers=2, pin_memory=True)
    logits_list = []
    t0 = time.perf_counter()
    for batch in loader:
        for drop_k in ("idx", "labels", "sub_labels", "sample_weight"):
            batch.pop(drop_k, None)
        inputs = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.amp.autocast("cuda", enabled=use_fp16):
            out = model(**inputs).logits
        logits_list.append(out.float().cpu().numpy())
    elapsed = time.perf_counter() - t0
    sorted_logits = np.concatenate(logits_list, axis=0)
    restored = np.empty_like(sorted_logits)
    restored[order] = sorted_logits
    return restored, elapsed


def train_v2_model(
    cfg: V2TrainConfig,
    train_df_override: pd.DataFrame | None = None,
    val_df_override: pd.DataFrame | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Train a single v2 SOTA 4-Core-Emotion model with Multi-Sample Dropout, Multi-Task Aux, R-Drop, AWP & EMA."""
    run_dir = V2_METRICS_DIR / cfg.run_name
    ckpt_dir = V2_CKPT_DIR / cfg.run_name
    best_model_dir = ckpt_dir / "best_model"
    summary_path = run_dir / "summary.json"

    if summary_path.exists() and not overwrite and train_df_override is None:
        existing = json.loads(summary_path.read_text(encoding="utf-8"))
        has_val = (run_dir / "val_logits.npy").exists()
        has_test = (not cfg.eval_test) or ((run_dir / "test_logits.npy").exists() and "test_metrics_calibrated" in existing)
        has_ckpt = (not cfg.save_best_hf_model) or (best_model_dir / "config.json").exists()
        if has_val and has_test and has_ckpt:
            print(f"[SKIP V2] Completed run found at {summary_path} (val_macro_f1={existing['best_val_macro_f1']:.4f})")
            return existing

    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    set_all_seeds(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # DeBERTa-v3 often has FP16 overflow on T4 unless carefully handled; allow fp16 with GradScaler, fallback cleanly if needed
    use_fp16 = bool(cfg.fp16 and device.type == "cuda" and "deberta" not in cfg.model_name.lower())

    train_df = train_df_override if train_df_override is not None else pd.read_parquet(V2_SPLITS_DIR / "train.parquet")
    val_df = val_df_override if val_df_override is not None else pd.read_parquet(V2_SPLITS_DIR / "val.parquet")
    test_df = pd.read_parquet(V2_SPLITS_DIR / "test.parquet") if cfg.eval_test else None
    test_all4e_df = pd.read_parquet(V2_SPLITS_DIR / "test_all4e.parquet") if cfg.eval_test else None

    label2id = {lbl: i for i, lbl in enumerate(V2_EMOTION_LABELS)}
    id2label = {i: lbl for lbl, i in label2id.items()}
    num_classes = len(V2_EMOTION_LABELS)
    num_sub_classes = len(V2_SUB_EMOTION_LABELS)

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    cfg_kwargs: dict[str, Any] = {
        "num_labels": num_classes,
        "id2label": id2label,
        "label2id": label2id,
        "hidden_dropout_prob": cfg.dropout,
        "attention_probs_dropout_prob": cfg.dropout,
    }
    model_cfg = AutoConfig.from_pretrained(cfg.model_name, **cfg_kwargs)
    if hasattr(model_cfg, "classifier_dropout"):
        model_cfg.classifier_dropout = cfg.dropout
    if hasattr(model_cfg, "cls_dropout"):
        model_cfg.cls_dropout = cfg.dropout

    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            cfg.model_name,
            config=model_cfg,
            attn_implementation="sdpa" if "deberta" not in cfg.model_name.lower() else "eager",
            ignore_mismatched_sizes=True,
        )
    except Exception:
        model = AutoModelForSequenceClassification.from_pretrained(
            cfg.model_name, config=model_cfg, ignore_mismatched_sizes=True
        )

    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    model.to(device)
    hidden_size = int(getattr(model_cfg, "hidden_size", 768))
    aux_head = nn.Linear(hidden_size, num_sub_classes).to(device)
    msd_dropouts = nn.ModuleList(
        [nn.Dropout(cfg.dropout + 0.05 * i) for i in range(cfg.multi_sample_dropouts)]
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())

    tr_sw = (
        train_df["sample_weight"].to_numpy(dtype=np.float32)
        if (cfg.use_sample_weights and "sample_weight" in train_df.columns)
        else np.ones(len(train_df), dtype=np.float32)
    )
    va_sw = np.ones(len(val_df), dtype=np.float32)

    train_ds = V2TokenizedDataset(
        train_df[cfg.text_col].astype(str).tolist(),
        train_df["v2_label_id"].to_numpy(),
        train_df["v2_sub_label_id"].to_numpy(),
        tr_sw,
        tokenizer,
        cfg.max_length,
    )
    val_ds = V2TokenizedDataset(
        val_df[cfg.text_col].astype(str).tolist(),
        val_df["v2_label_id"].to_numpy(),
        val_df["v2_sub_label_id"].to_numpy(),
        va_sw,
        tokenizer,
        cfg.max_length,
    )
    collator = V2FastCollator(pad_token_id=tokenizer.pad_token_id, pad_to_multiple_of=8 if use_fp16 else None)
    batch_sampler = LengthGroupedBatchSampler(train_ds.lengths, batch_size=cfg.batch_size, megabatch_mult=100)
    train_loader = DataLoader(
        train_ds,
        batch_sampler=batch_sampler,
        collate_fn=collator,
        num_workers=2,
        pin_memory=True,
        persistent_workers=True,
    )

    class_weights = None
    if cfg.use_class_weights:
        counts = np.bincount(train_df["v2_label_id"].to_numpy(), minlength=num_classes).astype(np.float64).clip(min=1.0)
        inv = (counts.sum() / (num_classes * counts)) ** cfg.class_weight_power
        inv = inv / inv.mean()
        class_weights = torch.tensor(inv, dtype=torch.float32, device=device)

    opt_params = build_llrd_optimizer_grouped_parameters(
        model,
        base_lr=cfg.learning_rate,
        head_lr_mult=cfg.head_lr_mult,
        llrd_decay=cfg.llrd_decay,
        weight_decay=cfg.weight_decay,
    )
    opt_params.append({"params": list(aux_head.parameters()), "lr": cfg.learning_rate * cfg.head_lr_mult, "weight_decay": cfg.weight_decay})

    optimizer = torch.optim.AdamW(opt_params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay, fused=(device.type == "cuda"))
    steps_per_epoch = math.ceil(len(train_loader) / cfg.grad_accum_steps)
    total_steps = steps_per_epoch * cfg.max_epochs
    warmup_steps = int(total_steps * cfg.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    awp = AWP(model, adv_lr=cfg.awp_lr, adv_eps=cfg.awp_eps) if cfg.use_awp else None
    ema = ModelEMA(model, decay=cfg.ema_decay) if cfg.use_ema else None

    # Track AUM (Area Under the Margin) per training sample across epochs
    aum_sum = np.zeros(len(train_df), dtype=np.float64)
    aum_count = np.zeros(len(train_df), dtype=np.int32)

    best_val_macro_f1 = -1.0
    best_val_acc = -1.0
    best_epoch = -1
    best_source = "raw"
    patience_counter = 0
    best_val_logits = None
    history = []
    t_start = time.perf_counter()

    print(
        f"[V2 TRAIN] {cfg.run_name} | model={cfg.model_name} | n_train={len(train_df):,} | n_val={len(val_df):,} | "
        f"lr={cfg.learning_rate} | bs={cfg.batch_size}x{cfg.grad_accum_steps} | fp16={use_fp16} | "
        f"R-Drop={cfg.rdrop_alpha} | Aux={cfg.aux_loss_weight} | AWP={cfg.use_awp} | EMA={cfg.use_ema}"
    )

    for epoch in range(cfg.max_epochs):
        model.train()
        aux_head.train()
        ep_t0 = time.perf_counter()
        ep_loss_sum = 0.0
        n_batches = 0
        optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(train_loader, 1):
            idxs = batch.pop("idx").numpy()
            labels = batch.pop("labels").to(device, non_blocking=True)
            sub_labels = batch.pop("sub_labels").to(device, non_blocking=True)
            sw = batch.pop("sample_weight").to(device, non_blocking=True)
            inputs = {k: v.to(device, non_blocking=True) for k, v in batch.items()}

            with torch.amp.autocast("cuda", enabled=use_fp16):
                logits1, aux1 = forward_with_msd_and_aux(model, aux_head, msd_dropouts, inputs)
                ce1 = compute_weighted_ce(logits1, labels, sw, class_weights, cfg.label_smoothing)
                aux_loss = F.cross_entropy(aux1, sub_labels, label_smoothing=0.02)

                if cfg.rdrop_alpha > 0.0:
                    logits2, aux2 = forward_with_msd_and_aux(model, aux_head, msd_dropouts, inputs)
                    ce2 = compute_weighted_ce(logits2, labels, sw, class_weights, cfg.label_smoothing)
                    kl = symmetric_kl_loss(logits1, logits2)
                    loss_main = 0.5 * (ce1 + ce2) + cfg.rdrop_alpha * kl
                    aux_loss = 0.5 * (aux_loss + F.cross_entropy(aux2, sub_labels, label_smoothing=0.02))
                else:
                    loss_main = ce1

                loss = (loss_main + cfg.aux_loss_weight * aux_loss) / cfg.grad_accum_steps

            scaler.scale(loss).backward()

            # Track AUM margins on logits1
            with torch.no_grad():
                l_np = logits1.detach().float().cpu().numpy()
                y_np = labels.detach().cpu().numpy()
                true_l = l_np[np.arange(len(y_np)), y_np]
                masked = l_np.copy()
                masked[np.arange(len(y_np)), y_np] = -1e9
                max_other = masked.max(axis=1)
                aum_sum[idxs] += (true_l - max_other)
                aum_count[idxs] += 1

            # AWP adversarial weight perturbation step (starting at awp_start_epoch)
            if awp is not None and epoch >= cfg.awp_start_epoch and (step % cfg.grad_accum_steps == 0 or step == len(train_loader)):
                scaler.unscale_(optimizer)
                awp.attack_step()
                with torch.amp.autocast("cuda", enabled=use_fp16):
                    logits_adv, _ = forward_with_msd_and_aux(model, aux_head, msd_dropouts, inputs)
                    loss_adv = compute_weighted_ce(logits_adv, labels, sw, class_weights, cfg.label_smoothing) / cfg.grad_accum_steps
                scaler.scale(loss_adv).backward()
                awp.restore()

            ep_loss_sum += float(loss.detach().item()) * cfg.grad_accum_steps
            n_batches += 1

            if step % cfg.grad_accum_steps == 0 or step == len(train_loader):
                if awp is None or epoch < cfg.awp_start_epoch:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(aux_head.parameters()), cfg.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                if ema is not None:
                    ema.update(model)

        # Evaluate raw model on Validation
        val_y = val_df["v2_label_id"].to_numpy()
        val_logits_raw, _ = predict_v2_logits(model, val_ds, collator, cfg.eval_batch_size, device, use_fp16)
        m_raw = compute_all_metrics(val_y, softmax(val_logits_raw, axis=1), label_names=V2_EMOTION_LABELS)

        # Also evaluate EMA weights on Validation and pick whichever is stronger on Val Macro F1
        chosen_logits = val_logits_raw
        chosen_metrics = m_raw
        chosen_src = "raw"
        if ema is not None and epoch >= 1:
            ema.apply_shadow(model)
            val_logits_ema, _ = predict_v2_logits(model, val_ds, collator, cfg.eval_batch_size, device, use_fp16)
            m_ema = compute_all_metrics(val_y, softmax(val_logits_ema, axis=1), label_names=V2_EMOTION_LABELS)
            if m_ema["macro_f1"] > m_raw["macro_f1"]:
                chosen_logits = val_logits_ema
                chosen_metrics = m_ema
                chosen_src = "ema"
            else:
                ema.restore(model)

        ep_s = time.perf_counter() - ep_t0
        val_mf1 = chosen_metrics["macro_f1"]
        val_acc = chosen_metrics["accuracy"]
        history.append(
            {
                "epoch": epoch + 1,
                "source": chosen_src,
                "train_loss": round(ep_loss_sum / max(n_batches, 1), 4),
                "val_macro_f1": round(val_mf1, 4),
                "val_accuracy": round(val_acc, 4),
                "val_mcc": round(chosen_metrics["mcc"], 4),
                "val_ece": round(chosen_metrics["ece"], 4),
                "epoch_seconds": round(ep_s, 1),
            }
        )
        print(
            f"  Ep {epoch + 1}/{cfg.max_epochs} ({ep_s:.1f}s, {chosen_src}) | loss={history[-1]['train_loss']:.4f} | "
            f"val_acc={val_acc:.4f} | val_macro_f1={val_mf1:.4f} | val_mcc={chosen_metrics['mcc']:.4f} | ece={chosen_metrics['ece']:.4f}"
        )

        # Model selection strictly on Validation Macro F1 (tie-break by Val Acc)
        if (val_mf1 > best_val_macro_f1) or (abs(val_mf1 - best_val_macro_f1) < 1e-5 and val_acc > best_val_acc):
            best_val_macro_f1 = val_mf1
            best_val_acc = val_acc
            best_epoch = epoch + 1
            best_source = chosen_src
            patience_counter = 0
            best_val_logits = chosen_logits
            np.save(run_dir / "val_logits.npy", chosen_logits.astype(np.float32))
            if cfg.save_best_hf_model:
                best_model_dir.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(best_model_dir)
                tokenizer.save_pretrained(best_model_dir)
        else:
            patience_counter += 1

        # Restore raw weights if EMA shadow was kept active during saving
        if chosen_src == "ema" and ema is not None:
            ema.restore(model)

        if patience_counter >= cfg.early_stopping_patience:
            print(f"  [EARLY STOP] best_val_macro_f1={best_val_macro_f1:.4f} (acc={best_val_acc:.4f}) at ep {best_epoch}")
            break

    total_s = time.perf_counter() - t_start
    aum_scores = (aum_sum / np.maximum(aum_count, 1)).astype(np.float32)
    np.save(run_dir / "train_aum_scores.npy", aum_scores)

    # Fit Temperature Scaling strictly on Validation logits
    val_y = val_df["v2_label_id"].to_numpy()
    temp = fit_temperature(best_val_logits, val_y)
    val_m_raw = compute_all_metrics(val_y, softmax(best_val_logits, axis=1), label_names=V2_EMOTION_LABELS)
    val_m_cal = compute_all_metrics(val_y, apply_temperature(best_val_logits, temp), label_names=V2_EMOTION_LABELS)

    summary: dict[str, Any] = {
        "config": asdict(cfg),
        "total_params": int(total_params),
        "best_epoch": int(best_epoch),
        "best_source": best_source,
        "best_val_macro_f1": round(float(best_val_macro_f1), 4),
        "best_val_accuracy": round(float(best_val_acc), 4),
        "temperature": round(float(temp), 4),
        "total_train_seconds": round(float(total_s), 1),
        "history": history,
        "val_metrics_raw": {k: v for k, v in val_m_raw.items() if k != "confusion_matrix"},
        "val_metrics_calibrated": {k: v for k, v in val_m_cal.items() if k != "confusion_matrix"},
    }

    if cfg.eval_test and test_df is not None and cfg.save_best_hf_model and best_model_dir.exists():
        del model, aux_head, ema
        gc.collect()
        torch.cuda.empty_cache()
        model = AutoModelForSequenceClassification.from_pretrained(best_model_dir).to(device)

        # 1. Isolated StrictPure Test Set (100% coverage)
        test_ds = V2TokenizedDataset(
            test_df[cfg.text_col].astype(str).tolist(),
            test_df["v2_label_id"].to_numpy(),
            test_df["v2_sub_label_id"].to_numpy(),
            np.ones(len(test_df), dtype=np.float32),
            tokenizer,
            cfg.max_length,
        )
        test_logits, test_s = predict_v2_logits(model, test_ds, collator, cfg.eval_batch_size, device, use_fp16)
        np.save(run_dir / "test_logits.npy", test_logits.astype(np.float32))
        test_y = test_df["v2_label_id"].to_numpy()
        tm_raw = compute_all_metrics(test_y, softmax(test_logits, axis=1), label_names=V2_EMOTION_LABELS)
        tm_cal = compute_all_metrics(test_y, apply_temperature(test_logits, temp), label_names=V2_EMOTION_LABELS)
        summary["test_infer_seconds"] = round(float(test_s), 2)
        summary["test_samples_per_sec"] = round(len(test_df) / max(test_s, 1e-6), 1)
        summary["test_metrics_raw"] = tm_raw
        summary["test_metrics_calibrated"] = tm_cal

        # 2. Isolated All-4E Test Set (including cross-class multi-emotion texts, for full transparency!)
        if test_all4e_df is not None:
            t_all_ds = V2TokenizedDataset(
                test_all4e_df[cfg.text_col].astype(str).tolist(),
                test_all4e_df["v2_label_id"].to_numpy(),
                test_all4e_df["v2_sub_label_id"].to_numpy(),
                np.ones(len(test_all4e_df), dtype=np.float32),
                tokenizer,
                cfg.max_length,
            )
            t_all_logits, _ = predict_v2_logits(model, t_all_ds, collator, cfg.eval_batch_size, device, use_fp16)
            np.save(run_dir / "test_all4e_logits.npy", t_all_logits.astype(np.float32))
            tm_all = compute_all_metrics(
                test_all4e_df["v2_label_id"].to_numpy(),
                apply_temperature(t_all_logits, temp),
                label_names=V2_EMOTION_LABELS,
            )
            summary["test_all4e_metrics_calibrated"] = {k: v for k, v in tm_all.items() if k != "confusion_matrix"}

        print(
            f"  [V2 TEST] {cfg.run_name} | StrictPure Acc={tm_cal['accuracy']:.4f} | MacroF1={tm_cal['macro_f1']:.4f} | "
            f"MCC={tm_cal['mcc']:.4f} | ECE={tm_cal['ece']:.4f} | All4E Acc={summary.get('test_all4e_metrics_calibrated', {}).get('accuracy', 0):.4f}"
        )

    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary
