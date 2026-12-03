"""Phases 6, 7, 8 & 10: Professional Resumable Training Engine for Yemeni Sentiment Models.

Supports:
- Full Fine-Tuning with Layer-wise LR Decay (LLRD) & Differential Classification Head LR
- PEFT LoRA Fine-Tuning
- Gradual Unfreezing / Bottom-Layer Freezing
- Loss Functions: cross_entropy, label_smoothing, weighted_ce, focal
- Controlled WeightedRandomSampler option
- Dynamic Padding (pad_to_multiple_of=8) + FP16 Mixed Precision + Gradient Accumulation + Clipping
- Full Checkpoint Resumption (model, optimizer, scheduler, GradScaler, RNG states, best metric)
- Strictly Validation-only model selection & Temperature Scaling calibration
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model
from scipy.special import softmax
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_cosine_schedule_with_warmup,
    get_linear_schedule_with_warmup,
)

from src.constants import CANONICAL_LABELS
from src.evaluate import apply_temperature, compute_all_metrics, fit_temperature

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"

# Enable cuDNN autotuner and fast matmul kernels globally
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

# In-RAM tokenization cache to avoid re-tokenizing 51k texts across repeated runs of the same model
_DATASET_CACHE: dict[tuple[str, str, int, str, float, int], Any] = {}


@dataclass
class TrainConfig:
    run_name: str
    model_name: str = "faisalq/SaudiBERT"
    text_col: str = "text_conservative"
    max_length: int = 128
    batch_size: int = 64
    eval_batch_size: int = 512
    grad_accum_steps: int = 1
    learning_rate: float = 3.5e-5
    head_lr_mult: float = 5.0
    llrd_decay: float = 0.95
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    scheduler: str = "cosine"
    max_epochs: int = 5
    early_stopping_patience: int = 2
    max_grad_norm: float = 1.0
    dropout: float = 0.1
    loss_type: str = "cross_entropy"  # cross_entropy | label_smoothing | weighted_ce | focal
    label_smoothing: float = 0.05
    focal_gamma: float = 2.0
    class_weight_power: float = 0.5
    use_weighted_sampler: bool = False
    ft_mode: str = "full"  # full | lora | gradual_unfreeze | freeze_bottom_6
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.1
    gradient_checkpointing: bool = False
    seed: int = 42
    fp16: bool = True
    eval_test: bool = False
    resume: str = "auto"  # none | auto | last
    save_best_hf_model: bool = True
    save_resume_ckpt: bool = True
    train_subset_frac: float = 1.0  # < 1.0 only if explicitly used for fast smoke tests
    stop_after_epoch: int | None = None  # For testing exact checkpoint resumption after N epochs


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"].cpu().to(torch.uint8))
    if torch.cuda.is_available() and "torch_cuda" in state:
        torch.cuda.set_rng_state_all([t.cpu().to(torch.uint8) for t in state["torch_cuda"]])


class TokenizedSentimentDataset(Dataset):
    """Pre-tokenized dataset returning unpadded variable-length tensors for Dynamic Padding."""

    def __init__(self, texts: list[str], labels: np.ndarray, tokenizer: Any, max_length: int) -> None:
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

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item: dict[str, Any] = {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": int(self.labels[idx]),
        }
        if self.token_type_ids is not None:
            item["token_type_ids"] = self.token_type_ids[idx]
        return item


class FastTensorCollator:
    """Zero-overhead PyTorch C++ tensor collator (replaces slow Python HF DataCollatorWithPadding)."""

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

        for i, f in enumerate(features):
            l = len(f["input_ids"])
            input_ids[i, :l] = torch.as_tensor(f["input_ids"], dtype=torch.long)
            attention_mask[i, :l] = 1
            if has_tti:
                token_type_ids[i, :l] = torch.as_tensor(f["token_type_ids"], dtype=torch.long)
            labels[i] = f["labels"]

        batch: dict[str, torch.Tensor] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }
        if has_tti and token_type_ids is not None:
            batch["token_type_ids"] = token_type_ids
        return batch


class LengthGroupedBatchSampler(torch.utils.data.Sampler[list[int]]):
    """Megabatch length-grouped batch sampler (tight buckets with megabatch_mult=200 for minimal padding waste)."""

    def __init__(
        self,
        lengths: list[int],
        batch_size: int,
        megabatch_mult: int = 200,
        weights: np.ndarray | None = None,
    ) -> None:
        self.lengths = lengths
        self.batch_size = batch_size
        self.megabatch_size = batch_size * megabatch_mult
        self.weights = weights

    def __iter__(self):
        n = len(self.lengths)
        if self.weights is not None:
            p = self.weights / self.weights.sum()
            indices = np.random.choice(n, size=n, replace=True, p=p).tolist()
        else:
            indices = torch.randperm(n).tolist()

        batches: list[list[int]] = []
        for start in range(0, n, self.megabatch_size):
            mega = indices[start : start + self.megabatch_size]
            mega.sort(key=lambda i: self.lengths[i], reverse=True)
            for b_start in range(0, len(mega), self.batch_size):
                batches.append(mega[b_start : b_start + self.batch_size])
        random.shuffle(batches)
        yield from batches

    def __len__(self) -> int:
        return math.ceil(len(self.lengths) / self.batch_size)


class MultiClassFocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, weight: torch.Tensor | None = None) -> None:
        super().__init__()
        self.gamma = gamma
        self.register_buffer("weight", weight if weight is not None else None)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        log_pt = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        focal_weight = (1.0 - pt).pow(self.gamma)
        loss = -focal_weight * log_pt
        if self.weight is not None:
            w = self.weight.to(logits.device)[targets]
            loss = loss * w
        return loss.mean()


def compute_class_weights(labels: np.ndarray, num_classes: int, power: float = 0.5) -> torch.Tensor:
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64).clip(min=1.0)
    inv = (len(labels) / (num_classes * counts)) ** power
    inv = inv / inv.mean()  # Normalize mean weight to 1.0 for stable LR scale
    return torch.tensor(inv, dtype=torch.float32)


def build_criterion(cfg: TrainConfig, train_labels: np.ndarray, num_classes: int, device: torch.device) -> nn.Module:
    if cfg.loss_type == "cross_entropy":
        return nn.CrossEntropyLoss()
    if cfg.loss_type == "label_smoothing":
        return nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    if cfg.loss_type == "weighted_ce":
        w = compute_class_weights(train_labels, num_classes, power=cfg.class_weight_power).to(device)
        return nn.CrossEntropyLoss(weight=w)
    if cfg.loss_type == "focal":
        w = (
            compute_class_weights(train_labels, num_classes, power=cfg.class_weight_power).to(device)
            if cfg.class_weight_power > 0
            else None
        )
        return MultiClassFocalLoss(gamma=cfg.focal_gamma, weight=w)
    raise ValueError(f"Unknown loss_type: {cfg.loss_type}")


def build_llrd_optimizer_grouped_parameters(
    model: nn.Module,
    base_lr: float,
    head_lr_mult: float,
    llrd_decay: float,
    weight_decay: float,
) -> list[dict[str, Any]]:
    """Construct AdamW parameter groups with Layer-wise LR Decay + Differential Head LR."""
    no_decay = ("bias", "LayerNorm.bias", "LayerNorm.weight", "layer_norm.bias", "layer_norm.weight")

    # Detect number of transformer layers
    num_layers = getattr(model.config, "num_hidden_layers", 12)
    groups: dict[tuple[float, float], list[torch.nn.Parameter]] = {}

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        wd = 0.0 if any(nd in name for nd in no_decay) else weight_decay

        if any(k in name for k in ("classifier", "pooler", "score", "out_proj")):
            lr = base_lr * head_lr_mult
        elif "embeddings" in name:
            lr = base_lr * (llrd_decay ** (num_layers + 1))
        elif "encoder.layer." in name or "transformer.layer." in name:
            # Extract layer index
            parts = name.split(".")
            layer_idx = 0
            for i, p in enumerate(parts):
                if p == "layer" and i + 1 < len(parts) and parts[i + 1].isdigit():
                    layer_idx = int(parts[i + 1])
                    break
            lr = base_lr * (llrd_decay ** (num_layers - layer_idx))
        else:
            lr = base_lr

        key = (round(lr, 12), wd)
        groups.setdefault(key, []).append(param)

    return [{"params": params, "lr": lr, "weight_decay": wd} for (lr, wd), params in groups.items()]


def apply_freeze_schedule(model: nn.Module, ft_mode: str, epoch: int) -> None:
    """Apply layer freezing or gradual unfreezing cleanly."""
    if ft_mode == "full" or ft_mode == "lora":
        return
    num_layers = getattr(model.config, "num_hidden_layers", 12)
    for name, param in model.named_parameters():
        if any(k in name for k in ("classifier", "pooler")):
            param.requires_grad = True
            continue
        if ft_mode == "freeze_bottom_6":
            if "embeddings" in name:
                param.requires_grad = False
            elif ".layer." in name:
                idx = int(name.split(".layer.")[1].split(".")[0])
                param.requires_grad = idx >= 6
            else:
                param.requires_grad = True
        elif ft_mode == "gradual_unfreeze":
            # Epoch 0: head + top 2 layers; Epoch 1: top 6 layers; Epoch 2+: all layers
            if epoch == 0:
                if ".layer." in name:
                    idx = int(name.split(".layer.")[1].split(".")[0])
                    param.requires_grad = idx >= (num_layers - 2)
                else:
                    param.requires_grad = False
            elif epoch == 1:
                if ".layer." in name:
                    idx = int(name.split(".layer.")[1].split(".")[0])
                    param.requires_grad = idx >= (num_layers // 2)
                else:
                    param.requires_grad = False
            else:
                param.requires_grad = True


@torch.no_grad()
def predict_logits(
    model: nn.Module,
    dataset: TokenizedSentimentDataset,
    collator: Any,
    batch_size: int,
    device: torch.device,
    use_fp16: bool,
) -> tuple[np.ndarray, float]:
    """Length-sorted dynamic-padded inference (4-5x faster on GPU, exact original row order restored)."""
    model.eval()
    order = np.argsort(dataset.lengths)[::-1].tolist()
    sorted_batches = [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
    loader = DataLoader(
        dataset,
        batch_sampler=sorted_batches,
        collate_fn=collator,
        num_workers=2,
        pin_memory=True,
        prefetch_factor=4,
    )
    all_logits = []
    t0 = time.perf_counter()
    for batch in loader:
        inputs = {k: v.to(device, non_blocking=True) for k, v in batch.items() if k != "labels"}
        with torch.amp.autocast("cuda", enabled=use_fp16 and device.type == "cuda"):
            out = model(**inputs)
        all_logits.append(out.logits.float().cpu().numpy())
    elapsed = time.perf_counter() - t0
    sorted_logits = np.concatenate(all_logits, axis=0)
    restored = np.empty_like(sorted_logits)
    restored[order] = sorted_logits
    return restored, elapsed


def inspect_model_and_tokenizer(model_name: str, train_texts: list[str]) -> dict[str, Any]:
    """Audit base model architecture, tokenizer vocab, and token length distribution on Train."""
    cfg = AutoConfig.from_pretrained(model_name)
    tok = AutoTokenizer.from_pretrained(model_name)
    enc = tok(train_texts, truncation=False, padding=False)
    lens = np.array([len(x) for x in enc["input_ids"]], dtype=np.int32)
    return {
        "model_name": model_name,
        "model_type": getattr(cfg, "model_type", None),
        "vocab_size": int(getattr(cfg, "vocab_size", len(tok))),
        "max_position_embeddings": int(getattr(cfg, "max_position_embeddings", 512)),
        "num_hidden_layers": int(getattr(cfg, "num_hidden_layers", 12)),
        "hidden_size": int(getattr(cfg, "hidden_size", 768)),
        "num_attention_heads": int(getattr(cfg, "num_attention_heads", 12)),
        "tokenizer_class": tok.__class__.__name__,
        "train_token_length_stats": {
            "min": int(lens.min()),
            "p50": int(np.percentile(lens, 50)),
            "p75": int(np.percentile(lens, 75)),
            "p90": int(np.percentile(lens, 90)),
            "p95": int(np.percentile(lens, 95)),
            "p99": int(np.percentile(lens, 99)),
            "max": int(lens.max()),
            "pct_le_64": round(float((lens <= 64).mean() * 100), 2),
            "pct_le_128": round(float((lens <= 128).mean() * 100), 2),
            "pct_le_192": round(float((lens <= 192).mean() * 100), 2),
            "pct_le_256": round(float((lens <= 256).mean() * 100), 2),
        },
    }


def train_and_evaluate(cfg: TrainConfig, overwrite: bool = False) -> dict[str, Any]:
    """Run a complete, resumable training + validation (+ optional test) experiment."""
    run_dir = EXPERIMENTS_DIR / "metrics" / cfg.run_name
    ckpt_dir = EXPERIMENTS_DIR / "checkpoints" / cfg.run_name
    best_model_dir = ckpt_dir / "best_model"
    last_ckpt_path = ckpt_dir / "last_checkpoint.pt"
    summary_path = run_dir / "summary.json"

    if summary_path.exists() and not overwrite:
        existing = json.loads(summary_path.read_text(encoding="utf-8"))
        has_val = (run_dir / "val_logits.npy").exists()
        has_test = (not cfg.eval_test) or (
            "test_metrics_calibrated" in existing and (run_dir / "test_logits.npy").exists()
        )
        has_ckpt = (not cfg.save_best_hf_model) or (best_model_dir / "config.json").exists()
        if has_val and has_test and has_ckpt:
            print(f"[SKIP] Completed run & artifacts found at {summary_path} (val_macro_f1={existing['best_val_macro_f1']:.4f})")
            return existing

    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    set_all_seeds(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = bool(cfg.fp16 and device.type == "cuda")

    # Load leakage-free splits
    train_df = pd.read_parquet(SPLITS_DIR / "train.parquet")
    val_df = pd.read_parquet(SPLITS_DIR / "val.parquet")
    test_df = pd.read_parquet(SPLITS_DIR / "test.parquet") if cfg.eval_test else None

    if cfg.train_subset_frac < 1.0:
        train_df = (
            train_df.groupby("label_id", group_keys=False)
            .apply(lambda g: g.sample(max(1, int(len(g) * cfg.train_subset_frac)), random_state=cfg.seed))
            .reset_index(drop=True)
        )

    label2id = {lbl: i for i, lbl in enumerate(CANONICAL_LABELS)}
    id2label = {i: lbl for lbl, i in label2id.items()}
    num_classes = len(CANONICAL_LABELS)

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    model_cfg = AutoConfig.from_pretrained(
        cfg.model_name,
        num_labels=num_classes,
        id2label=id2label,
        label2id=label2id,
        hidden_dropout_prob=cfg.dropout,
        attention_probs_dropout_prob=cfg.dropout,
        classifier_dropout=cfg.dropout,
    )
    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            cfg.model_name,
            config=model_cfg,
            attn_implementation="sdpa",
            ignore_mismatched_sizes=True,
        )
    except Exception:
        model = AutoModelForSequenceClassification.from_pretrained(
            cfg.model_name,
            config=model_cfg,
            ignore_mismatched_sizes=True,
        )

    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    if cfg.ft_mode == "lora":
        lora_cfg = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            target_modules=["query", "key", "value", "dense"],
            bias="none",
        )
        model = get_peft_model(model, lora_cfg)

    model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Cached pre-tokenized datasets in RAM (zero redundant CPU tokenization across seeds/ablations)
    tr_key = (cfg.model_name, cfg.text_col, cfg.max_length, "train", cfg.train_subset_frac, cfg.seed if cfg.train_subset_frac < 1.0 else 0)
    va_key = (cfg.model_name, cfg.text_col, cfg.max_length, "val", 1.0, 0)
    if tr_key not in _DATASET_CACHE:
        _DATASET_CACHE[tr_key] = TokenizedSentimentDataset(
            train_df[cfg.text_col].astype(str).tolist(),
            train_df["label_id"].to_numpy(),
            tokenizer,
            cfg.max_length,
        )
    if va_key not in _DATASET_CACHE:
        _DATASET_CACHE[va_key] = TokenizedSentimentDataset(
            val_df[cfg.text_col].astype(str).tolist(),
            val_df["label_id"].to_numpy(),
            tokenizer,
            cfg.max_length,
        )
    train_ds = _DATASET_CACHE[tr_key]
    val_ds = _DATASET_CACHE[va_key]
    collator = FastTensorCollator(pad_token_id=tokenizer.pad_token_id, pad_to_multiple_of=8 if use_fp16 else None)

    if cfg.use_weighted_sampler:
        cls_w = compute_class_weights(train_df["label_id"].to_numpy(), num_classes, power=cfg.class_weight_power).numpy()
        sample_w = cls_w[train_df["label_id"].to_numpy()]
        batch_sampler = LengthGroupedBatchSampler(train_ds.lengths, batch_size=cfg.batch_size, weights=sample_w)
    else:
        batch_sampler = LengthGroupedBatchSampler(train_ds.lengths, batch_size=cfg.batch_size)

    train_loader = DataLoader(
        train_ds,
        batch_sampler=batch_sampler,
        collate_fn=collator,
        num_workers=2,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4,
    )

    criterion = build_criterion(cfg, train_df["label_id"].to_numpy(), num_classes, device)

    # Optimizer & Scheduler (use CUDA fused AdamW when available for 20-30% faster steps)
    if cfg.ft_mode == "lora":
        opt_params = [
            {"params": [p for p in model.parameters() if p.requires_grad], "lr": cfg.learning_rate, "weight_decay": cfg.weight_decay}
        ]
    else:
        opt_params = build_llrd_optimizer_grouped_parameters(
            model,
            base_lr=cfg.learning_rate,
            head_lr_mult=cfg.head_lr_mult,
            llrd_decay=cfg.llrd_decay,
            weight_decay=cfg.weight_decay,
        )

    use_fused = device.type == "cuda"
    optimizer = torch.optim.AdamW(opt_params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay, fused=use_fused)
    steps_per_epoch = math.ceil(len(train_loader) / cfg.grad_accum_steps)
    total_steps = steps_per_epoch * cfg.max_epochs
    warmup_steps = int(total_steps * cfg.warmup_ratio)

    if cfg.scheduler == "cosine":
        scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    else:
        scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    start_epoch = 0
    global_step = 0
    best_val_macro_f1 = -1.0
    best_epoch = -1
    patience_counter = 0
    history: list[dict[str, Any]] = []

    # Automatic Resume from Last Checkpoint
    if cfg.resume in ("auto", "last") and last_ckpt_path.exists():
        print(f"[RESUME] Restoring full training state from {last_ckpt_path}")
        ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if use_fp16 and "scaler_state_dict" in ckpt:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        global_step = ckpt["global_step"]
        best_val_macro_f1 = ckpt["best_val_macro_f1"]
        best_epoch = ckpt["best_epoch"]
        patience_counter = ckpt["patience_counter"]
        history = ckpt["history"]
        restore_rng_state(ckpt["rng_states"])
        print(f"[RESUME] Resuming at epoch {start_epoch + 1}/{cfg.max_epochs} (best_val_macro_f1={best_val_macro_f1:.4f})")

    train_start_time = time.perf_counter()
    best_val_logits = None

    print(
        f"[TRAIN] {cfg.run_name} | model={cfg.model_name} | text={cfg.text_col} | mode={cfg.ft_mode} | "
        f"loss={cfg.loss_type} | lr={cfg.learning_rate} | bs={cfg.batch_size}x{cfg.grad_accum_steps} | "
        f"maxlen={cfg.max_length} | seed={cfg.seed} | trainable={trainable_params:,}/{total_params:,}"
    )

    for epoch in range(start_epoch, cfg.max_epochs):
        apply_freeze_schedule(model, cfg.ft_mode, epoch)
        model.train()
        ep_loss_t = torch.zeros(1, device=device)
        n_batches = 0
        ep_t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(train_loader, 1):
            labels = batch.pop("labels").to(device, non_blocking=True)
            inputs = {k: v.to(device, non_blocking=True) for k, v in batch.items()}

            with torch.amp.autocast("cuda", enabled=use_fp16):
                outputs = model(**inputs)
                loss = criterion(outputs.logits, labels) / cfg.grad_accum_steps

            scaler.scale(loss).backward()
            ep_loss_t += loss.detach() * cfg.grad_accum_steps
            n_batches += 1

            if step % cfg.grad_accum_steps == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

        ep_loss = float(ep_loss_t.item())
        # Length-sorted dynamic-padded Validation evaluation
        val_logits, val_infer_s = predict_logits(model, val_ds, collator, cfg.eval_batch_size, device, use_fp16)
        val_probs = softmax(val_logits, axis=1)
        val_metrics = compute_all_metrics(
            val_df["label_id"].to_numpy(),
            val_probs,
            label_2_arr=val_df["label_2"].to_numpy(),
            label_3_arr=val_df["label_3"].to_numpy(),
        )
        ep_time = time.perf_counter() - ep_t0
        val_mf1 = val_metrics["macro_f1"]

        ep_record = {
            "epoch": epoch + 1,
            "train_loss": round(ep_loss / max(n_batches, 1), 4),
            "val_macro_f1": round(val_mf1, 4),
            "val_weighted_f1": round(val_metrics["weighted_f1"], 4),
            "val_accuracy": round(val_metrics["accuracy"], 4),
            "val_balanced_accuracy": round(val_metrics["balanced_accuracy"], 4),
            "val_mcc": round(val_metrics["mcc"], 4),
            "val_any_label_accuracy": round(val_metrics.get("any_label_accuracy", 0.0), 4),
            "val_nll": round(val_metrics["nll"], 4),
            "val_ece": round(val_metrics["ece"], 4),
            "epoch_seconds": round(ep_time, 1),
        }
        history.append(ep_record)
        print(
            f"  Epoch {epoch + 1}/{cfg.max_epochs} ({ep_time:.1f}s) | "
            f"loss={ep_record['train_loss']:.4f} | val_macro_f1={val_mf1:.4f} | "
            f"val_wf1={ep_record['val_weighted_f1']:.4f} | val_acc={ep_record['val_accuracy']:.4f} | "
            f"any_lbl={ep_record['val_any_label_accuracy']:.4f} | ece={ep_record['val_ece']:.4f}"
        )

        if val_mf1 > best_val_macro_f1:
            best_val_macro_f1 = val_mf1
            best_epoch = epoch + 1
            patience_counter = 0
            best_val_logits = val_logits
            np.save(run_dir / "val_logits.npy", val_logits.astype(np.float32))
            if cfg.save_best_hf_model:
                best_model_dir.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(best_model_dir)
                tokenizer.save_pretrained(best_model_dir)
            elif cfg.eval_test:
                torch.save(model.state_dict(), ckpt_dir / "best_weights.pt")
        else:
            patience_counter += 1

        # Save full resumable checkpoint (model + optimizer + scheduler + GradScaler + RNG)
        if cfg.save_resume_ckpt:
            torch.save(
                {
                    "epoch": epoch,
                    "global_step": global_step,
                    "best_val_macro_f1": best_val_macro_f1,
                    "best_epoch": best_epoch,
                    "patience_counter": patience_counter,
                    "history": history,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "scaler_state_dict": scaler.state_dict(),
                    "rng_states": capture_rng_state(),
                },
                last_ckpt_path,
            )

        if cfg.stop_after_epoch is not None and (epoch + 1) >= cfg.stop_after_epoch:
            print(f"  [SIMULATED INTERRUPT] Stopping cleanly after epoch {epoch + 1} with checkpoint saved at {last_ckpt_path}.")
            return {"interrupted_at_epoch": epoch + 1, "checkpoint_path": str(last_ckpt_path), "history": history}

        if patience_counter >= cfg.early_stopping_patience:
            print(f"  [EARLY STOP] No val_macro_f1 improvement for {cfg.early_stopping_patience} epochs (best={best_val_macro_f1:.4f} at epoch {best_epoch}).")
            break

    total_train_seconds = time.perf_counter() - train_start_time

    # Reload best validation logits (handles resumed runs seamlessly)
    if best_val_logits is None and (run_dir / "val_logits.npy").exists():
        best_val_logits = np.load(run_dir / "val_logits.npy")

    # Fit Temperature Scaling strictly on Validation logits
    val_labels_np = val_df["label_id"].to_numpy()
    temperature = fit_temperature(best_val_logits, val_labels_np)
    val_probs_raw = softmax(best_val_logits, axis=1)
    val_probs_cal = apply_temperature(best_val_logits, temperature)
    val_metrics_raw = compute_all_metrics(
        val_labels_np, val_probs_raw, label_2_arr=val_df["label_2"].to_numpy(), label_3_arr=val_df["label_3"].to_numpy()
    )
    val_metrics_cal = compute_all_metrics(
        val_labels_np, val_probs_cal, label_2_arr=val_df["label_2"].to_numpy(), label_3_arr=val_df["label_3"].to_numpy()
    )

    summary: dict[str, Any] = {
        "config": asdict(cfg),
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "best_epoch": int(best_epoch),
        "best_val_macro_f1": float(best_val_macro_f1),
        "temperature": round(float(temperature), 4),
        "total_train_seconds": round(float(total_train_seconds), 1),
        "history": history,
        "val_metrics_raw": {k: v for k, v in val_metrics_raw.items() if k != "confusion_matrix"},
        "val_metrics_calibrated": {k: v for k, v in val_metrics_cal.items() if k != "confusion_matrix"},
    }

    # Optional isolated Test evaluation (ONLY when cfg.eval_test=True!)
    if cfg.eval_test and test_df is not None:
        # Reload best checkpoint weights cleanly
        if cfg.save_best_hf_model and best_model_dir.exists():
            del model
            torch.cuda.empty_cache()
            if cfg.ft_mode == "lora":
                from peft import AutoPeftModelForSequenceClassification
                model = AutoPeftModelForSequenceClassification.from_pretrained(best_model_dir).to(device)
            else:
                model = AutoModelForSequenceClassification.from_pretrained(best_model_dir).to(device)
        elif (ckpt_dir / "best_weights.pt").exists():
            model.load_state_dict(torch.load(ckpt_dir / "best_weights.pt", map_location=device, weights_only=True))

        test_ds = TokenizedSentimentDataset(
            test_df[cfg.text_col].astype(str).tolist(),
            test_df["label_id"].to_numpy(),
            tokenizer,
            cfg.max_length,
        )
        test_logits, test_infer_s = predict_logits(model, test_ds, collator, cfg.eval_batch_size, device, use_fp16)
        np.save(run_dir / "test_logits.npy", test_logits.astype(np.float32))
        test_probs_raw = softmax(test_logits, axis=1)
        test_probs_cal = apply_temperature(test_logits, temperature)
        test_labels_np = test_df["label_id"].to_numpy()

        test_metrics_raw = compute_all_metrics(
            test_labels_np, test_probs_raw, label_2_arr=test_df["label_2"].to_numpy(), label_3_arr=test_df["label_3"].to_numpy()
        )
        test_metrics_cal = compute_all_metrics(
            test_labels_np, test_probs_cal, label_2_arr=test_df["label_2"].to_numpy(), label_3_arr=test_df["label_3"].to_numpy()
        )
        summary["test_infer_seconds"] = round(float(test_infer_s), 2)
        summary["test_samples_per_sec"] = round(len(test_df) / max(test_infer_s, 1e-6), 1)
        summary["test_metrics_raw"] = test_metrics_raw
        summary["test_metrics_calibrated"] = test_metrics_cal
        print(
            f"  [TEST] {cfg.run_name} | macro_f1={test_metrics_cal['macro_f1']:.4f} | "
            f"wf1={test_metrics_cal['weighted_f1']:.4f} | acc={test_metrics_cal['accuracy']:.4f} | "
            f"mcc={test_metrics_cal['mcc']:.4f} | any_lbl={test_metrics_cal.get('any_label_accuracy', 0):.4f} | "
            f"ece_raw={test_metrics_raw['ece']:.4f} -> ece_cal={test_metrics_cal['ece']:.4f} (T={temperature:.3f})"
        )

    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Clean up temporary last_checkpoint.pt if finished all epochs / early stopped to conserve disk,
    # keeping best_model intact (leave last_checkpoint only if interrupted mid-run)
    if last_ckpt_path.exists():
        last_ckpt_path.unlink()

    del model, optimizer, scheduler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Yemeni Sentiment Classifier")
    p.add_argument("--run_name", type=str, required=True)
    p.add_argument("--model_name", type=str, default="faisalq/SaudiBERT")
    p.add_argument("--text_col", type=str, default="text_conservative")
    p.add_argument("--max_length", type=int, default=128)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--grad_accum_steps", type=int, default=1)
    p.add_argument("--learning_rate", type=float, default=3.0e-5)
    p.add_argument("--head_lr_mult", type=float, default=5.0)
    p.add_argument("--llrd_decay", type=float, default=0.95)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.1)
    p.add_argument("--scheduler", type=str, default="cosine", choices=["cosine", "linear"])
    p.add_argument("--max_epochs", type=int, default=5)
    p.add_argument("--early_stopping_patience", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--loss_type", type=str, default="cross_entropy", choices=["cross_entropy", "label_smoothing", "weighted_ce", "focal"])
    p.add_argument("--label_smoothing", type=float, default=0.05)
    p.add_argument("--focal_gamma", type=float, default=2.0)
    p.add_argument("--class_weight_power", type=float, default=0.5)
    p.add_argument("--use_weighted_sampler", action="store_true")
    p.add_argument("--ft_mode", type=str, default="full", choices=["full", "lora", "gradual_unfreeze", "freeze_bottom_6"])
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval_test", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--no_save_model", action="store_true")
    p.add_argument("--resume", type=str, default="auto", choices=["none", "auto", "last"])
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = TrainConfig(
        run_name=args.run_name,
        model_name=args.model_name,
        text_col=args.text_col,
        max_length=args.max_length,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        learning_rate=args.learning_rate,
        head_lr_mult=args.head_lr_mult,
        llrd_decay=args.llrd_decay,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        scheduler=args.scheduler,
        max_epochs=args.max_epochs,
        early_stopping_patience=args.early_stopping_patience,
        dropout=args.dropout,
        loss_type=args.loss_type,
        label_smoothing=args.label_smoothing,
        focal_gamma=args.focal_gamma,
        class_weight_power=args.class_weight_power,
        use_weighted_sampler=args.use_weighted_sampler,
        ft_mode=args.ft_mode,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        seed=args.seed,
        eval_test=args.eval_test,
        resume=args.resume,
        save_best_hf_model=not args.no_save_model,
    )
    train_and_evaluate(cfg, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
