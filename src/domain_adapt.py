"""Phase 8D: Leakage-Free Domain-Adaptive Pretraining (MLM) on Train-Only Yemeni Dialect Texts.

STRICT LEAKAGE RULE:
Only texts from `data/splits/train.parquet` are used for Masked Language Modeling.
Validation and Test texts are NEVER included in MLM training.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForMaskedLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    get_cosine_schedule_with_warmup,
)

from src.train import LengthGroupedBatchSampler, set_all_seeds

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"


class MLMDataset(Dataset):
    def __init__(self, texts: list[str], tokenizer, max_length: int = 128) -> None:
        enc = tokenizer(texts, truncation=True, max_length=max_length, padding=False)
        self.input_ids = enc["input_ids"]
        self.attention_mask = enc["attention_mask"]
        self.lengths = [len(x) for x in self.input_ids]

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, idx: int) -> dict:
        return {"input_ids": self.input_ids[idx], "attention_mask": self.attention_mask[idx]}


def run_dapt_mlm(
    base_model: str = "faisalq/SaudiBERT",
    text_col: str = "text_conservative",
    output_dir: str | Path = PROJECT_ROOT / "experiments" / "checkpoints" / "saudibert_yemeni_dapt_mlm",
    max_length: int = 128,
    batch_size: int = 32,
    grad_accum_steps: int = 4,
    epochs: int = 2,
    lr: float = 5e-5,
    mlm_prob: float = 0.15,
    seed: int = 42,
) -> Path:
    out_path = Path(output_dir)
    if (out_path / "config.json").exists() and ((out_path / "model.safetensors").exists() or (out_path / "pytorch_model.bin").exists()):
        print(f"[DAPT-MLM] Existing domain-adapted checkpoint found at {out_path}; reusing.")
        return out_path

    out_path.mkdir(parents=True, exist_ok=True)
    set_all_seeds(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = device.type == "cuda"

    # STRICTLY Train split only!
    train_df = pd.read_parquet(SPLITS_DIR / "train.parquet")
    texts = train_df[text_col].astype(str).tolist()
    print(f"[DAPT-MLM] Adapting {base_model} on {len(texts):,} TRAIN-ONLY Yemeni texts ({epochs} epochs)...")

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    try:
        model = AutoModelForMaskedLM.from_pretrained(base_model, attn_implementation="sdpa").to(device)
    except Exception:
        model = AutoModelForMaskedLM.from_pretrained(base_model).to(device)

    ds = MLMDataset(texts, tokenizer, max_length=max_length)
    collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=True,
        mlm_probability=mlm_prob,
        pad_to_multiple_of=8 if use_fp16 else None,
    )
    loader = DataLoader(
        ds,
        batch_sampler=LengthGroupedBatchSampler(ds.lengths, batch_size=batch_size),
        collate_fn=collator,
        num_workers=2,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=device.type == "cuda")
    total_steps = math.ceil(len(loader) / grad_accum_steps) * epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    history = []
    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train()
        ep_loss_t = torch.zeros(1, device=device)
        n_b = 0
        ep_t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(loader, 1):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.amp.autocast("cuda", enabled=use_fp16):
                out = model(**batch)
                loss = out.loss / grad_accum_steps
            scaler.scale(loss).backward()
            ep_loss_t += loss.detach() * grad_accum_steps
            n_b += 1
            if step % grad_accum_steps == 0 or step == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
        avg_loss = float(ep_loss_t.item()) / max(n_b, 1)
        ppl = math.exp(min(avg_loss, 20.0))
        ep_s = time.perf_counter() - ep_t0
        history.append({"epoch": ep + 1, "mlm_loss": round(avg_loss, 4), "perplexity": round(ppl, 2), "seconds": round(ep_s, 1)})
        print(f"  DAPT Epoch {ep + 1}/{epochs} ({ep_s:.1f}s) | mlm_loss={avg_loss:.4f} | ppl={ppl:.2f}")

    model.save_pretrained(out_path)
    tokenizer.save_pretrained(out_path)
    meta = {
        "base_model": base_model,
        "text_col": text_col,
        "train_only_samples": len(texts),
        "epochs": epochs,
        "lr": lr,
        "total_seconds": round(time.perf_counter() - t0, 1),
        "history": history,
    }
    (out_path / "dapt_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    del model, optimizer, scheduler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out_path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base_model", type=str, default="faisalq/SaudiBERT")
    p.add_argument("--text_col", type=str, default="text_conservative")
    p.add_argument("--epochs", type=int, default=2)
    args = p.parse_args()
    run_dapt_mlm(base_model=args.base_model, text_col=args.text_col, epochs=args.epochs)


if __name__ == "__main__":
    main()
