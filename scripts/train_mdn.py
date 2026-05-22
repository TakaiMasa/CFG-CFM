"""Train MDN Conditional baseline (Phase 3)."""
from __future__ import annotations

import _common  # noqa: F401

import argparse
import os
import time

import torch
import yaml
from torch.utils.data import DataLoader, random_split

from src.data.dataset import CFGCFMDataset, DatasetConfig, collate
from src.data.stats import StandardizationStats
from src.models.mdn_conditional import MDNConditional
from src.utils.checkpoint import save_checkpoint
from src.utils.ema import EMA
from src.utils.logging import setup_logger
from src.utils.seed import set_seed
from src.utils.wandb_logger import maybe_init_wandb


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--limit_train", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no_wandb", action="store_true")
    parser.add_argument("--wandb_run_name", default=None)
    parser.add_argument("--wandb_tags", default=None, help="Comma-separated additional tags")
    return parser.parse_args()


def build_dataset(cfg: dict):
    data_cfg = cfg["data"]
    stats = StandardizationStats.load(data_cfg["stats_path"])
    dataset_cfg = DatasetConfig(
        pose_dir=data_cfg["pose_train_dir"],
        context_length=data_cfg["context_length"],
        q_min=data_cfg["q_min"],
        min_valid_target_joints=data_cfg["min_valid_target_joints"],
        center_window=data_cfg["center_window"],
        min_scale_px=data_cfg["min_scale_px"],
        clip_context=data_cfg["clip_context"],
        clip_target=data_cfg["clip_target"],
        apply_standardization=data_cfg["apply_standardization"],
        pose_suffix=data_cfg["pose_suffix"],
        cache_path=os.path.join(data_cfg["cache_dir"], "train.pkl") if data_cfg.get("cache_dir") else None,
    )
    full = CFGCFMDataset(dataset_cfg, stats=stats)
    val_fraction = data_cfg.get("val_fraction", 0.0)
    if val_fraction and val_fraction > 0:
        n_val = max(1, int(len(full) * val_fraction))
        n_train = len(full) - n_val
        train_ds, val_ds = random_split(full, [n_train, n_val], generator=torch.Generator().manual_seed(0))
        return train_ds, val_ds
    return full, None


def main() -> None:
    args = parse_args()
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["training"]["batch_size"] = args.batch_size
    set_seed(cfg.get("seed", 0))
    output_dir = cfg["training"]["output_dir"]
    os.makedirs(output_dir, exist_ok=True)
    logger = setup_logger("mdn_train", log_dir=output_dir)
    extra_tags = [t for t in (args.wandb_tags.split(",") if args.wandb_tags else []) if t]
    wandb_run = maybe_init_wandb(
        cfg,
        disabled=args.no_wandb,
        run_name=args.wandb_run_name,
        tags=(cfg.get("wandb", {}).get("tags", []) + extra_tags) or None,
    )
    if wandb_run.enabled:
        logger.info("wandb logging enabled")
    train_ds, val_ds = build_dataset(cfg)
    if args.limit_train is not None:
        train_ds = torch.utils.data.Subset(train_ds, list(range(min(len(train_ds), args.limit_train))))

    train_loader = DataLoader(train_ds, batch_size=cfg["training"]["batch_size"], shuffle=True, num_workers=cfg["training"]["num_workers"], collate_fn=collate, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=cfg["training"]["batch_size"], shuffle=False, num_workers=cfg["training"]["num_workers"], collate_fn=collate) if val_ds else None

    head_cfg = cfg["head"]
    model = MDNConditional(
        past_encoder_kwargs=cfg["past_encoder"],
        num_components=head_cfg.get("num_components", 5),
        num_joints=cfg["data"]["num_joints"],
        hidden_dim=head_cfg["hidden_dim"],
        min_log_sigma=head_cfg["min_log_sigma"],
        max_log_sigma=head_cfg["max_log_sigma"],
    ).to(args.device)
    optim = torch.optim.AdamW(model.parameters(), lr=cfg["training"]["lr"], weight_decay=cfg["training"]["weight_decay"])
    scaler = torch.amp.GradScaler("cuda") if (cfg["training"]["amp"] and args.device == "cuda") else None
    ema = EMA(model, decay=cfg["training"]["ema_decay"]) if cfg["training"]["ema"] else None

    log_every = cfg["training"]["log_every"]
    wandb_log_every = cfg.get("wandb", {}).get("log_every", log_every)
    if wandb_run.enabled and cfg.get("wandb", {}).get("watch_model", False):
        wandb_run.watch(model, log="gradients", log_freq=200)
    best_val = float("inf")
    global_step = 0
    for epoch in range(cfg["training"]["epochs"]):
        model.train()
        running = 0.0
        seen = 0
        t0 = time.time()
        for step, batch in enumerate(train_loader):
            x_past = batch["x_past"].to(args.device, non_blocking=True)
            y = batch["y_target"].to(args.device, non_blocking=True)
            mask = batch["target_mask"].to(args.device, non_blocking=True)
            optim.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=scaler is not None):
                logp = model.log_prob(x_past, y, mask=mask)
                loss = -logp.mean()
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optim)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["training"]["grad_clip"])
                scaler.step(optim)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["training"]["grad_clip"])
                optim.step()
            if ema is not None:
                ema.update(model)
            running += float(loss.item()) * y.shape[0]
            seen += y.shape[0]
            if step % log_every == 0:
                logger.info(f"epoch {epoch} step {step}/{len(train_loader)} loss {loss.item():.4f}")
            if wandb_run.enabled and (step % wandb_log_every == 0):
                wandb_run.log(
                    {
                        "train/nll_step": float(loss.item()),
                        "train/lr": optim.param_groups[0]["lr"],
                        "train/epoch": epoch,
                    },
                    step=global_step,
                )
            global_step += 1
        epoch_loss = running / max(1, seen)
        dt = time.time() - t0
        logger.info(f"epoch {epoch} train NLL {epoch_loss:.4f} time {dt:.1f}s")
        if wandb_run.enabled:
            wandb_run.log(
                {"train/nll_epoch": epoch_loss, "train/epoch_time_sec": dt, "epoch": epoch},
                step=global_step,
            )
        save_checkpoint(os.path.join(output_dir, "last.pt"), {"model": model.state_dict(), "ema": ema.shadow if ema else None, "epoch": epoch, "config": cfg})

    if wandb_run.enabled:
        wandb_run.finish()


if __name__ == "__main__":
    main()
