"""Train CFG-CFM (Phase 4)."""
from __future__ import annotations

import _common  # noqa: F401

import argparse
import os
import time
from typing import Optional

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, random_split

from src.data.dataset import CFGCFMDataset, DatasetConfig, collate
from src.data.stats import StandardizationStats
from src.fm.flow_matching_loss import flow_matching_loss, linear_path_sample
from src.models.cfg_cfm import CFGCFM
from src.utils.checkpoint import save_checkpoint
from src.utils.ema import EMA
from src.utils.logging import setup_logger
from src.utils.seed import set_seed
from src.utils.wandb_logger import maybe_init_wandb


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--limit_train", type=int, default=None,
                        help="Smoke-test option: limit number of training samples per epoch.")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no_wandb", action="store_true", help="Disable wandb logging for this run")
    parser.add_argument("--wandb_run_name", default=None, help="Override the wandb run name")
    parser.add_argument("--wandb_tags", default=None, help="Comma-separated additional tags")
    return parser.parse_args()


def build_dataset(cfg: dict) -> tuple[CFGCFMDataset, Optional[CFGCFMDataset], StandardizationStats]:
    data_cfg = cfg["data"]
    stats_path = data_cfg["stats_path"]
    if not os.path.isfile(stats_path):
        raise FileNotFoundError(
            f"missing standardization stats at {stats_path}. "
            "Run scripts/fit_normalization_stats.py first."
        )
    stats = StandardizationStats.load(stats_path)
    train_dataset_cfg = DatasetConfig(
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
    full_train = CFGCFMDataset(train_dataset_cfg, stats=stats)
    val_dataset = None
    val_fraction = data_cfg.get("val_fraction", 0.0)
    if val_fraction and val_fraction > 0:
        n_val = max(1, int(len(full_train) * val_fraction))
        n_train = len(full_train) - n_val
        train_ds, val_ds = random_split(full_train, [n_train, n_val], generator=torch.Generator().manual_seed(0))
        return train_ds, val_ds, stats  # type: ignore[return-value]
    return full_train, None, stats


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
    logger = setup_logger("cfg_cfm_train", log_dir=output_dir)
    logger.info("loaded config %s", args.config)
    logger.info(f"device: {args.device}")
    extra_tags = [t for t in (args.wandb_tags.split(",") if args.wandb_tags else []) if t]
    wandb_run = maybe_init_wandb(
        cfg,
        disabled=args.no_wandb,
        run_name=args.wandb_run_name,
        tags=(cfg.get("wandb", {}).get("tags", []) + extra_tags) or None,
    )
    if wandb_run.enabled:
        logger.info("wandb logging enabled")

    train_ds, val_ds, _stats = build_dataset(cfg)
    if args.limit_train is not None:
        idxs = list(range(min(len(train_ds), args.limit_train)))
        train_ds = torch.utils.data.Subset(train_ds, idxs)
    logger.info(f"train samples: {len(train_ds)}, val samples: {len(val_ds) if val_ds else 0}")

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["training"]["batch_size"],
        shuffle=True,
        num_workers=cfg["training"]["num_workers"],
        collate_fn=collate,
        drop_last=True,
        pin_memory=(args.device == "cuda"),
    )
    if val_ds is not None and len(val_ds) > 0:
        val_loader = DataLoader(
            val_ds,
            batch_size=cfg["training"]["batch_size"],
            shuffle=False,
            num_workers=cfg["training"]["num_workers"],
            collate_fn=collate,
        )
    else:
        val_loader = None

    model = CFGCFM(
        past_encoder_kwargs=cfg["past_encoder"],
        flow_field_kwargs=cfg["flow_field"],
    ).to(args.device)
    if wandb_run.enabled and cfg.get("wandb", {}).get("watch_model", False):
        wandb_run.watch(model, log="gradients", log_freq=200)
    optim = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["training"]["lr"],
        weight_decay=cfg["training"]["weight_decay"],
    )
    scaler = torch.amp.GradScaler("cuda") if (cfg["training"]["amp"] and args.device == "cuda") else None
    ema = EMA(model, decay=cfg["training"]["ema_decay"]) if cfg["training"]["ema"] else None
    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location=args.device)
        model.load_state_dict(ckpt["model"])
        optim.load_state_dict(ckpt["optim"])
        if ema is not None and "ema" in ckpt:
            ema.shadow = {k: v.to(args.device) for k, v in ckpt["ema"].items()}
        logger.info(f"resumed from {args.resume}")

    log_every = cfg["training"]["log_every"]
    wandb_log_every = cfg.get("wandb", {}).get("log_every", log_every)
    best_val = float("inf")
    global_step = 0
    for epoch in range(cfg["training"]["epochs"]):
        model.train()
        t0 = time.time()
        running = 0.0
        seen = 0
        for step, batch in enumerate(train_loader):
            x_past = batch["x_past"].to(args.device, non_blocking=True)
            y = batch["y_target"].to(args.device, non_blocking=True)
            mask = batch["target_mask"].to(args.device, non_blocking=True)
            optim.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=scaler is not None):
                y_lambda, target_v, lam = linear_path_sample(y)
                h, g = model.encode(x_past)
                pred_v = model.velocity(y_lambda, lam, h, g)
                loss = flow_matching_loss(pred_v, target_v, mask=mask)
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
            running += float(loss.detach().item()) * y.shape[0]
            seen += y.shape[0]
            if step % log_every == 0:
                logger.info(
                    f"epoch {epoch} step {step}/{len(train_loader)} loss {loss.item():.4f}"
                )
            if wandb_run.enabled and (step % wandb_log_every == 0):
                wandb_run.log(
                    {
                        "train/fm_loss_step": float(loss.detach().item()),
                        "train/lr": optim.param_groups[0]["lr"],
                        "train/epoch": epoch,
                    },
                    step=global_step,
                )
            global_step += 1
        train_loss = running / max(1, seen)
        dt = time.time() - t0
        logger.info(f"epoch {epoch} train loss {train_loss:.4f} time {dt:.1f}s")
        if wandb_run.enabled:
            wandb_run.log(
                {
                    "train/fm_loss_epoch": train_loss,
                    "train/epoch_time_sec": dt,
                    "epoch": epoch,
                },
                step=global_step,
            )

        # validation: FM loss with EMA weights if available
        if val_loader is not None:
            model.eval()
            backup = ema.copy_to(model) if ema is not None else None
            val_running = 0.0
            val_seen = 0
            with torch.no_grad():
                for batch in val_loader:
                    x_past = batch["x_past"].to(args.device, non_blocking=True)
                    y = batch["y_target"].to(args.device, non_blocking=True)
                    mask = batch["target_mask"].to(args.device, non_blocking=True)
                    y_lambda, target_v, lam = linear_path_sample(y)
                    h, g = model.encode(x_past)
                    pred_v = model.velocity(y_lambda, lam, h, g)
                    loss = flow_matching_loss(pred_v, target_v, mask=mask)
                    val_running += float(loss.item()) * y.shape[0]
                    val_seen += y.shape[0]
            val_loss = val_running / max(1, val_seen)
            logger.info(f"epoch {epoch} val FM loss {val_loss:.4f}")
            if wandb_run.enabled:
                wandb_run.log(
                    {"val/fm_loss": val_loss, "epoch": epoch},
                    step=global_step,
                )
            if val_loss < best_val:
                best_val = val_loss
                save_checkpoint(
                    os.path.join(output_dir, "best.pt"),
                    {
                        "model": model.state_dict(),
                        "ema": ema.shadow if ema is not None else None,
                        "optim": optim.state_dict(),
                        "config": cfg,
                        "epoch": epoch,
                        "val_loss": val_loss,
                    },
                )
            if backup is not None:
                ema.restore(model, backup)

        save_checkpoint(
            os.path.join(output_dir, "last.pt"),
            {
                "model": model.state_dict(),
                "ema": ema.shadow if ema is not None else None,
                "optim": optim.state_dict(),
                "config": cfg,
                "epoch": epoch,
            },
        )

    if wandb_run.enabled:
        wandb_run.log_summary({"best_val_fm_loss": best_val})
        wandb_run.finish()


if __name__ == "__main__":
    main()
