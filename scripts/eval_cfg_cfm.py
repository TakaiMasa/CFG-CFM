"""Evaluate CFG-CFM (or a Gaussian/MDN baseline) on a test pose directory.

Steps:
    1. Build test dataset (same normalisation pipeline as training; same stats).
    2. For each sample compute the per-person NLL (sum across joints / 2J).
    3. Apply reliability gating and median/MAD calibration (validation stats).
    4. Aggregate to per-frame scores via max-over-persons.
    5. Compute frame-level AUROC / AP against the GT mask.

The script works for CFG-CFM, Gaussian and MDN models - simply point ``--model``
at the right checkpoint and ``--model_type`` accordingly.
"""
from __future__ import annotations

import _common  # noqa: F401

import argparse
import json
import os
from collections import defaultdict
from typing import Dict, List

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, random_split

from src.cnf.logprob import cnf_log_prob
from src.data.coco17 import NUM_JOINTS
from src.data.dataset import CFGCFMDataset, DatasetConfig, collate
from src.data.stats import StandardizationStats
from src.eval.auc import average_precision, roc_auc
from src.eval.protocol import load_shanghaitech_frame_masks, load_ubnormal_tracks
from src.eval.rbdc_tbdc import rbdc_tbdc_from_frame_masks
from src.models.cfg_cfm import CFGCFM
from src.models.gaussian_conditional import GaussianConditional
from src.models.mdn_conditional import MDNConditional
from src.scoring.calibration import MedianMADCalibrator
from src.scoring.frame_aggregation import aggregate_frame_scores, fill_frame_scores
from src.scoring.smoothing import causal_ema
from src.utils.logging import setup_logger
from src.utils.wandb_logger import maybe_init_wandb


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model_type", choices=["cfg_cfm", "gaussian", "mdn"], default="cfg_cfm")
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--limit_test", type=int, default=None,
                        help="Smoke-test option: limit number of test samples.")
    parser.add_argument("--limit_val", type=int, default=None,
                        help="Smoke-test option: limit number of validation samples for calibration.")
    parser.add_argument("--smoothing", choices=["none", "causal_ema"], default=None)
    parser.add_argument("--use_ema", action="store_true", help="Load EMA weights from the checkpoint when available")
    parser.add_argument("--no_wandb", action="store_true", help="Disable wandb logging for this eval")
    parser.add_argument("--wandb_run_name", default=None)
    parser.add_argument("--wandb_tags", default=None, help="Comma-separated additional tags")
    return parser.parse_args()


def build_dataset(cfg: dict, pose_dir: str, cache_name: str) -> CFGCFMDataset:
    data_cfg = cfg["data"]
    stats = StandardizationStats.load(data_cfg["stats_path"])
    cache_path = None
    if data_cfg.get("cache_dir"):
        cache_path = os.path.join(data_cfg["cache_dir"], f"{cache_name}.pkl")
    dataset_cfg = DatasetConfig(
        pose_dir=pose_dir,
        context_length=data_cfg["context_length"],
        q_min=data_cfg["q_min"],
        min_valid_target_joints=data_cfg["min_valid_target_joints"],
        center_window=data_cfg["center_window"],
        min_scale_px=data_cfg["min_scale_px"],
        clip_context=data_cfg["clip_context"],
        clip_target=data_cfg["clip_target"],
        apply_standardization=data_cfg["apply_standardization"],
        pose_suffix=data_cfg["pose_suffix"],
        cache_path=cache_path,
    )
    return CFGCFMDataset(dataset_cfg, stats=stats)


def build_model(cfg: dict, model_type: str, checkpoint: str, device: str, use_ema: bool):
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    if model_type == "cfg_cfm":
        model = CFGCFM(
            past_encoder_kwargs=cfg["past_encoder"],
            flow_field_kwargs=cfg["flow_field"],
        ).to(device)
    elif model_type == "gaussian":
        model = GaussianConditional(
            past_encoder_kwargs=cfg["past_encoder"],
            num_joints=cfg["data"]["num_joints"],
            hidden_dim=cfg["head"]["hidden_dim"],
            min_log_sigma=cfg["head"]["min_log_sigma"],
            max_log_sigma=cfg["head"]["max_log_sigma"],
        ).to(device)
    elif model_type == "mdn":
        model = MDNConditional(
            past_encoder_kwargs=cfg["past_encoder"],
            num_components=cfg["head"].get("num_components", 5),
            num_joints=cfg["data"]["num_joints"],
            hidden_dim=cfg["head"]["hidden_dim"],
            min_log_sigma=cfg["head"]["min_log_sigma"],
            max_log_sigma=cfg["head"]["max_log_sigma"],
        ).to(device)
    else:
        raise ValueError(f"unknown model_type: {model_type}")
    if use_ema and ckpt.get("ema") is not None:
        model.load_state_dict({k: v.to(device) for k, v in ckpt["ema"].items()}, strict=True)
    else:
        model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def evaluate_cfg_cfm_scores(
    model: CFGCFM,
    loader: DataLoader,
    cfg: dict,
    device: str,
) -> List[tuple]:
    likelihood_cfg = cfg["likelihood"]
    records: List[tuple] = []
    eval_d = 2 * NUM_JOINTS
    for batch in loader:
        x_past = batch["x_past"].to(device)
        y = batch["y_target"].to(device)
        mask = batch["target_mask"].to(device)
        with torch.no_grad():
            h, g = model.encode(x_past)
        def vel_fn(yy, lam):
            return model.flow_field(yy, lam, h, g)
        with torch.enable_grad():
            logp = cnf_log_prob(
                vel_fn,
                y,
                solver=likelihood_cfg["solver"],
                num_steps=likelihood_cfg["num_steps"],
                divergence=likelihood_cfg["divergence"],
            )
        nll_per_dim = -logp / eval_d
        valid_count = mask.float().sum(dim=-1)
        valid = valid_count >= cfg["scoring"].get("min_valid_joints", 10)
        nll_per_dim_cpu = nll_per_dim.detach().cpu().numpy().tolist()
        valid_cpu = valid.detach().cpu().numpy().tolist()
        video_ids = batch["video_id"]
        track_ids = batch["track_id"]
        frame_idxs = batch["frame_idx"]
        for vid, tid, fid, s, v in zip(video_ids, track_ids, frame_idxs, nll_per_dim_cpu, valid_cpu):
            records.append((str(vid), int(tid), int(fid), float(s), bool(v)))
    return records


def evaluate_gaussian_scores(
    model,
    loader: DataLoader,
    cfg: dict,
    device: str,
) -> List[tuple]:
    records: List[tuple] = []
    eval_d = 2 * NUM_JOINTS
    for batch in loader:
        x_past = batch["x_past"].to(device)
        y = batch["y_target"].to(device)
        mask = batch["target_mask"].to(device)
        with torch.no_grad():
            logp = model.log_prob(x_past, y, mask=mask)
        nll_per_dim = -logp / eval_d
        valid = mask.float().sum(dim=-1) >= cfg["scoring"].get("min_valid_joints", 10)
        nll_cpu = nll_per_dim.detach().cpu().numpy().tolist()
        valid_cpu = valid.detach().cpu().numpy().tolist()
        for vid, tid, fid, s, v in zip(batch["video_id"], batch["track_id"], batch["frame_idx"], nll_cpu, valid_cpu):
            records.append((str(vid), int(tid), int(fid), float(s), bool(v)))
    return records


def main() -> None:
    args = parse_args()
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)
    output_dir = args.output_dir or os.path.dirname(args.checkpoint)
    os.makedirs(output_dir, exist_ok=True)
    logger = setup_logger("cfg_cfm_eval", log_dir=output_dir)
    device = args.device
    logger.info(f"device={device} model_type={args.model_type}")
    extra_tags = ["eval"] + [t for t in (args.wandb_tags.split(",") if args.wandb_tags else []) if t]
    wandb_run = maybe_init_wandb(
        cfg,
        disabled=args.no_wandb,
        run_name=args.wandb_run_name or f"{cfg.get('name', 'cfg_cfm')}_eval",
        tags=(cfg.get("wandb", {}).get("tags", []) + extra_tags) or None,
    )

    model = build_model(cfg, args.model_type, args.checkpoint, device, args.use_ema)

    # Validation calibration: use a held-out portion of train-normal (no test data!)
    train_ds = build_dataset(cfg, cfg["data"]["pose_train_dir"], cache_name="train")
    val_fraction = cfg["data"].get("val_fraction", 0.05) or 0.05
    n_val = max(1, int(len(train_ds) * val_fraction))
    n_train = len(train_ds) - n_val
    _, val_ds = random_split(train_ds, [n_train, n_val], generator=torch.Generator().manual_seed(0))
    if args.limit_val is not None:
        val_ds = torch.utils.data.Subset(val_ds, list(range(min(len(val_ds), args.limit_val))))
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["likelihood"].get("eval_batch_size", 16) if args.model_type == "cfg_cfm" else cfg["training"]["batch_size"],
        shuffle=False,
        num_workers=0,
        collate_fn=collate,
    )

    test_ds = build_dataset(cfg, cfg["data"]["pose_test_dir"], cache_name="test")
    if args.limit_test is not None:
        test_ds = torch.utils.data.Subset(test_ds, list(range(min(len(test_ds), args.limit_test))))
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg["likelihood"].get("eval_batch_size", 16) if args.model_type == "cfg_cfm" else cfg["training"]["batch_size"],
        shuffle=False,
        num_workers=0,
        collate_fn=collate,
    )

    logger.info(f"val samples: {len(val_ds)}, test samples: {len(test_ds)}")

    evaluator = evaluate_cfg_cfm_scores if args.model_type == "cfg_cfm" else evaluate_gaussian_scores

    val_records = evaluator(model, val_loader, cfg, device)
    val_scores = [s for _, _, _, s, v in val_records if v]
    if not val_scores:
        raise RuntimeError("no valid validation scores - cannot calibrate")
    calibrator = MedianMADCalibrator.fit(val_scores)
    logger.info(f"calibration median={calibrator.median:.4f} MAD={calibrator.mad:.4f}")

    test_records = evaluator(model, test_loader, cfg, device)
    calibrated_records = [
        (vid, tid, fid, float(calibrator.transform(np.array([s]))[0]), v)
        for (vid, tid, fid, s, v) in test_records
    ]

    per_frame = aggregate_frame_scores(calibrated_records)

    if cfg["data"]["dataset"] == "shanghaitech":
        gt_masks = load_shanghaitech_frame_masks(cfg["data"]["gt_dir"])
    elif cfg["data"]["dataset"] == "ubnormal":
        gt_masks = load_ubnormal_tracks(cfg["data"]["gt_dir"])
    else:
        raise ValueError(f"unknown dataset {cfg['data']['dataset']}")

    frame_scores: Dict[str, np.ndarray] = {}
    smoothing = args.smoothing or cfg["scoring"].get("smoothing", "none")
    all_scores: List[float] = []
    all_labels: List[int] = []
    for vid, mask in gt_masks.items():
        per_video = per_frame.get(vid, {})
        scores = fill_frame_scores(per_video, num_frames=int(mask.size))
        if smoothing == "causal_ema":
            scores = causal_ema(scores, alpha=0.6)
        frame_scores[vid] = scores
        all_scores.extend(scores.tolist())
        all_labels.extend(mask.tolist())

    auc = roc_auc(np.asarray(all_labels), np.asarray(all_scores))
    ap = average_precision(np.asarray(all_labels), np.asarray(all_scores))
    rbdc_tbdc = rbdc_tbdc_from_frame_masks(frame_scores, gt_masks)

    summary = {
        "model_type": args.model_type,
        "checkpoint": args.checkpoint,
        "AUROC": auc,
        "AP": ap,
        "RBDC": rbdc_tbdc["RBDC"],
        "TBDC": rbdc_tbdc["TBDC"],
        "num_test_samples": len(test_records),
        "calibration_median": calibrator.median,
        "calibration_mad": calibrator.mad,
    }
    logger.info(json.dumps(summary, indent=2))

    out_json = os.path.join(output_dir, "scores.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    np.savez_compressed(
        os.path.join(output_dir, "frame_scores.npz"),
        **{k: v for k, v in frame_scores.items()},
    )
    logger.info(f"wrote {out_json}")

    if wandb_run.enabled:
        wandb_run.log(
            {
                "eval/AUROC": auc,
                "eval/AP": ap,
                "eval/RBDC": rbdc_tbdc["RBDC"],
                "eval/TBDC": rbdc_tbdc["TBDC"],
                "eval/num_test_samples": len(test_records),
                "eval/calibration_median": calibrator.median,
                "eval/calibration_mad": calibrator.mad,
            }
        )
        wandb_run.log_summary(
            {
                "AUROC": auc,
                "AP": ap,
                "RBDC": rbdc_tbdc["RBDC"],
                "TBDC": rbdc_tbdc["TBDC"],
                "checkpoint": args.checkpoint,
                "model_type": args.model_type,
            }
        )
        wandb_run.finish()


if __name__ == "__main__":
    main()
