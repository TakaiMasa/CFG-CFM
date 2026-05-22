"""Lightweight wandb wrapper used by the training scripts.

The wrapper exposes a small API (``init`` / ``log`` / ``log_summary`` / ``finish``)
that becomes a no-op when wandb is disabled in the config or unavailable. This
keeps the training entry points clean and lets smoke tests / unit tests run
without wandb being initialised.
"""
from __future__ import annotations

import os
from typing import Any, Dict, Optional

try:  # wandb is optional at import time
    import wandb  # type: ignore
except Exception:  # pragma: no cover - wandb missing
    wandb = None  # type: ignore


class WandbLogger:
    def __init__(self) -> None:
        self.run = None
        self.enabled = False

    def init(
        self,
        cfg: Dict[str, Any],
        *,
        project: Optional[str] = None,
        entity: Optional[str] = None,
        run_name: Optional[str] = None,
        group: Optional[str] = None,
        tags: Optional[list] = None,
        mode: Optional[str] = None,
        dir: Optional[str] = None,
        resume: Optional[str] = None,
    ) -> None:
        """Initialise a wandb run.

        Any of ``project / entity / run_name / group / tags / mode`` can also be
        carried via the ``wandb`` block of the YAML config (which is forwarded
        via ``cfg``).
        """
        if wandb is None:
            return
        wandb_cfg = cfg.get("wandb", {}) if isinstance(cfg, dict) else {}
        # CLI args override config values when explicitly provided
        project = project or wandb_cfg.get("project") or "cfg-cfm"
        entity = entity or wandb_cfg.get("entity")
        run_name = run_name or wandb_cfg.get("run_name") or cfg.get("name")
        group = group or wandb_cfg.get("group")
        tags = tags if tags is not None else wandb_cfg.get("tags")
        mode = mode or wandb_cfg.get("mode") or os.environ.get("WANDB_MODE")
        dir = dir or wandb_cfg.get("dir")
        if dir is not None:
            os.makedirs(dir, exist_ok=True)
        self.run = wandb.init(
            project=project,
            entity=entity,
            name=run_name,
            group=group,
            tags=tags,
            mode=mode,
            dir=dir,
            config=cfg,
            resume=resume,
            reinit=True,
        )
        self.enabled = True

    def log(self, metrics: Dict[str, Any], step: Optional[int] = None) -> None:
        if not self.enabled or wandb is None or self.run is None:
            return
        if step is None:
            self.run.log(metrics)
        else:
            self.run.log(metrics, step=step)

    def log_summary(self, summary: Dict[str, Any]) -> None:
        if not self.enabled or wandb is None or self.run is None:
            return
        for k, v in summary.items():
            self.run.summary[k] = v

    def watch(self, model, log: str = "gradients", log_freq: int = 100) -> None:
        if not self.enabled or wandb is None or self.run is None:
            return
        try:
            wandb.watch(model, log=log, log_freq=log_freq)
        except Exception:
            pass

    def finish(self) -> None:
        if not self.enabled or wandb is None or self.run is None:
            return
        self.run.finish()
        self.run = None
        self.enabled = False


def maybe_init_wandb(cfg: Dict[str, Any], *, disabled: bool = False, **kwargs) -> WandbLogger:
    """Build a logger, initialising wandb when the config enables it."""
    logger = WandbLogger()
    if disabled:
        return logger
    wandb_cfg = cfg.get("wandb", {}) if isinstance(cfg, dict) else {}
    if not wandb_cfg.get("enabled", False):
        return logger
    if wandb is None:
        return logger
    logger.init(cfg, **kwargs)
    return logger


__all__ = ["WandbLogger", "maybe_init_wandb"]
