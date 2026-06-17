"""Fog curriculum learning scheduler."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional, Tuple


@dataclass
class CurriculumStage:
    """A single stage in the fog curriculum."""

    name: str
    epoch_start_pct: float
    epoch_end_pct: float
    beta_range: Tuple[float, float]
    fog_prob: float


DEFAULT_CURRICULUM: List[CurriculumStage] = [
    CurriculumStage("foundation", 0.00, 0.25, (0.00, 0.20), 0.3),
    CurriculumStage("adaptation", 0.25, 0.55, (0.10, 0.60), 0.6),
    CurriculumStage("mastery",    0.55, 0.80, (0.30, 2.00), 0.8),
    CurriculumStage("extreme",    0.80, 1.00, (1.00, 5.00), 0.9),
]


class FogCurriculumScheduler:
    """Schedules fog difficulty across training epochs."""

    def __init__(
        self,
        total_epochs: int,
        curriculum: Optional[List[CurriculumStage]] = None,
    ) -> None:
        self.total_epochs = total_epochs
        self.curriculum = curriculum or DEFAULT_CURRICULUM
        self._log = logging.getLogger("foggydetect.curriculum")

    def get_params(self, epoch: int) -> CurriculumStage:
        """Return the curriculum stage for a given epoch."""
        progress = epoch / max(self.total_epochs - 1, 1)
        for stage in self.curriculum:
            if stage.epoch_start_pct <= progress < stage.epoch_end_pct:
                return stage
        return self.curriculum[-1]

    def log_schedule(self) -> None:
        """Log the full curriculum schedule."""
        self._log.info("Fog curriculum schedule:")
        for stage in self.curriculum:
            ep_start = int(stage.epoch_start_pct * self.total_epochs)
            ep_end = int(stage.epoch_end_pct * self.total_epochs)
            self._log.info(
                "  [%s] epochs %d–%d | beta %.2f–%.2f | fog_prob %.1f",
                stage.name,
                ep_start,
                ep_end,
                stage.beta_range[0],
                stage.beta_range[1],
                stage.fog_prob,
            )

    def summary_dict(self) -> List[dict]:
        """Return a list of dicts describing the curriculum."""
        rows = []
        for stage in self.curriculum:
            ep_start = int(stage.epoch_start_pct * self.total_epochs)
            ep_end = int(stage.epoch_end_pct * self.total_epochs)
            rows.append(
                {
                    "name": stage.name,
                    "epoch_start": ep_start,
                    "epoch_end": ep_end,
                    "beta_min": stage.beta_range[0],
                    "beta_max": stage.beta_range[1],
                    "fog_prob": stage.fog_prob,
                }
            )
        return rows
