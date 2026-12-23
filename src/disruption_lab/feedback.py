"""Append-only feedback with a strict realised/predicted separation.

v2 bug fixed: a *predicted* duration can never enter the posterior as an
observation. ``realized_outcome`` records require an observed duration
entered from the real world (operator-entered), stored in a different field
from ``predicted_duration_hours`` used only for scoring the parser.
"""

import json
from collections import defaultdict
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class FeedbackRecord(BaseModel):
    seq: int | None = None
    record_kind: Literal["realized_outcome", "decision"] = "decision"
    human_decision: Literal["approve", "reject", "override"] | None = None
    plan_id: str | None = None
    predicted_kind: str | None = None
    true_kind: str | None = None
    predicted_duration_hours: float | None = Field(default=None, ge=0.0)
    observed_duration_hours: float | None = Field(default=None, ge=0.0)
    observed_delay_hours: float | None = Field(default=None, ge=0.0)
    notes: str = ""

    @model_validator(mode="after")
    def _outcome_needs_observation(self) -> "FeedbackRecord":
        if self.record_kind == "realized_outcome" and self.observed_duration_hours is None:
            raise ValueError(
                "realized_outcome records require observed_duration_hours "
                "(a prediction is not an observation)"
            )
        return self


def _count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open(encoding="utf-8") as fh:
        return sum(1 for line in fh if line.strip())


def append_feedback(path: str | Path, record: FeedbackRecord) -> FeedbackRecord:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stored = record.model_copy(update={"seq": _count_lines(path) + 1})
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(stored.model_dump(mode="json"), ensure_ascii=False) + "\n")
    return stored


def load_feedback(path: str | Path) -> list[FeedbackRecord]:
    path = Path(path)
    if not path.exists():
        return []
    records = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                records.append(FeedbackRecord.model_validate_json(line))
    return records


def record_realized_outcome(
    path: str | Path,
    *,
    true_kind: str,
    observed_duration_hours: float,
    predicted_kind: str | None = None,
    predicted_duration_hours: float | None = None,
    observed_delay_hours: float | None = None,
    plan_id: str | None = None,
) -> FeedbackRecord:
    return append_feedback(
        path,
        FeedbackRecord(
            record_kind="realized_outcome",
            true_kind=true_kind,
            observed_duration_hours=observed_duration_hours,
            predicted_kind=predicted_kind,
            predicted_duration_hours=predicted_duration_hours,
            observed_delay_hours=observed_delay_hours,
            plan_id=plan_id,
        ),
    )


def update_duration_posterior(
    prior_mean: float, prior_var: float, observations: list[float], obs_var: float
) -> tuple[float, float]:
    """Normal-Normal update with an explicit observation variance."""
    if prior_var <= 0 or obs_var <= 0:
        raise ValueError("prior_var and obs_var must be positive")
    if not observations:
        return float(prior_mean), float(prior_var)
    prior_prec = 1.0 / prior_var
    post_prec = prior_prec + len(observations) / obs_var
    post_mean = (prior_mean * prior_prec + sum(observations) / obs_var) / post_prec
    return float(post_mean), float(1.0 / post_prec)


def duration_observations_by_kind(records: list[FeedbackRecord]) -> dict[str, list[float]]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for rec in records:
        if rec.record_kind != "realized_outcome" or rec.observed_duration_hours is None:
            continue
        key = rec.true_kind or rec.predicted_kind
        if key:
            grouped[key].append(float(rec.observed_duration_hours))
    return dict(grouped)


def load_duration_observations(path: str | Path) -> dict[str, list[float]]:
    return duration_observations_by_kind(load_feedback(path))
