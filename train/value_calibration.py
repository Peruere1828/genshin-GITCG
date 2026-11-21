"""Post-hoc calibration for the value head (W1-B gate of the human-level plan).

Why this exists
---------------
`reports/explore/value_truth_20261121.md` measured the value head on held-out
self-play games: it has real signal (Brier skill +29%, within-matchup AUC 0.69)
but it is **not calibrated enough to bootstrap from** — one bin in ``[0.2, 0.8]``
is 5.2pp off, and after a PG round the mean prediction drifts optimistic by ~6pp
(``r7``: 0.732 predicted vs 0.672 actual). Since ``--loss pg`` uses
``adv = G - V``, an optimistic critic shrinks every advantage.

Platt scaling fixes exactly this with two parameters and no extra data:

    p = sigmoid(a * v + b)

where ``v`` is the value head's raw output. ``a = 1, b = 0`` is the identity map
(pure sigmoid) so an unfitted checkpoint behaves exactly like before.

Everything here is engine-free and CPU-only; the fit needs only a held-out store
split (0 new games).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.nn import functional as F

__all__ = [
    "PlattCalibration",
    "expected_calibration_error",
    "binned_calibration",
    "auc_score",
    "gate_report",
]


@dataclass(frozen=True)
class PlattCalibration:
    """``p = sigmoid(a * v + b)`` fitted against held-out win labels."""

    a: float = 1.0
    b: float = 0.0

    def apply(self, values: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(float(self.a) * values + float(self.b))

    def as_dict(self) -> dict[str, float]:
        return {"a": float(self.a), "b": float(self.b)}

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.as_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "PlattCalibration":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(a=float(payload.get("a", 1.0)), b=float(payload.get("b", 0.0)))

    @classmethod
    def fit(
        cls,
        raw: torch.Tensor,
        labels: torch.Tensor,
        *,
        steps: int = 400,
        lr: float = 0.05,
        l2: float = 1e-3,
    ) -> "PlattCalibration":
        """Fit ``(a, b)`` by BCE, with a weak prior pulling it towards identity.

        ``l2`` keeps the fit from running away on a small or degenerate split
        (e.g. a val slice where one opponent is always won/lost): a calibration
        that cannot be trusted should stay close to ``sigmoid(v)``.
        """
        if raw.numel() == 0:
            return cls()
        raw = raw.detach().float().reshape(-1)
        labels = labels.detach().float().reshape(-1)
        if raw.shape != labels.shape:
            raise ValueError(f"raw {tuple(raw.shape)} != labels {tuple(labels.shape)}")
        a = torch.tensor(1.0, requires_grad=True)
        b = torch.tensor(0.0, requires_grad=True)
        opt = torch.optim.LBFGS([a, b], lr=lr, max_iter=steps, line_search_fn="strong_wolfe")

        def closure() -> torch.Tensor:
            opt.zero_grad()
            logits = a * raw + b
            loss = F.binary_cross_entropy_with_logits(logits, labels)
            loss = loss + l2 * ((a - 1.0) ** 2 + b**2)
            loss.backward()
            return loss

        opt.step(closure)
        fitted = cls(a=float(a.detach()), b=float(b.detach()))
        # A fit that reverses the ordering or collapses is worse than nothing.
        if not math.isfinite(fitted.a) or not math.isfinite(fitted.b) or fitted.a <= 0.0:
            return cls()
        return fitted

    def metrics(self, raw: torch.Tensor, labels: torch.Tensor) -> dict[str, float]:
        return gate_report(self.apply(raw), labels)


def binned_calibration(
    probs: torch.Tensor, labels: torch.Tensor, *, n_bins: int = 10
) -> list[dict[str, float]]:
    """**Equal-width** bins over [0,1]: the standard calibration curve.

    Equal-width (not quantile) matters here: the gate asks "when the head says
    0.5, how often does it win?", and quantile bins would split a mass of tied or
    near-tied predictions arbitrarily (a constant 0.5 head would look wrongly
    miscalibrated). Empty bins are skipped.
    """
    probs = probs.detach().float().reshape(-1)
    labels = labels.detach().float().reshape(-1)
    if probs.numel() == 0:
        return []
    probs = probs.clamp(0.0, 1.0)
    rows: list[dict[str, float]] = []
    for k in range(int(n_bins)):
        lo = k / float(n_bins)
        hi = (k + 1) / float(n_bins)
        sel = (probs >= lo) & (probs < hi if k < n_bins - 1 else probs <= hi)
        count = int(sel.sum())
        if count == 0:
            continue
        rows.append(
            {
                "lo": lo,
                "hi": hi,
                "pred": float(probs[sel].mean()),
                "actual": float(labels[sel].mean()),
                "n": float(count),
            }
        )
    return rows


def expected_calibration_error(
    probs: torch.Tensor, labels: torch.Tensor, *, n_bins: int = 10
) -> float:
    rows = binned_calibration(probs, labels, n_bins=n_bins)
    n = sum(row["n"] for row in rows)
    if not n:
        return float("nan")
    return sum(abs(row["pred"] - row["actual"]) * row["n"] for row in rows) / n


def auc_score(probs: torch.Tensor, labels: torch.Tensor) -> float | None:
    """Rank AUC with tie averaging (``None`` when only one class is present)."""
    probs = probs.detach().float().reshape(-1)
    labels = labels.detach().float().reshape(-1)
    if probs.numel() == 0:
        return None
    order = torch.argsort(probs)
    x = probs[order]
    y = labels[order]
    ranks = torch.empty_like(x)
    i = 0
    while i < x.numel():
        j = i
        while j + 1 < x.numel() and float(x[j + 1]) == float(x[i]):
            j += 1
        ranks[i : j + 1] = (i + j) / 2.0 + 1.0
        i = j + 1
    positives = float(y.sum())
    negatives = float(y.numel() - positives)
    if positives == 0.0 or negatives == 0.0:
        return None
    return (float((ranks * y).sum()) - positives * (positives + 1.0) / 2.0) / (
        positives * negatives
    )


def gate_report(
    probs: torch.Tensor,
    labels: torch.Tensor,
    *,
    band: tuple[float, float] = (0.2, 0.8),
    max_error: float = 0.05,
    min_bin_n: int = 30,
) -> dict[str, float]:
    """W1-B gate metrics: worst in-band bin error and Brier skill vs constant.

    Bins with fewer than ``min_bin_n`` samples are ignored: a 2-sample bin at the
    edge of the band can show a 30pp error from pure sampling noise and would
    otherwise decide the gate (observed: ECE 0.5% but one n=2 bin "failing").
    """
    probs = probs.detach().float().reshape(-1)
    labels = labels.detach().float().reshape(-1)
    base = float(labels.mean()) if labels.numel() else 0.0
    brier = float(((probs - labels) ** 2).mean()) if labels.numel() else float("nan")
    brier_const = float(((torch.full_like(labels, base) - labels) ** 2).mean())
    in_band = (probs >= band[0]) & (probs <= band[1])
    worst = 0.0
    for k in range(5):
        lo = band[0] + (band[1] - band[0]) * k / 5
        hi = band[0] + (band[1] - band[0]) * (k + 1) / 5
        sel = in_band & (probs >= lo) & (probs < hi if k < 4 else probs <= hi)
        if int(sel.sum()) < max(1, int(min_bin_n)):
            continue
        worst = max(worst, abs(float(probs[sel].mean()) - float(labels[sel].mean())))
    return {
        "n": float(labels.numel()),
        "base_rate": base,
        "mean_pred": float(probs.mean()) if probs.numel() else float("nan"),
        "brier": brier,
        "brier_constant": brier_const,
        "brier_skill": (1.0 - brier / brier_const) if brier_const > 0 else float("nan"),
        "ece_decile": expected_calibration_error(probs, labels),
        "worst_band_bin_error": worst,
        "auc": auc_score(probs, labels) or float("nan"),
        "pass_band_error": float(worst < max_error),
    }
