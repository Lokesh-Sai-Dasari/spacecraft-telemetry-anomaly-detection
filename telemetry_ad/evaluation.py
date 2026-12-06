"""Event-level scoring, as in Hundman et al. (2018) Sec. 4.

* A labeled anomaly sequence is a true positive if at least one predicted
  sequence overlaps it (any overlap, inclusive ends); otherwise it is a
  false negative.
* A predicted sequence that overlaps no labeled sequence is a false positive.

Counts are summed over channels before computing precision / recall / F0.5.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

Seq = tuple[int, int]


def overlaps(a: Seq, b: Seq) -> bool:
    return a[0] <= b[1] and b[0] <= a[1]


@dataclass
class EventCounts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def __add__(self, other: "EventCounts") -> "EventCounts":
        return EventCounts(self.tp + other.tp, self.fp + other.fp, self.fn + other.fn)

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    def f_beta(self, beta: float = 0.5) -> float:
        p, r = self.precision, self.recall
        b2 = beta * beta
        return (1 + b2) * p * r / (b2 * p + r) if (p + r) else 0.0

    def summary(self) -> dict:
        return {**asdict(self), "precision": round(self.precision, 4),
                "recall": round(self.recall, 4), "f0.5": round(self.f_beta(0.5), 4)}


def score_channel(predicted: list[Seq], labeled: list[Seq]) -> EventCounts:
    tp = sum(any(overlaps(lab, pred) for pred in predicted) for lab in labeled)
    fp = sum(not any(overlaps(pred, lab) for lab in labeled) for pred in predicted)
    return EventCounts(tp=tp, fp=fp, fn=len(labeled) - tp)


def score_many(results: dict[str, tuple[list[Seq], list[Seq]]]) -> EventCounts:
    """``results`` maps channel id -> (predicted, labeled)."""
    total = EventCounts()
    for predicted, labeled in results.values():
        total = total + score_channel(predicted, labeled)
    return total
