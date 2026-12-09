"""What a period search returns."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class Candidate:
    period: float  # days, after the fine search
    score: float  # share of the weighted variance a Fourier fit at this period explains, 0 to 1
    seed: float  # the period the method proposed, before the fine search
    source: str  # which method proposed it
    relation: str = "best"  # to the chosen period: best, half, double, third, triple, other


@dataclass(frozen=True)
class PeriodResult:
    period: float | None  # days; None when periodic is False
    score: float  # the score of the chosen period
    periodic: bool  # False: no candidate fits well enough (see min_score)
    candidates: list[Candidate] = field(default_factory=list)  # ranked, the chosen one first
    method: str = ""
    n_points: int = 0
    notes: dict = field(default_factory=dict)  # preset, weights version, limits that applied

    @property
    def confidence(self) -> float:
        """Not built yet. The score is not a probability: it has not been calibrated against known periods."""
        raise NotImplementedError("a calibrated confidence does not exist yet; use .score and .periodic")

    def to_row(self) -> dict:
        """A flat row for a table: no nested objects."""
        c2 = self.candidates[1] if len(self.candidates) > 1 else None
        return dict(period=self.period, score=self.score, periodic=self.periodic, method=self.method, n_points=self.n_points,
                    period_2=c2.period if c2 else None, score_2=c2.score if c2 else None, relation_2=c2.relation if c2 else None,
                    reason=self.notes.get("reason"))  # fmt: skip

    def to_dict(self) -> dict:
        return asdict(self)

    def plot(self, lc, ax=None):
        """The light curve folded at the chosen period, one colour per band. Needs matplotlib."""
        import matplotlib.pyplot as plt

        if self.period is None:
            raise ValueError("no period to fold at")
        ax = ax or plt.subplots(figsize=(6, 3.5))[1]
        for name, (t, y, e) in lc.bands().items():
            ax.errorbar((t / self.period) % 1.0, y, e, fmt=".", ms=3, lw=0.5, label=name or None)
        ax.invert_yaxis()
        ax.set(xlabel="phase", ylabel="magnitude", title=f"P = {self.period:.6g} d, score {self.score:.2f}")
        if any(lc.bands()):
            ax.legend(frameon=False)
        return ax
