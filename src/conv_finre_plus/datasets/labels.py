"""Per-condition label construction (spec §6.2)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..common.market import MarketTape
from ..common.preference import ChoiceObservation, estimate_preference
from ..common.references import build_reference_views
from ..common.schemas import SnapshotEntry
from ..common.utility import extract_features


def questionnaire_ordinal_scores(
    snapshot: Dict[str, SnapshotEntry],
    tickers: List[str],
    risk_score: float,
) -> Dict[str, float]:
    """Non-inverse-optimization baseline (spec §5.13, Alternative 3).

    The user's questionnaire risk score r in [0, 1] blends return-seeking
    against risk-avoidance directly, with no parameter fitting at all.
    """
    feats = extract_features(snapshot, tickers, model="primary", standardize=True)
    blended = risk_score * feats.gain - (1.0 - risk_score) * (
        feats.risk_a + feats.risk_b
    ) / 2.0
    return {t: float(v) for t, v in zip(tickers, blended)}


class LabelBuilder:
    def __init__(
        self,
        tape: MarketTape,
        tickers: List[str],
        trajectory: Sequence[ChoiceObservation],
        prior: Tuple[float, float] = (0.0, 0.0),
        utility_model: str = "primary",
        pref_protocol: str = "questionnaire_prior",
        questionnaire_score: Optional[float] = None,
        precision: float = 0.01,
    ) -> None:
        self.tape = tape
        self.tickers = list(tickers)
        self.trajectory = list(trajectory)
        self.prior = prior
        self.utility_model = utility_model
        self.pref_protocol = pref_protocol
        self.questionnaire_score = questionnaire_score
        self.precision = precision
        self._choice_by_step = {
            obs.step: self.tickers[obs.chosen_idx] for obs in self.trajectory
        }
        # Prefix protocols refit lambda/gamma per step for both signs, and the
        # builder asks for the same step more than once. Without this cache a
        # 50-user x 23-step run does thousands of redundant optimisations.
        self._cache: Dict[int, Dict[str, Any]] = {}

    def _user_choice(self, step: int) -> str:
        return self._choice_by_step.get(step, "")

    def _ordinal_labels(self, step: int) -> Dict[str, Any]:
        if self.questionnaire_score is None:
            raise ValueError(
                "utility_model='questionnaire_ordinal' needs a questionnaire_score"
            )
        snapshot = self.tape.snapshot(step)
        scores = questionnaire_ordinal_scores(
            snapshot, self.tickers, self.questionnaire_score
        )
        ranked = sorted(self.tickers, key=lambda t: scores[t], reverse=True)
        return {
            "utility_rank": ranked,
            "revealed_rank": ranked,
            "momentum_rank": sorted(
                self.tickers, key=lambda t: snapshot[t].mu, reverse=True),
            "safety_rank": sorted(self.tickers, key=lambda t: scores[t]),
            "user_choice": self._user_choice(step),
            "utility_scores": scores,
            "revealed_scores": scores,
            "u_best": max(scores.values()),
            "u_worst": min(scores.values()),
            "lambda_constrained": 0.0,
            "gamma_constrained": 0.0,
            "lambda_free": 0.0,
            "gamma_free": 0.0,
            "n_evidence_steps": 0,
        }

    def for_step(self, step: int) -> Dict[str, Any]:
        if step in self._cache:
            return self._cache[step]
        labels = self._compute(step)
        self._cache[step] = labels
        return labels

    def _compute(self, step: int) -> Dict[str, Any]:
        if self.utility_model == "questionnaire_ordinal":
            return self._ordinal_labels(step)

        constrained = estimate_preference(
            self.pref_protocol, "constrained", self.trajectory, step,
            prior=self.prior, precision=self.precision,
        )
        free = estimate_preference(
            self.pref_protocol, "free", self.trajectory, step,
            prior=self.prior, precision=self.precision,
        )
        views = build_reference_views(
            self.tape.snapshot(step), self.tickers,
            lam_c=constrained.lambda_value, gam_c=constrained.gamma_value,
            lam_f=free.lambda_value, gam_f=free.gamma_value,
            utility_model=self.utility_model,
        )
        return {
            "utility_rank": views.utility_rank,
            "revealed_rank": views.revealed_rank,
            "momentum_rank": views.momentum_rank,
            "safety_rank": views.safety_rank,
            "user_choice": self._user_choice(step),
            "utility_scores": views.utility_scores_map,
            "revealed_scores": views.revealed_scores_map,
            "u_best": views.u_best,
            "u_worst": views.u_worst,
            "lambda_constrained": constrained.lambda_value,
            "gamma_constrained": constrained.gamma_value,
            "lambda_free": free.lambda_value,
            "gamma_free": free.gamma_value,
            "n_evidence_steps": constrained.n_evidence_steps,
        }
