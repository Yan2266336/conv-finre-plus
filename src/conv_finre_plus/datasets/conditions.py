"""Experimental condition matrix (spec §6.1).

Conditions are declared as a baseline plus one-dimension sweeps. A blind full
cartesian product would be ~72k conditions, which is not runnable; the sweep
primitives keep each experiment to the one axis it is actually testing.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from pydantic import BaseModel, field_validator

HISTORY_MODES = (
    "market_only", "onboarding_only", "recent_3", "recent_5",
    "full", "shuffled", "wrong_user", "contradictory",
)
USER_SOURCES = ("human", "claude_code", "codex", "openclaw", "deepseek_harness")
GEN_ARCHES = ("multi_agent", "single_agent")
PREF_PROTOCOLS = (
    "prefix_only", "questionnaire_only", "informed_prior", "oracle")
PREF_SIGNS = ("constrained", "free")
UTILITY_MODELS = ("primary", "vol", "cvar_semivar", "questionnaire_ordinal")
REGIMES = ("base", "bull", "bear", "sideways", "transition")
COUNTERFACTUALS = (
    "none", "profile", "vol_tol_up", "vol_tol_down",
    "dd_aversion_up", "dd_aversion_down", "horizon_up", "horizon_down",
)

_DIMENSIONS: Dict[str, Sequence[str]] = {
    "history": HISTORY_MODES,
    "user_source": USER_SOURCES,
    "gen_arch": GEN_ARCHES,
    "pref_protocol": PREF_PROTOCOLS,
    "sign": PREF_SIGNS,
    "utility_model": UTILITY_MODELS,
    "regime": REGIMES,
    "counterfactual": COUNTERFACTUALS,
}

_SLUG_PREFIX = {
    "history": "hist", "user_source": "src", "gen_arch": "arch",
    "pref_protocol": "pref", "sign": "sign", "utility_model": "util",
    "regime": "regime", "counterfactual": "cf",
}


class Condition(BaseModel):
    history: str = "full"
    user_source: str = "human"
    gen_arch: str = "multi_agent"
    # informed_prior + a behavioural population prior: estimates come from
    # observed choices, with the prior only keeping early steps off the
    # degenerate corner (see common.preference.fit_loo_population_priors).
    pref_protocol: str = "informed_prior"
    sign: str = "free"
    utility_model: str = "primary"
    regime: str = "base"
    counterfactual: str = "none"
    seed: int = 0

    @field_validator(*_DIMENSIONS)
    @classmethod
    def _known_value(cls, value: str, info) -> str:
        allowed = _DIMENSIONS[info.field_name]
        if value not in allowed:
            raise ValueError(
                f"{value!r} is not a valid {info.field_name}; expected one of {allowed}"
            )
        return value

    def slug(self) -> str:
        return "__".join(
            f"{_SLUG_PREFIX[dim]}-{getattr(self, dim)}" for dim in _DIMENSIONS
        )

    def as_dict(self) -> Dict[str, Any]:
        return self.model_dump()


def baseline(**overrides: Any) -> Condition:
    return Condition(**overrides)


def sweep(
    dimension: str,
    values: Optional[Sequence[str]] = None,
    *,
    base: Optional[Condition] = None,
) -> List[Condition]:
    if dimension not in _DIMENSIONS:
        raise ValueError(
            f"unknown dimension {dimension!r}; expected one of {sorted(_DIMENSIONS)}"
        )
    chosen = list(values) if values is not None else list(_DIMENSIONS[dimension])
    for value in chosen:
        if value not in _DIMENSIONS[dimension]:
            raise ValueError(f"{value!r} is not a valid {dimension}")

    root = base or baseline()
    return [root.model_copy(update={dimension: value}) for value in chosen]


def primary_condition(
    specs: Sequence[Dict[str, Any]]
) -> Optional["Condition"]:
    """The condition a config declares as its baseline, if it declares one.

    Everything else in a config is a sweep away from this one, so it is the
    file worth naming. A config that only sweeps has no such centre and gets
    no short name rather than an arbitrary one.
    """
    for spec in specs:
        if "baseline" in spec:
            return baseline(**(spec.get("baseline") or {}))
    return None


def expand(
    specs: Sequence[Dict[str, Any]], max_conditions: int = 200
) -> List[Condition]:
    """Expand a config's condition specs, de-duplicating by slug.

    Each spec is either ``{"baseline": {...overrides}}`` or
    ``{"sweep": "<dimension>", "values": [...], "base": {...overrides}}``.
    """
    seen: Dict[str, Condition] = {}
    for spec in specs:
        if "sweep" in spec:
            base = baseline(**spec.get("base", {}))
            produced = sweep(spec["sweep"], spec.get("values"), base=base)
        elif "baseline" in spec:
            produced = [baseline(**(spec.get("baseline") or {}))]
        else:
            raise ValueError(f"condition spec needs 'sweep' or 'baseline': {spec}")

        for condition in produced:
            seen.setdefault(condition.slug(), condition)
        if len(seen) > max_conditions:
            raise ValueError(
                f"config expands to more than max_conditions={max_conditions} "
                f"conditions ({len(seen)} so far); narrow the sweeps"
            )
    return list(seen.values())
