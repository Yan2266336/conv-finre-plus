"""Dialogue-level statistics for the single- vs multi-agent comparison (§5.7).

Section 5.7 asks whether multi-agent synthesis improves grounding or merely
makes preference cues more explicit and the text longer. These measures
separate the two: information density and risk-term rate detect "said more
about risk", diversity detects "said more different things", and factuality
detects "said more true things".
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .metrics_dialog import market_factuality
from .stats import cohens_d, paired_permutation_test

RISK_LEXICON = (
    "volatility", "volatile", "drawdown", "downside", "risk", "risky",
    "safe", "safety", "conservative", "aggressive", "loss", "losses",
    "protect", "preserve", "swing", "stable", "steady",
)

_WORD = re.compile(r"[a-z']+")
_NUMBER = re.compile(r"-?\$?\d+(?:\.\d+)?%?")


def _tokens(text: str) -> List[str]:
    return _WORD.findall((text or "").lower())


def information_density(text: str) -> Dict[str, float]:
    tokens = _tokens(text)
    if not tokens:
        return {"n_tokens": 0.0, "n_risk_terms": 0.0, "risk_term_rate": 0.0,
                "n_numbers": 0.0, "number_rate": 0.0}
    risk_terms = sum(int(t in RISK_LEXICON) for t in tokens)
    numbers = len(_NUMBER.findall(text or ""))
    return {
        "n_tokens": float(len(tokens)),
        "n_risk_terms": float(risk_terms),
        "risk_term_rate": risk_terms / len(tokens),
        "n_numbers": float(numbers),
        "number_rate": numbers / len(tokens),
    }


def type_token_ratio(text: str) -> float:
    tokens = _tokens(text)
    return len(set(tokens)) / len(tokens) if tokens else 0.0


def distinct_n(texts: Sequence[str], n: int = 2) -> float:
    """Fraction of distinct n-grams across a corpus."""
    grams: Counter = Counter()
    for text in texts:
        tokens = _tokens(text)
        grams.update(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))
    total = sum(grams.values())
    return len(grams) / total if total else 0.0


def semantic_diversity(texts: Sequence[str]) -> float:
    """Mean pairwise TF-IDF cosine distance.

    This is a lexical-overlap proxy, not a true semantic embedding: it cannot
    see that "calm week" and "low volatility" mean the same thing. A sentence
    embedding model would be better, but none is available offline here, so
    this is reported as a reproducible lower bound on semantic diversity.
    """
    corpus = [t for t in texts if (t or "").strip()]
    if len(corpus) < 2:
        return 0.0

    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    try:
        matrix = TfidfVectorizer().fit_transform(corpus)
    except ValueError:      # every document was stop words
        return 0.0
    similarity = cosine_similarity(matrix)
    upper = similarity[np.triu_indices_from(similarity, k=1)]
    return float(np.mean(1.0 - upper)) if upper.size else 0.0


_PER_TEXT_DIMENSIONS = ("n_tokens", "risk_term_rate", "number_rate",
                        "type_token_ratio")


def arm_comparison(
    single_texts_by_id: Dict[str, str],
    multi_texts_by_id: Dict[str, str],
    snapshots_by_id: Optional[Dict[str, Dict[str, Any]]] = None,
    n_perm: int = 5000,
    seed: int = 0,
) -> pd.DataFrame:
    """Paired single- vs multi-agent comparison across dialogue dimensions."""
    ids = sorted(set(single_texts_by_id) & set(multi_texts_by_id))
    if not ids:
        raise ValueError("no shared conversation ids between the two arms")

    rows: List[Dict[str, Any]] = []

    def add_paired(dimension: str, single: np.ndarray, multi: np.ndarray) -> None:
        diff, p = (paired_permutation_test(multi, single, ids, n_perm=n_perm,
                                           seed=seed)
                   if len(ids) >= 2 else (float("nan"), float("nan")))
        rows.append({
            "dimension": dimension,
            "single_agent": float(np.mean(single)),
            "multi_agent": float(np.mean(multi)),
            "diff": diff, "p_value": p,
            "cohens_d": cohens_d(multi, single),
            "n_items": float(len(ids)),
        })

    single_density = [information_density(single_texts_by_id[i]) for i in ids]
    multi_density = [information_density(multi_texts_by_id[i]) for i in ids]
    for dimension in _PER_TEXT_DIMENSIONS:
        if dimension == "type_token_ratio":
            single = np.array([type_token_ratio(single_texts_by_id[i]) for i in ids])
            multi = np.array([type_token_ratio(multi_texts_by_id[i]) for i in ids])
        else:
            single = np.array([d[dimension] for d in single_density])
            multi = np.array([d[dimension] for d in multi_density])
        add_paired(dimension, single, multi)

    if snapshots_by_id:
        single = np.array([
            market_factuality(single_texts_by_id[i],
                              snapshots_by_id.get(i, {}))["unsupported_rate"]
            for i in ids])
        multi = np.array([
            market_factuality(multi_texts_by_id[i],
                              snapshots_by_id.get(i, {}))["unsupported_rate"]
            for i in ids])
        add_paired("unsupported_rate", single, multi)

    # Corpus-level measures have no per-item pairing, so they are reported
    # without a test rather than with a fabricated one.
    for dimension, value_single, value_multi in (
        ("distinct_2",
         distinct_n([single_texts_by_id[i] for i in ids], 2),
         distinct_n([multi_texts_by_id[i] for i in ids], 2)),
        ("semantic_diversity",
         semantic_diversity([single_texts_by_id[i] for i in ids]),
         semantic_diversity([multi_texts_by_id[i] for i in ids])),
    ):
        rows.append({
            "dimension": dimension,
            "single_agent": value_single, "multi_agent": value_multi,
            "diff": value_multi - value_single,
            "p_value": float("nan"), "cohens_d": float("nan"),
            "n_items": float(len(ids)),
        })

    return pd.DataFrame(rows)
