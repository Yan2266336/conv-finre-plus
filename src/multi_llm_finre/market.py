from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize

from .schemas import UserCase


def calculate_max_drawdown(prices: List[float]) -> float:
    if not prices:
        return 0.0
    peak = prices[0]
    mdd = 0.0
    for p in prices:
        peak = max(peak, p)
        dd = (peak - p) / peak if peak > 0 else 0.0
        mdd = max(mdd, dd)
    return mdd


def cross_sectional_scale(x: np.ndarray) -> np.ndarray:
    std = np.std(x)
    if std < 1e-12:
        return x - np.mean(x)
    return (x - np.mean(x)) / std


def load_raw_market_json(stock_json_path: str) -> Dict[str, Any]:
    with open(stock_json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_market_master_from_raw_data(raw_data: Dict[str, Any]) -> tuple[Dict[str, Any], List[str]]:
    tickers = [key.replace("_DAILY_LAST30D", "") for key in raw_data.keys()]
    first_key = list(raw_data.keys())[0]
    dates = [entry["date"] for entry in raw_data[first_key]]
    daily_closes = {
        k.replace("_DAILY_LAST30D", ""): [e["close"] for e in raw_data[k]]
        for k in raw_data.keys()
    }

    market_master = {}
    for step in range(1, 24):
        window_start, window_end = step - 1, step + 5
        decision_date = dates[window_end + 1]
        snapshot = {}
        for ticker in tickers:
            prices = daily_closes[ticker][window_start:window_end + 1]
            daily_rets = np.diff(prices) / prices[:-1] if len(prices) > 1 else np.array([0.0])
            mu = float(np.mean(daily_rets))
            var = float(np.var(daily_rets))
            mdd = float(calculate_max_drawdown(prices))
            snapshot[ticker] = {
                "mu": mu,
                "var": var,
                "mdd": mdd,
                "7d_ret": f"{(prices[-1] / prices[0] - 1):.2%}" if prices[0] else "0.00%",
                "vol": f"{np.std(daily_rets):.4f}",
                "current_price": f"${prices[-1]:.2f}",
                "price_trend": [f"${p:.2f}" for p in prices],
            }
        market_master[f"step_{step}"] = {"date": decision_date, "snapshot": snapshot}
    return market_master, tickers


def build_market_master_from_summary_observations(
    market_source_summary: Dict[str, Any],
    warmup_pad_days: int = 7,
) -> tuple[Dict[str, Any], List[str]]:
    assets = market_source_summary["assets"]
    dates = market_source_summary["dates"]
    observations = market_source_summary.get("observations", [])
    if not observations:
        raise ValueError("Cannot reconstruct market tape because observations are empty.")

    # observations only expose day 7..29 closes. Pad missing warmup days 0..6 with day-7 close.
    daily_closes = {asset: [None] * len(dates) for asset in assets}
    first_obs = observations[0]["daily_close"]

    for asset in assets:
        for i in range(min(warmup_pad_days, len(dates))):
            daily_closes[asset][i] = float(first_obs[asset])

    for obs in observations:
        idx = int(obs["new_day_idx"])
        close_map = obs["daily_close"]
        for asset in assets:
            daily_closes[asset][idx] = float(close_map[asset])

    # Forward-fill any missing interior values if some summaries had partial observations.
    for asset in assets:
        last_seen = None
        for i in range(len(dates)):
            if daily_closes[asset][i] is not None:
                last_seen = daily_closes[asset][i]
            elif last_seen is not None:
                daily_closes[asset][i] = last_seen
        # Back-fill any remaining leading gaps if needed.
        next_seen = None
        for i in range(len(dates) - 1, -1, -1):
            if daily_closes[asset][i] is not None:
                next_seen = daily_closes[asset][i]
            elif next_seen is not None:
                daily_closes[asset][i] = next_seen

    market_master = {}
    for step in range(1, 24):
        window_start, window_end = step - 1, step + 5
        decision_date = dates[min(window_end + 1, len(dates) - 1)]
        snapshot = {}
        for ticker in assets:
            prices = [float(x) for x in daily_closes[ticker][window_start:window_end + 1]]
            daily_rets = np.diff(prices) / prices[:-1] if len(prices) > 1 else np.array([0.0])
            mu = float(np.mean(daily_rets))
            var = float(np.var(daily_rets))
            mdd = float(calculate_max_drawdown(prices))
            snapshot[ticker] = {
                "mu": mu,
                "var": var,
                "mdd": mdd,
                "7d_ret": f"{(prices[-1] / prices[0] - 1):.2%}" if prices[0] else "0.00%",
                "vol": f"{np.std(daily_rets):.4f}",
                "current_price": f"${prices[-1]:.2f}",
                "price_trend": [f"${p:.2f}" for p in prices],
            }
        market_master[f"step_{step}"] = {"date": decision_date, "snapshot": snapshot}
    return market_master, assets


def calibrate_user_dna_standardized(run_data: Dict[str, Any], market_master: Dict[str, Any], tickers: List[str]) -> tuple[float, float, float]:
    ticker_to_idx = {t: i for i, t in enumerate(tickers)}
    trajectory = []
    for s in run_data["selections"]:
        step_idx = int(s["step"])
        if step_idx > 23:
            continue
        snap = market_master[f"step_{step_idx}"]["snapshot"]
        trajectory.append({
            "mus": np.array([snap[t]["mu"] for t in tickers]),
            "vars": np.array([snap[t]["var"] for t in tickers]),
            "dds": np.array([snap[t]["mdd"] for t in tickers]),
            "chosen_idx": ticker_to_idx[s["asset"]],
        })

    def nll_loss(params: np.ndarray) -> float:
        lam, gamma = float(params[0]), float(params[1])
        loss = 0.0
        for step in trajectory:
            mus_s = cross_sectional_scale(step["mus"])
            vars_s = cross_sectional_scale(step["vars"])
            dds_s = cross_sectional_scale(step["dds"])
            utilities = mus_s - lam * vars_s - gamma * dds_s
            max_u = np.max(utilities)
            exp_u = np.exp(utilities - max_u)
            probs = exp_u / (np.sum(exp_u) + 1e-10)
            loss -= float(np.log(probs[int(step["chosen_idx"])] + 1e-10))
        reg = 0.001 * lam**2 + 0.1 * gamma**2
        return float(loss + reg)

    res = minimize(
        nll_loss,
        x0=[1.0, 1.0],
        bounds=[(0.0, 1000.0), (0.0, 200.0)],
        method="L-BFGS-B",
    )
    lam, gamma = float(res.x[0]), float(res.x[1])
    hit_rate = evaluate_dna_hit_rate(lam, gamma, trajectory)
    return lam, gamma, hit_rate


def evaluate_dna_hit_rate(lam: float, gamma: float, trajectory: List[Dict[str, Any]]) -> float:
    if not trajectory:
        return 0.0
    hits = 0
    for step in trajectory:
        mus_s = cross_sectional_scale(step["mus"])
        vars_s = cross_sectional_scale(step["vars"])
        dds_s = cross_sectional_scale(step["dds"])
        utilities = mus_s - lam * vars_s - gamma * dds_s
        if int(np.argmax(utilities)) == int(step["chosen_idx"]):
            hits += 1
    return hits / len(trajectory)


def get_ground_truth_ranks(snapshot: Dict[str, Any], tickers: List[str], lambda_i: float, gamma_i: float) -> Dict[str, List[str]]:
    mus_raw = np.array([snapshot[tk]["mu"] for tk in tickers])
    vars_raw = np.array([snapshot[tk]["var"] for tk in tickers])
    mdds_raw = np.array([snapshot[tk]["mdd"] for tk in tickers])

    mus_s = cross_sectional_scale(mus_raw)
    vars_s = cross_sectional_scale(vars_raw)
    mdds_s = cross_sectional_scale(mdds_raw)

    utility_scores = {
        tickers[i]: float(mus_s[i] - lambda_i * vars_s[i] - gamma_i * mdds_s[i])
        for i in range(len(tickers))
    }
    safety_scores = {
        tickers[i]: float(lambda_i * vars_s[i] + gamma_i * mdds_s[i])
        for i in range(len(tickers))
    }

    util_rank = sorted(utility_scores.keys(), key=lambda x: utility_scores[x], reverse=True)
    momentum_rank = sorted(tickers, key=lambda x: snapshot[x]["mu"], reverse=True)
    safety_rank = sorted(safety_scores.keys(), key=lambda x: safety_scores[x])
    return {"utility": util_rank, "return": momentum_rank, "volatility": safety_rank}


def selection_lookup(run_summary: Dict[str, Any], step: int) -> Dict[str, Any] | None:
    for item in run_summary.get("selections", []):
        if int(item["step"]) == int(step):
            return item
    return None
