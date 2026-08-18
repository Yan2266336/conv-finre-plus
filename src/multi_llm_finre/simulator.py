from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

from .agents import Agent
from .config import RunConfig
from .data_loading import build_user_cases, pick_best_market_source_summary, select_cases
from .market import (
    build_market_master_from_raw_data,
    build_market_master_from_summary_observations,
    calibrate_user_dna_standardized,
    get_ground_truth_ranks,
    load_raw_market_json,
    selection_lookup,
)
from .prompts import (
    advisor_system_prompt,
    advisor_user_prompt,
    generate_detailed_onboarding_prompt,
    user_prompt,
    user_system_prompt,
)
from .schemas import UserCase


def save_json(path: str | Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


TICKER_PATTERN = re.compile(r"\b(?:PG|MRK|VZ|LIN|XOM|JPM|AMZN|MMM|SPG|TSLA)\b")


def normalize_text(text: Optional[str]) -> str:
    if text is None:
        return ""
    text = text.strip()
    text = re.sub(r"^```(?:json|text)?", "", text, flags=re.IGNORECASE).strip()
    text = re.sub(r"```$", "", text).strip()
    return text


def parse_onboarding_plaintext(text: str) -> List[Dict[str, str]]:
    text = normalize_text(text)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    turns: List[Dict[str, str]] = []
    current_role = None
    current_content: List[str] = []

    def flush():
        nonlocal current_role, current_content
        if current_role and current_content:
            turns.append({"role": current_role, "content": " ".join(current_content).strip()})
        current_role = None
        current_content = []

    for line in lines:
        m = re.match(r"^(advisor|user)\s*:\s*(.*)$", line, flags=re.IGNORECASE)
        if m:
            flush()
            current_role = m.group(1).lower()
            current_content = [m.group(2).strip()] if m.group(2).strip() else []
        else:
            if current_role:
                current_content.append(line)

    flush()

    if not turns:
        raise ValueError(f"Could not parse onboarding plain text:\n{text[:1500]}")

    # enforce alternating and max 4 turns if possible
    cleaned: List[Dict[str, str]] = []
    for t in turns:
        role = t["role"] if t["role"] in {"advisor", "user"} else "user"
        cleaned.append({"role": role, "content": t["content"]})

    return cleaned[:4]


def extract_ticker(text: str) -> Optional[str]:
    text = normalize_text(text)
    matches = TICKER_PATTERN.findall(text.upper())
    return matches[-1] if matches else None


class MultiLLMConvFinRESimulator:
    def __init__(self, cfg: RunConfig):
        self.cfg = cfg
        self.user_cases: List[UserCase] = build_user_cases(cfg.questionnaire_excel_path, cfg.summaries_dir)
        if not self.user_cases:
            raise ValueError("No matched user cases were found from questionnaire and summaries.")

        if cfg.stock_json_path:
            raw_market = load_raw_market_json(cfg.stock_json_path)
            self.market_master, self.tickers = build_market_master_from_raw_data(raw_market)
        elif cfg.allow_market_reconstruction_from_summaries:
            source_case = pick_best_market_source_summary(self.user_cases)
            self.market_master, self.tickers = build_market_master_from_summary_observations(
                source_case.run_summary,
                warmup_pad_days=cfg.market_warmup_pad_days,
            )
        else:
            raise ValueError(
                "No stock_json_path provided and market reconstruction from summaries is disabled."
            )

        self.agents = {
            "utility_advisor": Agent.from_config(cfg.agents["utility_advisor"]),
            "momentum_advisor": Agent.from_config(cfg.agents["momentum_advisor"]),
            "risk_advisor": Agent.from_config(cfg.agents["risk_advisor"]),
            "user": Agent.from_config(cfg.agents["user"]),
        }

    def _call_onboarding(self, case: UserCase) -> List[Dict[str, Any]]:
        print(f"[Onboarding] Start: {case.name}")
        prompt = generate_detailed_onboarding_prompt(case.questionnaire)
        agent = self.agents["user"]
        provider = agent.provider
        old_max_tokens = provider.generation.max_output_tokens
        old_temperature = provider.generation.temperature
        provider.generation.max_output_tokens = max(old_max_tokens, 500)
        provider.generation.temperature = min(old_temperature, 0.4)

        try:
            raw = agent.generate(
                system_prompt="Return plain text only. Exactly 4 lines. Prefix each line with advisor: or user:. No JSON. No markdown.",
                user_prompt=prompt,
            )
            turns = parse_onboarding_plaintext(raw)
        except Exception as first_error:
            provider.generation.max_output_tokens = max(provider.generation.max_output_tokens, 800)
            retry_raw = agent.generate(
                system_prompt=(
                    "Return plain text only. Exactly 4 lines. Prefix each line with advisor: or user:. "
                    "No JSON. No markdown. Keep each line short."
                ),
                user_prompt=prompt,
            )
            try:
                turns = parse_onboarding_plaintext(retry_raw)
            except Exception as second_error:
                output_root = Path(self.cfg.output_dir) / self.cfg.run_name
                output_root.mkdir(parents=True, exist_ok=True)
                dump_path = output_root / f"{case.user_id}_onboarding_raw.txt"
                dump_path.write_text(normalize_text(retry_raw), encoding="utf-8")
                raise ValueError(
                    f"Failed onboarding for {case.name}. Raw output saved to {dump_path}. "
                    f"First error: {first_error}; Retry error: {second_error}"
                ) from second_error
        finally:
            provider.generation.max_output_tokens = old_max_tokens
            provider.generation.temperature = old_temperature

        print(f"[Onboarding] Done: {case.name}, turns={len(turns)}")
        return turns

    def _advisor_call(self, kind: str, system: str, user: str) -> Dict[str, Any]:
        agent = self.agents[f"{kind}_advisor"]
        provider = agent.provider
        print(f"[Advisor] Start: {kind} | provider={agent.provider_name} | model={agent.model_name}")

        old_max_tokens = provider.generation.max_output_tokens
        old_temperature = provider.generation.temperature
        provider.generation.max_output_tokens = max(old_max_tokens, 300)
        provider.generation.temperature = min(old_temperature, 0.2)

        raw = None
        try:
            raw = agent.generate(
                system_prompt=system,
                user_prompt=user,
            )
        finally:
            provider.generation.max_output_tokens = old_max_tokens
            provider.generation.temperature = old_temperature

        text = normalize_text(raw)
        if not text:
            output_root = Path(self.cfg.output_dir) / self.cfg.run_name
            output_root.mkdir(parents=True, exist_ok=True)
            dump_path = output_root / f"{kind}_advisor_raw_failure.txt"
            dump_path.write_text(raw or "", encoding="utf-8")
            raise ValueError(f"{kind} advisor returned empty text. Raw output saved to {dump_path}")

        parsed = {
            "advisor_message": text,
            "suggested_asset": extract_ticker(text),
            "confidence": None,
            "raw_text": raw,
            "provider": agent.provider_name,
            "model": agent.model_name,
        }
        print(f"[Advisor] Done: {kind}")
        return parsed

    def _user_call(self, system: str, user: str, chosen_asset: Optional[str] = None) -> Dict[str, Any]:
        agent = self.agents["user"]
        print(f"[User] Start | provider={agent.provider_name} | model={agent.model_name}")
        raw = agent.generate(system_prompt=system, user_prompt=user)
        text = normalize_text(raw)
        if not text:
            raise ValueError("USER model returned empty text")
        parsed_choice = chosen_asset if (self.cfg.enforce_user_ground_truth_choice and chosen_asset) else extract_ticker(text)
        parsed = {
            "user_message": text,
            "chosen_asset": parsed_choice,
            "confidence": None,
            "raw_text": raw,
            "provider": agent.provider_name,
            "model": agent.model_name,
        }
        print(f"[User] Done | chosen_asset={parsed.get('chosen_asset')}")
        return parsed

    def _feedback_for_step(self, case: UserCase, step_number: int) -> str:
        sel = selection_lookup(case.run_summary, step_number)
        if not sel:
            return "No explicit prior step feedback available."
        parts = []
        if "asset" in sel:
            parts.append(f"Previous choice: {sel['asset']}")
        if "reason" in sel and sel["reason"]:
            parts.append(f"Reason: {sel['reason']}")
        if "portfolio_after" in sel:
            parts.append(f"Portfolio after choice: {sel['portfolio_after']}")
        return " | ".join(parts) if parts else "No explicit prior step feedback available."

    def _run_single_step(self, case: UserCase, step_idx: int, history: List[Dict[str, Any]], lambda_i: float, gamma_i: float) -> Dict[str, Any]:
        step_number = step_idx + 1
        snap_info = self.market_master[f"step_{step_number}"]
        snapshot = snap_info["snapshot"]
        rankings = get_ground_truth_ranks(snapshot, self.tickers, lambda_i, gamma_i)
        feedback = self._feedback_for_step(case, step_number - 1)

        advisor_system = {
            "utility": advisor_system_prompt("utility"),
            "momentum": advisor_system_prompt("momentum"),
            "risk": advisor_system_prompt("risk"),
        }
        advisor_users = {
            "utility": advisor_user_prompt("utility", step_number, history, snapshot, feedback, rankings, lambda_i, gamma_i, self.cfg.recent_history_window),
            "momentum": advisor_user_prompt("momentum", step_number, history, snapshot, feedback, rankings, lambda_i, gamma_i, self.cfg.recent_history_window),
            "risk": advisor_user_prompt("risk", step_number, history, snapshot, feedback, rankings, lambda_i, gamma_i, self.cfg.recent_history_window),
        }

        if self.cfg.parallel_advisors:
            with ThreadPoolExecutor(max_workers=3) as ex:
                fut_utility = ex.submit(self._advisor_call, "utility", advisor_system["utility"], advisor_users["utility"])
                fut_momentum = ex.submit(self._advisor_call, "momentum", advisor_system["momentum"], advisor_users["momentum"])
                fut_risk = ex.submit(self._advisor_call, "risk", advisor_system["risk"], advisor_users["risk"])
                utility_turn = fut_utility.result()
                momentum_turn = fut_momentum.result()
                risk_turn = fut_risk.result()
        else:
            utility_turn = self._advisor_call("utility", advisor_system["utility"], advisor_users["utility"])
            momentum_turn = self._advisor_call("momentum", advisor_system["momentum"], advisor_users["momentum"])
            risk_turn = self._advisor_call("risk", advisor_system["risk"], advisor_users["risk"])

        selection = selection_lookup(case.run_summary, step_number)
        chosen_asset = selection.get("asset") if selection else None
        advisor_outputs = {
            "utility": utility_turn,
            "momentum": momentum_turn,
            "risk": risk_turn,
        }
        user_system = user_system_prompt()
        user_user_prompt = user_prompt(
            step_number,
            history,
            snapshot,
            feedback,
            advisor_outputs,
            chosen_asset,
            self.cfg.enforce_user_ground_truth_choice,
            self.cfg.recent_history_window,
        )
        user_turn = self._user_call(user_system, user_user_prompt, chosen_asset=chosen_asset)

        return {
            "step": step_number,
            "date": snap_info["date"],
            "market_snapshot": snapshot,
            "internal_ground_truth_rankings": rankings,
            "advisor_panel": advisor_outputs,
            "user_turn": user_turn,
            "feedback": feedback,
        }

    def run(self, user_name: Optional[str] = None, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        cases = select_cases(self.user_cases, start_index=0, limit=limit, user_name=user_name)
        output_root = Path(self.cfg.output_dir) / self.cfg.run_name
        output_root.mkdir(parents=True, exist_ok=True)

        manifest = []
        all_results: List[Dict[str, Any]] = []

        for case_idx, case in enumerate(cases):
            print(f"[Simulator] Running user {case_idx + 1}/{len(cases)}: {case.name}")
            onboarding_history = self._call_onboarding(case)
            history: List[Dict[str, Any]] = list(onboarding_history)

            lambda_i, gamma_i, hit_rate = calibrate_user_dna_standardized(case.run_summary, self.market_master, self.tickers)
            max_steps = min(self.cfg.max_steps, len(case.run_summary.get("selections", [])))
            step_results: List[Dict[str, Any]] = []

            for step_idx in range(self.cfg.start_index, max_steps):
                print(f"[Step] User={case.name} | step={step_idx + 1}/{max_steps}")
                step_output = self._run_single_step(case, step_idx, history, lambda_i, gamma_i)
                step_results.append(step_output)
                if self.cfg.save_history:
                    history.append(
                        {
                            "step": step_output["step"],
                            "advisor_panel": {
                                "utility": step_output["advisor_panel"]["utility"].get("advisor_message", ""),
                                "momentum": step_output["advisor_panel"]["momentum"].get("advisor_message", ""),
                                "risk": step_output["advisor_panel"]["risk"].get("advisor_message", ""),
                            },
                            "user_message": step_output["user_turn"].get("user_message", ""),
                            "chosen_asset": step_output["user_turn"].get("chosen_asset", ""),
                        }
                    )
                print(f"[Step] Done | User={case.name} | step={step_idx + 1}/{max_steps} | choice={step_output['user_turn'].get('chosen_asset')}")

            user_dir = output_root / case.user_id
            user_dir.mkdir(parents=True, exist_ok=True)
            result = {
                "user_id": case.user_id,
                "user_name": case.name,
                "calibrated_dna": {
                    "lambda_value": lambda_i,
                    "gamma_value": gamma_i,
                    "hit_rate": hit_rate,
                },
                "onboarding_history": onboarding_history,
                "conversation_history": history,
                "step_dialogues": step_results,
                "source_run_summary_path": case.run_summary_path,
            }
            save_json(user_dir / "full_conversation.json", result)
            all_results.append(result)
            manifest.append({
                "user_id": case.user_id,
                "user_name": case.name,
                "output_file": str((user_dir / 'full_conversation.json').relative_to(output_root.parent)),
            })

        save_json(output_root / "run_manifest.json", manifest)
        return all_results
