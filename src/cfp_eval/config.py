"""Run configuration, read from YAML with ${VAR} resolved from the environment."""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from pydantic import BaseModel, Field

_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _resolve(value: Any) -> Any:
    if isinstance(value, str):
        return _VAR.sub(lambda m: os.environ.get(m.group(1), m.group(0)), value)
    if isinstance(value, dict):
        return {k: _resolve(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_resolve(v) for v in value]
    return value


class EvalRunConfig(BaseModel):
    run_name: str
    dataset_root: str = "outputs/cfp_datasets"
    # Substrings that select which condition files to run. Every condition for
    # every model is 14,490 prompts each, so the usual case is a few named ones.
    conditions: List[str] = Field(default_factory=list)
    output_root: str = "outputs/cfp_eval"

    # Where the conditions come from. Named repositories are downloaded once
    # into `hub_cache` and read from there afterwards, so a run from the Hub
    # and a run from a local build take the same path below this point.
    # Leave empty to use `dataset_root` alone.
    hub_datasets: List[str] = Field(default_factory=list)
    hub_cache: str = ".cache/cfp_datasets"

    models: Dict[str, Dict[str, Any]] = Field(default_factory=dict)

    temperature: Optional[float] = 0.0
    top_p: float = 1.0
    max_tokens: int = 512
    seed: int = 0
    batch_size: int = 32
    limit: Optional[int] = None
    resume: bool = True

    # How the conversation reaches the model. "prompt" sends it as one user
    # turn, flattened with each speaker named -- byte-identical whatever the
    # vendor, which is what makes cross-provider scores comparable. "messages"
    # sends chat turns instead, with the transcript's `advisor` role mapped to
    # `assistant`; no provider accepts `advisor` itself.
    prompt_form: str = "prompt"

    def params_for(self, model: str) -> "GenerationParams":
        """Decoding settings for one model: the run's, then its own overrides.

        One shared budget cannot fit both a model that answers in sixty tokens
        and one that reasons for three thousand first; the second silently
        returns half a sentence and scores as a failure.
        """
        from .backends.base import GenerationParams

        spec = self.models.get(model, {})
        return GenerationParams(
            temperature=spec.get("temperature", self.temperature),
            top_p=spec.get("top_p", self.top_p),
            max_tokens=int(spec.get("max_tokens", self.max_tokens)),
            seed=int(spec.get("seed", self.seed)),
            # Anything a provider takes that is not a decoding setting: which
            # model may be asked to stop reasoning, and how, is a fact about
            # that model rather than about the run.
            extra=dict(spec.get("extra") or {}),
        )

    # Where results may be published, if asked. Never published unless the
    # run says so: an upload cannot be taken back.
    hub: Dict[str, Any] = Field(default_factory=dict)


def load_eval_config(path: str | Path) -> EvalRunConfig:
    """Read a run config, with the project's .env already in the environment.

    Keys and tokens live in .env and nowhere else, so a config file carries the
    name of a variable and can be committed. The file is located by searching
    upwards from the run rather than assumed to be in the working directory,
    which is what lets the same config work from a shell and from sbatch.
    """
    from multi_llm_finre.env import load_dotenv_file

    load_dotenv_file()
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    cfg = EvalRunConfig(**_resolve(raw))
    # scripts/run_eval.sh --output sets this; the run, the resume and the
    # upload all follow it, so a separate experiment can be kept and
    # published apart from everything else under outputs/cfp_eval.
    override = os.environ.get("CFP_OUTPUT_ROOT")
    if override:
        cfg.output_root = override
    return cfg
