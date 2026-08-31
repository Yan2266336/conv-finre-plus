"""Locally served open-weight models, through vLLM or SGLang.

Both are given the whole batch at once. A chat model's prompt is built by its
own tokenizer's chat template rather than by concatenating roles here: the
template is part of the model, and a hand-rolled one silently changes what is
being measured -- Llama, Qwen and Mistral do not agree on where the system
message goes or how a turn is terminated.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from .base import GenerationParams


def _rendered(tokenizer, messages: List[Dict[str, str]]) -> str:
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True)


class VLLMBackend:
    """Offline vLLM engine. One process, one model, the batch in one call."""

    name = "vllm"

    def __init__(
        self,
        model: str,
        tensor_parallel_size: int = 1,
        max_model_len: Optional[int] = None,
        gpu_memory_utilization: float = 0.90,
        dtype: str = "auto",
        trust_remote_code: bool = True,
        engine_kwargs: Optional[Dict[str, Any]] = None,
        **extra: Any,
    ) -> None:
        from transformers import AutoTokenizer
        from vllm import LLM

        self.model = model
        self.tokenizer = AutoTokenizer.from_pretrained(
            model, trust_remote_code=trust_remote_code)
        kwargs: Dict[str, Any] = {
            "model": model,
            "tensor_parallel_size": tensor_parallel_size,
            "gpu_memory_utilization": gpu_memory_utilization,
            "dtype": dtype,
            "trust_remote_code": trust_remote_code,
        }
        if max_model_len:
            kwargs["max_model_len"] = max_model_len
        kwargs.update(extra)
        kwargs.update(engine_kwargs or {})
        self.engine = LLM(**kwargs)

    def generate(
        self, batch: List[List[Dict[str, str]]], params: GenerationParams
    ) -> List[str]:
        from vllm import SamplingParams

        prompts = [_rendered(self.tokenizer, m) for m in batch]
        sampling = SamplingParams(
            temperature=params.temperature or 0.0,
            top_p=params.top_p,
            max_tokens=params.max_tokens,
            seed=params.seed,
            **params.extra,
        )
        outputs = self.engine.generate(prompts, sampling)
        # vLLM may return completions out of order; each carries its index.
        answers = [""] * len(prompts)
        for i, out in enumerate(outputs):
            idx = int(getattr(out, "request_id", i)) if str(
                getattr(out, "request_id", i)).isdigit() else i
            answers[idx if idx < len(answers) else i] = (
                out.outputs[0].text if out.outputs else "")
        return answers


class SGLangBackend:
    """Offline SGLang engine, same contract as the vLLM one."""

    name = "sglang"

    def __init__(
        self,
        model: str,
        tensor_parallel_size: int = 1,
        max_model_len: Optional[int] = None,
        trust_remote_code: bool = True,
        engine_kwargs: Optional[Dict[str, Any]] = None,
        **extra: Any,
    ) -> None:
        import sglang as sgl
        from transformers import AutoTokenizer

        self.model = model
        self.tokenizer = AutoTokenizer.from_pretrained(
            model, trust_remote_code=trust_remote_code)
        kwargs: Dict[str, Any] = {
            "model_path": model,
            "tp_size": tensor_parallel_size,
            "trust_remote_code": trust_remote_code,
        }
        if max_model_len:
            kwargs["context_length"] = max_model_len
        # Engine-specific settings go straight through: the two engines name
        # the same ideas differently (gpu_memory_utilization against
        # mem_fraction_static), and a config that spells one wrong should say
        # so at startup rather than be silently dropped.
        kwargs.update(extra)
        kwargs.update(engine_kwargs or {})
        self.engine = sgl.Engine(**kwargs)

    def generate(
        self, batch: List[List[Dict[str, str]]], params: GenerationParams
    ) -> List[str]:
        prompts = [_rendered(self.tokenizer, m) for m in batch]
        sampling = {
            "temperature": params.temperature or 0.0,
            "top_p": params.top_p,
            "max_new_tokens": params.max_tokens,
            **params.extra,
        }
        outputs = self.engine.generate(prompts, sampling)
        return [(o.get("text") if isinstance(o, dict) else str(o)) or ""
                for o in outputs]

    def close(self) -> None:
        shutdown = getattr(self.engine, "shutdown", None)
        if callable(shutdown):
            shutdown()


class EchoBackend:
    """Answers from a fixed script. For tests and for smoke-checking a config."""

    name = "echo"

    def __init__(self, model: str = "echo", replies: Optional[List[str]] = None):
        self.model = model
        self.replies = replies or []
        self.seen: List[List[Dict[str, str]]] = []

    def generate(
        self, batch: List[List[Dict[str, str]]], params: GenerationParams
    ) -> List[str]:
        out = []
        for messages in batch:
            self.seen.append(messages)
            i = min(len(self.seen) - 1, len(self.replies) - 1)
            out.append(self.replies[i] if self.replies else "")
        return out
