"""What every backend has to provide.

One method, taking a batch. Local engines are several times faster given all
the prompts at once than one at a time, and an API backend can turn a batch
into concurrent requests, so the batch is the unit even where a backend
answers serially underneath.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Protocol


@dataclass
class GenerationParams:
    """Decoding settings, named the same way across every backend."""

    temperature: float = 0.0
    top_p: float = 1.0
    max_tokens: int = 512
    seed: int = 0
    # Some models reject `temperature` outright and some bill their reasoning
    # against max_tokens; both are per-model facts, so extras are passed
    # through rather than guessed at.
    extra: Dict[str, object] = field(default_factory=dict)


class Backend(Protocol):
    name: str
    model: str

    def generate(
        self, batch: List[List[Dict[str, str]]], params: GenerationParams
    ) -> List[str]:
        """One answer per conversation, in the order given.

        A failure for one item is returned as an empty string rather than
        raised: a single unparseable answer is a data point about the model,
        not a reason to discard the other nine hundred.
        """
        ...
