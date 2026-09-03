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


# The transcripts label a turn by who spoke, and the panel's speaker is
# `advisor`. No provider knows that role: OpenAI answers 400 `Invalid value:
# 'advisor'`, Anthropic accepts only user and assistant. The panel is the
# assistant side of the conversation, so that is what it becomes.
_ROLE_SENT_AS = {"advisor": "assistant", "assistant": "assistant",
                 "user": "user", "system": "system"}


def as_chat_turns(messages):
    """The same turns with roles a provider will accept.

    An unrecognised role raises rather than being guessed at: sending someone
    else's words under the wrong speaker changes what the model was asked, and
    silently.
    """
    turns = []
    for message in messages:
        role = message.get("role", "")
        if role not in _ROLE_SENT_AS:
            raise ValueError(
                f"no provider role for {role!r}; known speakers are "
                f"{sorted(_ROLE_SENT_AS)}"
            )
        turns.append({"role": _ROLE_SENT_AS[role],
                      "content": message.get("content", "")})
    return turns
