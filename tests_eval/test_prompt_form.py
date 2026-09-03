"""What actually reaches a provider.

The datasets carry an `advisor` role -- it comes from the author's original
eval files, where the panel's turns are labelled by who spoke. No provider
accepts it: OpenAI answers 400 `Invalid value: 'advisor'`, and Anthropic takes
only user and assistant. Every trial run so far happened to be `market_only`,
whose prompt is a single user turn, so nothing caught it.
"""
import json

import pytest

from cfp_eval.backends.base import GenerationParams
from cfp_eval.backends.local import EchoBackend
from cfp_eval.dataset import read_condition
from cfp_eval.runner import run_condition

ROLES = ["advisor", "user", "advisor", "user", "system", "user"]


def _condition(tmp_path, name="hist-full__x"):
    path = tmp_path / f"{name}.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for i in (1, 2):
            messages = [{"role": r, "content": f"{r}-{i}"} for r in ROLES]
            handle.write(json.dumps({
                "id": f"User_0_step_{i}", "user_id": "User_0", "step": i,
                "messages": messages,
                "prompt": "\n\n".join(
                    f"[{m['role'].upper()}]\n{m['content']}" for m in messages),
                "labels": {"user_choice": "AMZN"},
                "meta": {"candidate_tickers": ["AMZN", "TSLA"]},
            }) + "\n")
    return path


class Recorder(EchoBackend):
    """An EchoBackend that keeps what it was asked."""

    def __init__(self):
        super().__init__()
        self.seen = []

    def generate(self, prompts, params):
        self.seen.extend(prompts)
        return super().generate(prompts, params)


def test_a_record_carries_the_flat_prompt(tmp_path):
    record = read_condition(_condition(tmp_path))[0]
    assert record.prompt.startswith("[ADVISOR]")


def test_what_is_sent_uses_roles_a_provider_accepts(tmp_path):
    """No `advisor` may leave the machine, whichever form is sent."""
    backend = Recorder()
    run_condition(backend, _condition(tmp_path), tmp_path / "out",
                  params=GenerationParams(), model_name="rec")
    roles = {m["role"] for prompt in backend.seen for m in prompt}
    assert roles <= {"system", "user", "assistant"}, roles


def test_by_default_the_conversation_is_sent_as_one_user_turn(tmp_path):
    """One flattened prompt is byte-identical for every provider, which is what
    makes scores from different vendors comparable at all."""
    backend = Recorder()
    run_condition(backend, _condition(tmp_path), tmp_path / "out",
                  params=GenerationParams(), model_name="rec")
    first = backend.seen[0]
    assert len(first) == 1 and first[0]["role"] == "user"
    assert "[ADVISOR]" in first[0]["content"]


def test_chat_turns_can_be_asked_for_and_map_the_advisor_role(tmp_path):
    backend = Recorder()
    run_condition(backend, _condition(tmp_path), tmp_path / "out",
                  params=GenerationParams(), model_name="rec",
                  prompt_form="messages")
    roles = [m["role"] for m in backend.seen[0]]
    assert roles == ["assistant", "user", "assistant", "user", "system", "user"]


def test_an_unknown_role_is_refused_rather_than_guessed():
    from cfp_eval.backends.base import as_chat_turns

    with pytest.raises(ValueError, match="analyst"):
        as_chat_turns([{"role": "analyst", "content": "x"}])


def test_the_fingerprint_follows_what_is_sent(tmp_path):
    """Two conditions with the same messages but different flattened prompts
    are different prompts, and must not share one another's answers."""
    from cfp_eval.plan import prompt_fingerprint

    a = _condition(tmp_path, "a")
    b = tmp_path / "b.jsonl"
    rows = [json.loads(l) for l in a.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        row["prompt"] = row["prompt"] + "\n\nand one more thing"
    b.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    assert prompt_fingerprint(a) != prompt_fingerprint(b)
