"""A result has to say what experiment produced it.

Months later, `samples_cfp.jsonl` under a directory name is not an answer to
"what was this measuring". The metadata carries the condition in full, in
English and in its axes, and where the data came from.
"""
import json

import pytest

from cfp_eval.backends.base import GenerationParams
from cfp_eval.backends.local import EchoBackend
from cfp_eval.runner import run_condition, run_grouped

CONDITION = {
    "history": "wrong_user", "user_source": "human", "gen_arch": "multi_agent",
    "pref_protocol": "informed_prior", "sign": "free", "utility_model": "primary",
    "regime": "base", "counterfactual": "none", "seed": 0,
}


def _condition_file(tmp_path, name="conv-finre-plus__hist-wrong_user",
                    condition=None, n=2):
    path = tmp_path / f"{name}.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for i in range(1, n + 1):
            handle.write(json.dumps({
                "id": f"User_0_step_{i}", "user_id": f"User_{i}", "step": i,
                "messages": [{"role": "user", "content": "rank"}],
                "prompt": "[USER]\nrank",
                "labels": {"user_choice": "AMZN"},
                "meta": {"candidate_tickers": ["AMZN", "TSLA"],
                         "condition": condition or CONDITION,
                         "tape_id": "sha256:abc"},
            }) + "\n")
    return path


def _meta(tmp_path, path, **kwargs):
    run_condition(EchoBackend(), path, tmp_path / "out",
                  params=GenerationParams(), model_name="m", **kwargs)
    name = path.stem
    return json.loads((tmp_path / "out" / name / "m" / "run_meta.json")
                      .read_text(encoding="utf-8"))


def test_the_metadata_says_what_the_condition_tests(tmp_path):
    meta = _meta(tmp_path, _condition_file(tmp_path))
    assert "wrong_user" in meta["experiment"]["summary"] or \
        "another participant" in meta["experiment"]["summary"]
    assert meta["condition_axes"]["history"] == "wrong_user"
    assert meta["condition_axes"]["gen_arch"] == "multi_agent"


def test_the_metadata_says_where_the_data_came_from(tmp_path):
    path = _condition_file(tmp_path)
    (path.parent / f"{path.stem}.source.json").write_text(json.dumps(
        {"kind": "hub", "repo_id": "YanAdjeNole/conv-finre-plus",
         "config": "hist-wrong_user"}), encoding="utf-8")
    meta = _meta(tmp_path, path)
    assert meta["dataset"]["kind"] == "hub"
    assert meta["dataset"]["repo_id"] == "YanAdjeNole/conv-finre-plus"
    assert meta["dataset"]["config"] == "hist-wrong_user"
    assert meta["dataset"]["tape_id"] == "sha256:abc"
    assert meta["dataset"]["n_users"] == 2


def test_a_local_run_records_the_file_it_read(tmp_path):
    meta = _meta(tmp_path, _condition_file(tmp_path, name="hist-full__local"))
    assert meta["dataset"]["kind"] == "local"
    assert meta["dataset"]["path"].endswith("hist-full__local.jsonl")


def test_the_prompt_form_is_recorded(tmp_path):
    meta = _meta(tmp_path, _condition_file(tmp_path))
    assert meta["prompt_form"] == "prompt"


def test_a_reused_condition_describes_itself_too(tmp_path):
    """A follower's answers came from elsewhere; what it measures is its own."""
    a = _condition_file(tmp_path, "grp__hist-full",
                        condition={**CONDITION, "history": "full"})
    b = _condition_file(tmp_path, "grp__util-vol",
                        condition={**CONDITION, "history": "full",
                                   "utility_model": "vol"})
    run_grouped(EchoBackend(), [a, b], tmp_path / "out",
                params=GenerationParams(), model_name="m")
    meta = json.loads((tmp_path / "out" / "grp__util-vol" / "m" /
                       "run_meta.json").read_text(encoding="utf-8"))
    assert meta["answers_reused_from"] == "grp__hist-full"
    assert meta["condition_axes"]["utility_model"] == "vol"
    assert "vol" in meta["experiment"]["summary"] or \
        "volatility" in meta["experiment"]["summary"]
