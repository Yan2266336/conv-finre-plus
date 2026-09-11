import json
import os
from pathlib import Path

import pytest

from cfp_eval.backends.base import GenerationParams
from cfp_eval.backends.factory import build_backend
from cfp_eval.backends.local import EchoBackend
from cfp_eval.dataset import answered_ids, find_conditions, read_condition
from cfp_eval.plan import group_by_prompts, prompt_fingerprint
from cfp_eval.runner import replay_group, run_condition, run_grouped

TICKERS = ["AMZN", "JPM", "LIN", "MMM", "MRK", "PG", "SPG", "TSLA", "VZ", "XOM"]


def _record(i, labels=None):
    # Real records carry both forms; `prompt` is the one sent by default.
    return {
        "id": f"User_0_step_{i}", "user_id": "User_0", "step": i, "date": "",
        "messages": [{"role": "user", "content": f"rank them at step {i}"}],
        "prompt": f"[USER]\nrank them at step {i}",
        "labels": labels or {"utility_rank": TICKERS, "user_choice": "AMZN"},
        "meta": {"candidate_tickers": TICKERS, "condition": {"history": "full"}},
    }


def _write(path, n=3, labels=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for i in range(1, n + 1):
            handle.write(json.dumps(_record(i, labels)) + "\n")
    return path


def _answer(order=None):
    return json.dumps({"final_rank": order or TICKERS})


def test_a_valid_permutation_is_recorded_as_one(tmp_path):
    cond = _write(tmp_path / "data" / "hist-full__x.jsonl")
    backend = EchoBackend(replies=[_answer()])
    report = run_condition(backend, cond, tmp_path / "out", batch_size=2)

    assert report.asked == 3 and report.perm_valid == 3 and report.json_valid == 3
    rows = [json.loads(l) for l in report.path.open()]
    assert [r["doc"]["id"] for r in rows] == [f"User_0_step_{i}" for i in (1, 2, 3)]


def test_an_unusable_answer_is_kept_rather_than_dropped(tmp_path):
    """A model that cannot produce a permutation is a finding, not an error.

    Dropping the record would quietly change the denominator every rate is
    computed over.
    """
    cond = _write(tmp_path / "data" / "hist-full__x.jsonl")
    backend = EchoBackend(replies=["I cannot rank these."])
    report = run_condition(backend, cond, tmp_path / "out", batch_size=2)

    assert report.asked == 3 and report.perm_valid == 0
    rows = [json.loads(l) for l in report.path.open()]
    assert len(rows) == 3
    assert rows[0]["filtered_resps"] == ["I cannot rank these."]


def test_a_partial_ranking_is_not_counted_as_valid(tmp_path):
    cond = _write(tmp_path / "data" / "hist-full__x.jsonl")
    backend = EchoBackend(replies=[json.dumps({"final_rank": TICKERS[:5]})])
    report = run_condition(backend, cond, tmp_path / "out", batch_size=2)
    assert report.json_valid == 3 and report.perm_valid == 0


def test_a_second_run_asks_only_for_what_is_missing(tmp_path):
    """Runs outlive job limits and API budgets, so resuming is the normal case."""
    cond = _write(tmp_path / "data" / "hist-full__x.jsonl", n=4)
    first = EchoBackend(replies=[_answer()])
    run_condition(first, cond, tmp_path / "out", batch_size=2, limit=2)

    second = EchoBackend(replies=[_answer()])
    report = run_condition(second, cond, tmp_path / "out", batch_size=2)
    assert report.reused == 2 and report.asked == 2
    assert len(second.seen) == 2


def test_no_resume_starts_the_file_again(tmp_path):
    cond = _write(tmp_path / "data" / "hist-full__x.jsonl")
    run_condition(EchoBackend(replies=[_answer()]), cond, tmp_path / "out")
    report = run_condition(EchoBackend(replies=[_answer()]), cond,
                           tmp_path / "out", resume=False)
    assert report.asked == 3 and report.reused == 0


def test_a_truncated_line_does_not_hide_the_records_after_it(tmp_path):
    path = tmp_path / "samples_cfp.jsonl"
    path.write_text(
        json.dumps({"doc": {"id": "User_0_step_1"}}) + "\n" + '{"doc": {"id"',
        encoding="utf-8")
    # The half-written line and everything after it must be redone.
    assert answered_ids(path) == {"User_0_step_1"}


def test_conditions_differing_only_in_labels_are_one_prompt_group(tmp_path):
    """Eight of the built conditions share a prompt set.

    Running them separately pays for the same completions eight times.
    """
    a = _write(tmp_path / "d" / "hist-full__util-primary.jsonl",
               labels={"utility_rank": TICKERS, "user_choice": "AMZN"})
    b = _write(tmp_path / "d" / "hist-full__util-vol.jsonl",
               labels={"utility_rank": list(reversed(TICKERS)), "user_choice": "TSLA"})
    c = _write(tmp_path / "d" / "hist-market_only__util-primary.jsonl", n=2)

    groups = group_by_prompts([a, b, c])
    assert prompt_fingerprint(a) == prompt_fingerprint(b)
    assert len(groups) == 2
    shared = [g for g in groups if len(g.paths) == 2][0]
    assert {p.name for p in shared.paths} == {a.name, b.name}


def test_the_group_is_asked_once_and_the_answers_fan_out(tmp_path):
    a = _write(tmp_path / "d" / "hist-full__util-primary.jsonl")
    b = _write(tmp_path / "d" / "hist-full__util-vol.jsonl",
               labels={"utility_rank": list(reversed(TICKERS)), "user_choice": "TSLA"})
    backend = EchoBackend(replies=[_answer()])
    reports = run_grouped(backend, [a, b], tmp_path / "out", model_name="m")

    assert len(backend.seen) == 3, "one call per record, not one per condition"
    asked = [r for r in reports if r.asked]
    echoed = [r for r in reports if not r.asked]
    assert len(asked) == 1 and len(echoed) == 1
    # The reused file carries its own labels, not the leader's.
    row = json.loads((tmp_path / "out" / "hist-full__util-vol" / "m"
                      / "samples_cfp.jsonl").open().readline())
    assert row["doc"]["labels"]["user_choice"] == "TSLA"
    assert row["filtered_resps"] == [_answer()]


def test_the_output_is_what_the_analysis_layer_reads(tmp_path):
    """No adapter between a run and the analysis.

    Parsing is imported from the analysis layer rather than reimplemented, so
    a response counted valid here is counted valid there.
    """
    from conv_finre_plus.analysis.loaders import load_samples

    cond = _write(tmp_path / "d" / "hist-full__x.jsonl")
    backend = EchoBackend(replies=[_answer()])
    report = run_condition(backend, cond, tmp_path / "out")

    rows = load_samples(report.path, model="m", condition_name="hist-full")
    assert len(rows) == 3
    assert rows[0].final_rank == TICKERS
    assert rows[0].perm_valid and rows[0].labels["user_choice"] == "AMZN"


def test_a_backend_returning_the_wrong_count_is_refused(tmp_path):
    class Short:
        name = "short"; model = "short"

        def generate(self, batch, params):
            return ["x"] * (len(batch) - 1)

    cond = _write(tmp_path / "d" / "hist-full__x.jsonl")
    with pytest.raises(RuntimeError, match="line up by position"):
        run_condition(Short(), cond, tmp_path / "out")


def test_unknown_backend_kind_is_named_in_the_error():
    with pytest.raises(ValueError, match="unknown backend kind"):
        build_backend({"kind": "not_a_backend"})


def test_a_quota_failure_is_not_retried():
    from cfp_eval.backends.api import _is_transient

    assert _is_transient(RuntimeError("429 rate limit, please slow down"))
    assert not _is_transient(RuntimeError("429 insufficient_quota"))
    assert not _is_transient(RuntimeError("invalid api key"))


def test_engine_specific_settings_reach_the_engine(monkeypatch):
    """The two engines name the same ideas differently.

    gpu_memory_utilization against mem_fraction_static: a config carrying one
    of them must not have it quietly dropped on the way through.
    """
    import sys, types

    seen = {}

    class FakeEngine:
        def __init__(self, **kwargs):
            seen.update(kwargs)

    fake_sgl = types.ModuleType("sglang"); fake_sgl.Engine = FakeEngine
    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoTokenizer = types.SimpleNamespace(
        from_pretrained=lambda *a, **k: object())
    monkeypatch.setitem(sys.modules, "sglang", fake_sgl)
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)

    from cfp_eval.backends.local import SGLangBackend
    SGLangBackend(model="m", mem_fraction_static=0.85)
    assert seen["mem_fraction_static"] == 0.85


def test_a_reasoning_block_does_not_hide_the_answer():
    """Qwen3 and its kin write their working first.

    Left in place, the first brace found belongs to the reasoning rather than
    to the answer -- and a run where every response opened with <think> parsed
    as zero valid rankings out of twenty.
    """
    from conv_finre_plus.analysis.loaders import parse_final_rank

    answer = json.dumps({"final_rank": TICKERS})
    assert parse_final_rank(f"<think>weighing it up</think>{answer}", TICKERS) == TICKERS
    # A brace inside the reasoning must not be mistaken for the answer.
    noise = '<think>maybe {"final_rank": ["TSLA"]}? no</think>' + answer
    assert parse_final_rank(noise, TICKERS) == TICKERS
    # Reasoning that never finished has no answer in it.
    assert parse_final_rank("<think>still going", TICKERS) is None


def test_a_limited_run_fans_out_only_what_it_asked_for(tmp_path):
    """A trial run answers a prefix, so the reuse covers the same prefix.

    Demanding answers for every record made `--limit 3` fail as though the
    prompt grouping were wrong.
    """
    a = _write(tmp_path / "d" / "hist-full__util-primary.jsonl", n=5)
    b = _write(tmp_path / "d" / "hist-full__util-vol.jsonl", n=5,
               labels={"utility_rank": TICKERS, "user_choice": "TSLA"})
    reports = run_grouped(EchoBackend(replies=[_answer()]), [a, b],
                          tmp_path / "out", model_name="m", limit=3)
    assert all(r.total == 3 for r in reports)
    rows = list((tmp_path / "out" / "hist-full__util-vol" / "m"
                 / "samples_cfp.jsonl").open())
    assert len(rows) == 3


def test_a_fully_resumed_condition_does_not_report_zero(tmp_path, capsys):
    """The share is over what was answered, not over what this run asked for.

    A condition served entirely from an earlier run asked for nothing, and
    dividing by that printed 0.0% for work that had succeeded.
    """
    cond = _write(tmp_path / "d" / "hist-full__x.jsonl", n=3)
    run_grouped(EchoBackend(replies=[_answer()]), [cond], tmp_path / "out",
                model_name="m")
    capsys.readouterr()

    run_grouped(EchoBackend(replies=[_answer()]), [cond], tmp_path / "out",
                model_name="m")
    line = capsys.readouterr().out
    assert "可解析排名 100.0%" in line, line
    assert "可解析排名 0.0%" not in line, line


def test_an_earlier_larger_run_does_not_inflate_a_smaller_one(tmp_path, capsys):
    """A file may hold more answers than this run reports on.

    Counting all of them against a `--limit 3` denominator produced 166.7%.
    """
    cond = _write(tmp_path / "d" / "hist-full__x.jsonl", n=10)
    run_condition(EchoBackend(replies=[_answer()]), cond, tmp_path / "out",
                  model_name="m", limit=10)
    capsys.readouterr()

    run_grouped(EchoBackend(replies=[_answer()]), [cond], tmp_path / "out",
                model_name="m", limit=3)
    line = capsys.readouterr().out
    assert "3 条" in line and "可解析排名 100.0%" in line, line


# --------------------------------------------------------------- publishing --

def _results_tree(tmp_path, text='{"final_rank": []}'):
    d = tmp_path / "out" / "cond" / "model"
    d.mkdir(parents=True)
    (d / "samples_cfp.jsonl").write_text(
        json.dumps({"doc": {"id": "User_0_step_1", "user_id": "User_0"},
                    "filtered_resps": [text]}) + "\n", encoding="utf-8")
    (d / "run_meta.json").write_text('{"model": "model"}', encoding="utf-8")
    return tmp_path / "out"


def _map(tmp_path, real="Ada Placeholder"):
    p = tmp_path / "pseudonym_map.json"
    p.write_text(json.dumps({"User_0": {"real": real, "pseudonym": "Alex"}}))
    return str(p)


def test_publishing_is_never_a_side_effect_of_evaluating(tmp_path):
    """An upload cannot be taken back, so it happens only when asked for."""
    from cfp_eval.hub import target_from_config

    assert target_from_config({}) is None
    assert target_from_config({"private": False}) is None
    assert target_from_config({"repo_id": "me/x"}).repo_id == "me/x"


def test_a_repository_is_private_unless_the_run_says_otherwise(tmp_path):
    from cfp_eval.hub import target_from_config

    assert target_from_config({"repo_id": "me/x"}).private is True
    assert target_from_config({"repo_id": "me/x", "private": False}).private is False
    # A command-line override beats the config either way.
    assert target_from_config({"repo_id": "me/x"}, {"private": False}).private is False
    assert target_from_config(
        {"repo_id": "me/x", "private": False}, {"private": True}).private is True


def test_results_naming_a_participant_are_not_published(tmp_path):
    """The check runs before anything leaves the machine, not after."""
    from cfp_eval.hub import HubTarget, upload_results

    root = _results_tree(tmp_path, text="I think Ada Placeholder would pick Amazon")
    target = HubTarget(repo_id="me/x", pseudonym_map=_map(tmp_path))
    with pytest.raises(RuntimeError, match="names a real participant"):
        upload_results(root, target, dry_run=True)


def test_results_are_not_published_unchecked(tmp_path):
    """Without the map there is no way to know, and no way is not a pass."""
    from cfp_eval.hub import HubTarget, upload_results

    root = _results_tree(tmp_path)
    target = HubTarget(repo_id="me/x", pseudonym_map=str(tmp_path / "absent.json"))
    with pytest.raises(RuntimeError, match="cannot be checked"):
        upload_results(root, target, dry_run=True)


def test_a_clean_tree_passes_and_reports_what_would_go(tmp_path):
    from cfp_eval.hub import HubTarget, describe, upload_results

    root = _results_tree(tmp_path)
    report = upload_results(
        root, HubTarget(repo_id="me/x", pseudonym_map=_map(tmp_path)),
        dry_run=True)
    assert len(report.files) == 2
    assert report.bytes_sent > 0
    assert "private" in describe(report, dry_run=True)


def test_public_is_spelled_out_in_the_report(tmp_path):
    from cfp_eval.hub import HubTarget, describe, upload_results

    root = _results_tree(tmp_path)
    report = upload_results(
        root, HubTarget(repo_id="me/x", private=False,
                        pseudonym_map=_map(tmp_path)), dry_run=True)
    assert "PUBLIC" in describe(report, dry_run=True)


def test_only_results_files_are_collected(tmp_path):
    from cfp_eval.hub import files_to_publish

    root = _results_tree(tmp_path)
    (root / "cond" / "model" / "scratch.txt").write_text("not a result")
    (root / "cond" / "model" / "notes.md").write_text("nor this")
    names = {p.name for p in files_to_publish(root)}
    assert names == {"samples_cfp.jsonl", "run_meta.json"}


def _forget_tokens(monkeypatch):
    """Unset every token variable, and have pytest restore them afterwards."""
    for var in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        monkeypatch.setenv(var, "placeholder")
        monkeypatch.delenv(var)


def _project(tmp_path, contents=""):
    root = tmp_path / "proj"
    (root / "outputs").mkdir(parents=True)
    (root / ".env").write_text(contents, encoding="utf-8")
    return root


def test_the_token_is_read_from_dotenv(tmp_path, monkeypatch):
    from cfp_eval.hub import HubTarget, resolve_token

    _forget_tokens(monkeypatch)
    root = _project(tmp_path, "HF_TOKEN=hf_written_in_dotenv\n")
    monkeypatch.chdir(root / "outputs")
    assert resolve_token(HubTarget(repo_id="me/x")) == "hf_written_in_dotenv"


def test_the_token_is_found_however_the_run_was_started(tmp_path, monkeypatch):
    """A job that starts in a subdirectory reads the same .env as one at the root."""
    from cfp_eval.hub import HubTarget, resolve_token

    _forget_tokens(monkeypatch)
    root = _project(tmp_path, "HF_TOKEN=hf_written_in_dotenv\n")
    deep = root / "outputs" / "cfp_eval" / "cond" / "model"
    deep.mkdir(parents=True)
    monkeypatch.chdir(deep)
    assert resolve_token(HubTarget(repo_id="me/x")) == "hf_written_in_dotenv"


def test_a_named_token_variable_is_read_from_dotenv_too(tmp_path, monkeypatch):
    from cfp_eval.hub import HubTarget, resolve_token

    _forget_tokens(monkeypatch)
    monkeypatch.setenv("MY_HF_TOKEN", "placeholder")
    monkeypatch.delenv("MY_HF_TOKEN")
    root = _project(tmp_path, "MY_HF_TOKEN=hf_named\n")
    monkeypatch.chdir(root / "outputs")
    target = HubTarget(repo_id="me/x", token_env="MY_HF_TOKEN")
    assert resolve_token(target) == "hf_named"


def test_a_missing_token_says_to_put_one_in_dotenv(tmp_path, monkeypatch):
    from cfp_eval.hub import HubTarget, resolve_token

    _forget_tokens(monkeypatch)
    root = _project(tmp_path, "# no token here\n")
    monkeypatch.chdir(root / "outputs")
    with pytest.raises(ValueError) as caught:
        resolve_token(HubTarget(repo_id="me/x"))
    message = str(caught.value)
    assert "HF_TOKEN" in message
    # The token has to be in .env: a cached CLI login is not a substitute,
    # because a scheduled job does not run as the person who logged in.
    assert str(root / ".env") in message
    assert "huggingface-cli" not in message


def test_a_relative_pseudonym_map_is_found_from_a_subdirectory(tmp_path, monkeypatch):
    """The safety check must not silently miss its map because of the cwd."""
    from cfp_eval.hub import real_names

    root = _project(tmp_path, "HF_TOKEN=x\n")
    (root / "data").mkdir()
    (root / "data" / "map.json").write_text(
        json.dumps({"User_0": {"real": "A Real Person", "pseudonym": "Ann"}}),
        encoding="utf-8")
    monkeypatch.chdir(root / "outputs")
    assert real_names("data/map.json") == ["A Real Person"]


def test_a_short_name_link_is_not_a_second_condition(tmp_path):
    """`main.jsonl` points at a condition file; selecting both would run the
    same prompts twice and file the answers under two names."""
    from cfp_eval.dataset import find_conditions

    root = tmp_path / "cfp_main"
    root.mkdir()
    real = root / "hist-full__src-human__arch-multi_agent.jsonl"
    real.write_text(json.dumps(_record(1)) + "\n", encoding="utf-8")
    (root / "main.jsonl").symlink_to(real.name)

    found = find_conditions(root)
    assert [p.name for p in found] == [real.name]


def test_the_short_name_still_selects_its_condition(tmp_path):
    """Asking for `main` must find the file, under its own condition name."""
    from cfp_eval.dataset import find_conditions

    root = tmp_path / "cfp_main"
    root.mkdir()
    real = root / "hist-full__src-human__arch-multi_agent.jsonl"
    real.write_text(json.dumps(_record(1)) + "\n", encoding="utf-8")
    (root / "main.jsonl").symlink_to(real.name)

    found = find_conditions(root, ["main"])
    assert [p.name for p in found] == [real.name]


def test_a_model_may_set_its_own_token_budget(tmp_path):
    """A reasoning model spends thousands of tokens working before it answers,
    and one global budget cannot suit it and gpt-4o at once. Qwen3.8-27B left
    55% of the main condition truncated mid-sentence at the shared 4096."""
    from cfp_eval.config import load_eval_config

    config = tmp_path / "models.yaml"
    config.write_text(
        "run_name: t\nmax_tokens: 4096\n"
        "models:\n"
        "  plain:\n    kind: echo\n    model: m\n"
        "  thinker:\n    kind: echo\n    model: m\n    max_tokens: 16384\n",
        encoding="utf-8")
    cfg = load_eval_config(config)
    assert cfg.params_for("plain").max_tokens == 4096
    assert cfg.params_for("thinker").max_tokens == 16384


def test_a_per_model_budget_does_not_leak_into_the_backend_spec(tmp_path):
    """`max_tokens` describes the request, not the connection; a backend that
    is handed it as a constructor argument fails on an unexpected keyword."""
    from cfp_eval.config import load_eval_config
    from cfp_eval.backends.factory import build_backend

    config = tmp_path / "models.yaml"
    config.write_text(
        "run_name: t\nmodels:\n  thinker:\n    kind: echo\n    model: m\n"
        "    max_tokens: 16384\n", encoding="utf-8")
    cfg = load_eval_config(config)
    backend = build_backend(cfg.models["thinker"])
    assert backend.model == "m"


def test_a_model_may_carry_request_extras(tmp_path):
    """Turning a reasoning model's thinking off is a per-model request field,
    not a decoding setting: SGLang takes it as chat_template_kwargs."""
    from cfp_eval.config import load_eval_config

    config = tmp_path / "models.yaml"
    config.write_text(
        "run_name: t\nmodels:\n"
        "  thinker:\n    kind: echo\n    model: m\n"
        "    extra:\n      extra_body:\n"
        "        chat_template_kwargs: {enable_thinking: false}\n",
        encoding="utf-8")
    cfg = load_eval_config(config)
    extra = cfg.params_for("thinker").extra
    assert extra["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False
    assert cfg.params_for("thinker").max_tokens == cfg.max_tokens


def test_request_extras_do_not_reach_the_backend_constructor(tmp_path):
    from cfp_eval.backends.factory import build_backend
    from cfp_eval.config import load_eval_config

    config = tmp_path / "models.yaml"
    config.write_text(
        "run_name: t\nmodels:\n  thinker:\n    kind: echo\n    model: m\n"
        "    extra: {extra_body: {a: 1}}\n", encoding="utf-8")
    cfg = load_eval_config(config)
    assert build_backend(cfg.models["thinker"]).model == "m"


def test_a_model_may_add_its_own_server_flags(tmp_path):
    """Some models need a flag no other model needs -- an architecture SGLang
    has no kernel for falls back to the transformers implementation -- and the
    launcher should not grow an option per model to say so."""
    from cfp_eval.backends.factory import serving_spec

    spec = {"kind": "sglang_served", "model": "org/M",
            "serve": {"tp": 2, "extra_args": "--model-impl transformers"}}
    assert serving_spec(spec)["extra_args"] == "--model-impl transformers"


def test_server_flags_are_quoted_for_the_launcher(tmp_path, capsys):
    """--describe is eval'd by a shell, so a value with spaces has to survive
    it as one variable rather than becoming several."""
    import sys

    from cfp_eval.cli import main

    config = tmp_path / "models.yaml"
    config.write_text(
        "run_name: t\nmodels:\n  m:\n    kind: sglang_served\n    model: org/M\n"
        "    serve: {tp: 2, extra_args: --model-impl transformers}\n",
        encoding="utf-8")
    argv = sys.argv
    sys.argv = ["cli", "--config", str(config), "--describe", "m"]
    try:
        main()
    finally:
        sys.argv = argv
    printed = capsys.readouterr().out
    assert "CFP_EXTRA_ARGS='--model-impl transformers'" in printed
