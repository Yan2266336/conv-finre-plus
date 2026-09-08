"""Reading conditions from the Hub instead of from a directory.

The datasets live on the Hub now; a local directory still works, and both
produce the same records so a result does not depend on where it was read.
"""
import json

import pytest

from cfp_eval.dataset import (
    condition_source_name, read_condition, records_from_rows,
)


def _row(i):
    return {
        "id": f"User_0_step_{i}", "user_id": "User_0", "step": i, "date": "",
        "messages": [{"role": "advisor", "content": "hi"},
                     {"role": "user", "content": "hello"}],
        "prompt": "[ADVISOR]\nhi\n\n[USER]\nhello",
        "labels": {"utility_rank": ["AMZN"], "user_choice": "AMZN"},
        "meta": {"candidate_tickers": ["AMZN"]},
    }


def test_hub_rows_become_the_same_records_as_a_local_file(tmp_path):
    path = tmp_path / "hist-full__x.jsonl"
    path.write_text("\n".join(json.dumps(_row(i)) for i in (1, 2)) + "\n",
                    encoding="utf-8")
    local = read_condition(path)
    hub = records_from_rows([_row(1), _row(2)])
    assert [r.record_id for r in hub] == [r.record_id for r in local]
    assert [r.prompt for r in hub] == [r.prompt for r in local]
    assert [r.messages for r in hub] == [r.messages for r in local]
    assert [r.labels for r in hub] == [r.labels for r in local]


def test_a_hub_condition_is_named_by_repository_and_config():
    """Two repositories both have a `hist-full`; results must not collide."""
    a = condition_source_name("YanAdjeNole/conv-finre-plus", "hist-full")
    b = condition_source_name("YanAdjeNole/conv-finre-plus-single-agent",
                              "hist-full")
    assert a == "conv-finre-plus__hist-full"
    assert b == "conv-finre-plus-single-agent__hist-full"
    assert a != b


def test_hub_rows_with_no_prompt_are_refused():
    """A record with no flattened prompt cannot be sent in the default form,
    and finding that out at upload time beats finding it out per request."""
    row = _row(1)
    del row["prompt"]
    records = records_from_rows([row])
    from cfp_eval.dataset import as_sent

    with pytest.raises(ValueError, match="flattened prompt"):
        as_sent(records[0])


def test_a_hub_config_is_cached_as_a_local_condition_file(tmp_path, monkeypatch):
    """Downloading writes the same jsonl a local build would, so everything
    downstream -- grouping, resume, output paths -- has one code path."""
    import cfp_eval.dataset as dataset

    monkeypatch.setattr(dataset, "hub_configs",
                        lambda repo, patterns=None: ["hist-full", "hist-wrong_user"])
    monkeypatch.setattr(dataset, "read_hub_condition",
                        lambda repo, config: records_from_rows([_row(1)]))

    paths = dataset.materialize_hub_dataset(
        "YanAdjeNole/conv-finre-plus", cache_dir=tmp_path)
    assert [p.stem for p in paths] == [
        "conv-finre-plus__hist-full", "conv-finre-plus__hist-wrong_user"]
    assert dataset.read_condition(paths[0])[0].prompt.startswith("[ADVISOR]")


def test_a_cached_config_is_not_downloaded_twice(tmp_path, monkeypatch):
    import cfp_eval.dataset as dataset

    calls = []

    def _read(repo, config):
        calls.append(config)
        return records_from_rows([_row(1)])

    monkeypatch.setattr(dataset, "hub_configs", lambda repo, patterns=None: ["hist-full"])
    monkeypatch.setattr(dataset, "read_hub_condition", _read)

    dataset.materialize_hub_dataset("me/ds", cache_dir=tmp_path)
    dataset.materialize_hub_dataset("me/ds", cache_dir=tmp_path)
    assert calls == ["hist-full"], "the second run re-downloaded"


def test_a_condition_pattern_matches_the_name_the_run_reports(tmp_path, monkeypatch):
    """--condition takes the name that appears in the log and names the output
    directory, which for a Hub condition includes the repository."""
    import cfp_eval.dataset as dataset

    monkeypatch.setattr(dataset, "read_hub_condition",
                        lambda repo, config: records_from_rows([_row(1)]))
    monkeypatch.setattr(dataset, "_hub_config_names",
                        lambda repo: ["hist-full", "hist-wrong_user"])

    got = dataset.materialize_hub_dataset(
        "YanAdjeNole/conv-finre-plus", ["conv-finre-plus__hist-full"],
        cache_dir=tmp_path)
    assert [p.stem for p in got] == ["conv-finre-plus__hist-full"]


def test_a_bare_config_name_still_matches(tmp_path, monkeypatch):
    import cfp_eval.dataset as dataset

    monkeypatch.setattr(dataset, "read_hub_condition",
                        lambda repo, config: records_from_rows([_row(1)]))
    monkeypatch.setattr(dataset, "_hub_config_names",
                        lambda repo: ["hist-full", "hist-wrong_user"])

    got = dataset.materialize_hub_dataset("me/ds", ["hist-wrong_user"],
                                          cache_dir=tmp_path)
    assert [p.stem for p in got] == ["ds__hist-wrong_user"]
