"""The pseudonym map is the cohort's identity register, not a run's leftovers."""
import json

from conv_finre_plus.common.pseudonyms import write_map


def _cohort(n):
    return {f"User_{i}": {"real": f"Person {i}", "pseudonym": f"Pseudo{i}"}
            for i in range(n)}


def test_a_partial_run_does_not_narrow_the_map(tmp_path):
    """A two-participant run must not shrink the map the upload check reads.

    That check refuses to publish anything naming a participant. Rewriting the
    file with only this run's people leaves it describing two of them, and the
    check then passes forty untested names.
    """
    path = tmp_path / "pseudonym_map.json"
    write_map(_cohort(42), str(path))
    write_map(_cohort(2), str(path))
    assert len(json.loads(path.read_text(encoding="utf-8"))) == 42


def test_a_rerun_updates_the_people_it_covers(tmp_path):
    path = tmp_path / "pseudonym_map.json"
    write_map(_cohort(3), str(path))
    write_map({"User_1": {"real": "Renamed Person", "pseudonym": "Pseudo1"}},
              str(path))
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["User_1"]["real"] == "Renamed Person"
    assert saved["User_2"]["real"] == "Person 2"


def test_the_map_stays_in_participant_order(tmp_path):
    path = tmp_path / "pseudonym_map.json"
    write_map(_cohort(12), str(path))
    write_map({"User_0": {"real": "Person 0", "pseudonym": "Pseudo0"}}, str(path))
    keys = list(json.loads(path.read_text(encoding="utf-8")))
    assert keys == [f"User_{i}" for i in range(12)]


def test_a_damaged_map_is_not_silently_replaced(tmp_path):
    """Overwriting an unreadable map would hide that names were lost."""
    path = tmp_path / "pseudonym_map.json"
    path.write_text("{not json", encoding="utf-8")
    try:
        write_map(_cohort(2), str(path))
    except ValueError as error:
        assert "pseudonym_map.json" in str(error)
    else:
        raise AssertionError("expected a refusal to overwrite an unreadable map")


def test_the_map_is_read_from_the_project_root_whatever_the_cwd(tmp_path, monkeypatch):
    """Both the dataset publisher and the results publisher check against this
    list, so one reader, resolved the same way for both."""
    from conv_finre_plus.common.pseudonyms import read_map_names

    root = tmp_path / "proj"
    (root / "data" / "questionnaires").mkdir(parents=True)
    (root / ".env").write_text("HF_TOKEN=x\n", encoding="utf-8")
    (root / "data" / "questionnaires" / "m.json").write_text(json.dumps(
        {"User_0": {"real": "A Real Person", "pseudonym": "Ann"}}), encoding="utf-8")
    (root / "outputs").mkdir()
    monkeypatch.chdir(root / "outputs")
    assert read_map_names("data/questionnaires/m.json") == ["A Real Person"]


def test_a_missing_map_reads_as_no_names_not_an_error(tmp_path):
    from conv_finre_plus.common.pseudonyms import read_map_names

    assert read_map_names(tmp_path / "absent.json") == []


def test_a_common_english_word_is_not_evidence_of_a_name():
    """gpt-oss-120b reasons in prose, and one 'He' in 966 records was read as
    the surname of 'Yueru He'. It blocked the upload of a finished run, and the
    name it claimed to have found was never there."""
    from conv_finre_plus.common.pseudonyms import contains_any_name

    text = "He wants tax optimization, maybe prefer qualified dividends (PG, VZ)"
    assert contains_any_name(text, ["Yueru He"]) is None


def test_the_full_name_is_always_evidence():
    from conv_finre_plus.common.pseudonyms import contains_any_name

    assert contains_any_name("I think Yueru He would pick Amazon",
                             ["Yueru He"]) == "Yueru He"


def test_a_distinctive_given_name_alone_is_still_caught():
    """The point of matching parts: a model addresses someone by first name."""
    from conv_finre_plus.common.pseudonyms import contains_any_name

    assert contains_any_name("Thanks Xueqing, given your goals",
                             ["Xueqing Peng"]) == "Xueqing Peng"
    assert contains_any_name("Zhuohan, that fits your risk appetite",
                             ["Zhuohan Xie"]) == "Zhuohan Xie"


def test_short_or_ordinary_parts_are_not_matched_alone():
    from conv_finre_plus.common.pseudonyms import contains_any_name

    for text, name in [
        ("the bin is full", "Bin Xia"),
        ("Han dynasty pottery", "Yi Han"),
        ("a rose by any other name", "Rosie Guo"),
        ("wang is not a name here", "Yan Wang"),
    ]:
        assert contains_any_name(text, [name]) is None, f"{name} matched {text!r}"


def test_case_is_respected_so_prose_is_not_mistaken_for_a_name():
    from conv_finre_plus.common.pseudonyms import contains_any_name

    assert contains_any_name("the xueqing variable", ["Xueqing Peng"]) is None
