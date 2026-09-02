"""Finding the project's .env from wherever a run happens to start."""
import os

import pytest


def _project(tmp_path, contents="HF_TOKEN=hf_from_the_file\n"):
    root = tmp_path / "proj"
    (root / "outputs" / "runs").mkdir(parents=True)
    (root / ".env").write_text(contents, encoding="utf-8")
    return root


def test_dotenv_is_found_from_a_subdirectory(tmp_path, monkeypatch):
    from multi_llm_finre.env import find_dotenv

    root = _project(tmp_path)
    monkeypatch.chdir(root / "outputs" / "runs")
    assert find_dotenv() == root / ".env"


def test_the_nearest_dotenv_wins_over_an_outer_one(tmp_path, monkeypatch):
    from multi_llm_finre.env import find_dotenv

    outer = _project(tmp_path)
    inner = outer / "outputs"
    (inner / ".env").write_text("HF_TOKEN=inner\n", encoding="utf-8")
    monkeypatch.chdir(inner / "runs")
    assert find_dotenv() == inner / ".env"


def test_no_dotenv_anywhere_is_not_an_error(tmp_path, monkeypatch):
    from multi_llm_finre.env import find_dotenv

    bare = tmp_path / "bare"
    bare.mkdir()
    monkeypatch.chdir(bare)
    # The package's own root is the last resort; a real repo has one, so the
    # only claim here is that the search does not raise.
    assert find_dotenv() is None or find_dotenv().name == ".env"


def test_loading_reaches_the_environment_from_a_subdirectory(tmp_path, monkeypatch):
    from multi_llm_finre.env import load_dotenv_file

    monkeypatch.setenv("CFP_TEST_KEY", "placeholder")
    monkeypatch.delenv("CFP_TEST_KEY")
    root = _project(tmp_path, "CFP_TEST_KEY=found_it\n")
    monkeypatch.chdir(root / "outputs" / "runs")
    load_dotenv_file()
    assert os.environ["CFP_TEST_KEY"] == "found_it"


def test_the_project_root_is_where_the_dotenv_sits(tmp_path, monkeypatch):
    from multi_llm_finre.env import project_root

    root = _project(tmp_path)
    monkeypatch.chdir(root / "outputs" / "runs")
    assert project_root() == root


def test_a_git_checkout_without_a_dotenv_still_has_a_root(tmp_path, monkeypatch):
    from multi_llm_finre.env import project_root

    root = tmp_path / "checkout"
    (root / ".git").mkdir(parents=True)
    (root / "src").mkdir()
    monkeypatch.chdir(root / "src")
    assert project_root() == root
