"""Publishing the evaluation sets to the Hugging Face Hub.

One repository per experimental arm, one config per condition. A condition's
file name is all eight of its axes, which no one can pick out of a list, so a
config is named by what makes it different from the arm's baseline -- the
sweeps vary one axis each, so the names come out as `hist-wrong_user`,
`pref-oracle`, `util-vol`.

Nothing is uploaded that has not been read first. These are transcripts of
conversations with real people; the substitution of pseudonyms happens during
generation, and this is the check that it held.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .conditions import _DIMENSIONS, _SLUG_PREFIX

AXES = tuple(_DIMENSIONS)


@dataclass
class Publication:
    """What one repository will hold."""

    repo_id: str
    private: bool = True
    # config name -> the condition file it is built from
    configs: Dict[str, Path] = field(default_factory=dict)
    default_config: str = ""
    n_users: int = 0
    description: str = ""


def config_name(condition: Dict[str, Any], base: Optional[Dict[str, Any]]) -> str:
    """A config's name: the axes on which it differs from the baseline.

    Falls back to the history mode, both for the baseline itself and for an arm
    that declares no baseline -- `history_ablation` only sweeps, so nothing in
    it is the centre that the others are read against.
    """
    if base is not None:
        differing = [a for a in AXES if condition.get(a) != base.get(a)]
        if differing:
            return "__".join(f"{_SLUG_PREFIX[a]}-{condition[a]}" for a in differing)
    # A baseline that carries an intervention setting is named by it: the
    # profile control must not share a name with a plain `hist-full`.
    if condition.get("counterfactual", "none") != "none":
        return f"cf-{condition['counterfactual']}"
    return f"hist-{condition['history']}"


def plan_publication(
    dataset_dir: str | Path,
    repo_id: str,
    baseline: Optional[Dict[str, Any]] = None,
    private: bool = True,
    description: str = "",
) -> Publication:
    """Which condition files go up, and under what config names."""
    root = Path(dataset_dir)
    manifest = json.loads(
        (root / "dataset_manifest.json").read_text(encoding="utf-8"))
    plan = Publication(repo_id=repo_id, private=private,
                       n_users=int(manifest.get("n_users", 0)),
                       description=description)
    main_file = manifest.get("main_file")
    for entry in manifest["conditions"]:
        if not entry.get("valid") or not entry.get("file"):
            continue
        name = config_name(entry["condition"], baseline)
        if name in plan.configs:
            raise ValueError(
                f"{repo_id}: two conditions would both be called {name!r}; "
                "the naming rule does not separate them"
            )
        plan.configs[name] = root / entry["file"]
        if entry["file"] == main_file:
            plan.default_config = name
    if not plan.default_config:
        # An arm that declares no baseline still has an obvious thing to hand
        # someone who loads it unqualified. Alphabetical order would give them
        # `hist-contradictory`, which is a control, not a starting point.
        plan.default_config = ("hist-full" if "hist-full" in plan.configs
                               else sorted(plan.configs)[0])
    return plan


def readme_for(plan: Publication) -> str:
    """The dataset card, whose YAML is what makes the configs loadable."""
    lines = ["---", "configs:"]
    for name in sorted(plan.configs):
        lines.append(f"- config_name: {name}")
        if name == plan.default_config:
            lines.append("  default: true")
        lines.extend(["  data_files:", "  - split: test",
                      f"    path: {name}/test-*.parquet"])
    lines += ["license: cc-by-nc-4.0", "language:", "- en", "---", ""]
    lines += [f"# {plan.repo_id.split('/')[-1]}", ""]
    if plan.description:
        lines += [plan.description, ""]
    lines += [
        f"{plan.n_users} participants. One record is one decision point: the",
        "conversation up to step *t-1*, the market snapshot at *t*, and the",
        "instruction to rank all ten candidates. The step's own advisory panel is",
        "never in the prompt.",
        "",
        "Fields are those of `TheFinAI/conv-finre`: `id`, `user_id`, `step`,",
        "`date`, `messages`, `labels`, `meta`, `prompt`. `labels` and `meta` carry",
        "additional keys here; nothing has been removed.",
        "",
        "```python",
        "from datasets import load_dataset",
        "",
        f'ds = load_dataset("{plan.repo_id}", "{plan.default_config}")["test"]',
        "```",
        "",
        "## Configs", "",
        "| Config | Records |", "|---|---|",
    ]
    for name in sorted(plan.configs):
        n = sum(1 for line in plan.configs[name].open(encoding="utf-8")
                if line.strip())
        default = " (default)" if name == plan.default_config else ""
        lines.append(f"| `{name}`{default} | {n} |")
    lines.append("")
    lines += [
        "Participants appear under pseudonyms. Every record was checked against",
        "the name map before upload; a real name anywhere in it refuses the",
        "publication.", "",
    ]
    return "\n".join(lines)


def check_conversations(
    paths: Sequence[str | Path], names: Sequence[str]
) -> List[str]:
    """Reasons not to publish these files. Empty means they may go.

    Every line of every file is read. These are transcripts of conversations
    with real people, and a name that slipped through the substitution would be
    published verbatim and cached by anyone who downloaded it.
    """
    import re

    from ..common.pseudonyms import contains_any_name

    problems: List[str] = []
    if not names:
        problems.append(
            "the pseudonym map was not found, so the records cannot be checked "
            "for real names; publishing unchecked is not allowed")
        return problems

    # One pass per line rather than one per name: forty-two participants over
    # a hundred thousand records of transcript is otherwise hours of scanning,
    # and a check nobody is willing to wait for is a check nobody runs. The
    # alternation finds that something matched; contains_any_name then says who.
    parts = sorted({p for full in names
                    for p in re.split(r"\s+", str(full)) if len(p) > 1})
    if not parts:
        problems.append("the pseudonym map holds no usable names to check for")
        return problems
    any_name = re.compile(r"\b(" + "|".join(map(re.escape, parts)) + r")\b")

    for path in paths:
        with Path(path).open(encoding="utf-8") as handle:
            for number, line in enumerate(handle, 1):
                if not any_name.search(line):
                    continue
                found = contains_any_name(line, names)
                if found is not None:
                    problems.append(
                        f"{Path(path).name}:{number} names a real participant "
                        f"({found!r})")
                    break
    return problems


def to_parquet(jsonl: str | Path, out_path: str | Path) -> int:
    """One condition file as parquet, in the layout the Hub reads."""
    from datasets import load_dataset

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = load_dataset("json", data_files=str(jsonl), split="train")
    data.to_parquet(str(out))
    return len(data)


def publish(
    plan: Publication,
    workdir: str | Path,
    token: Optional[str] = None,
    dry_run: bool = False,
    pseudonym_map: str = "data/questionnaires/pseudonym_map.json",
) -> Dict[str, Any]:
    """Check, convert, and push one repository. Nothing leaves unchecked."""
    from ..common.pseudonyms import read_map_names

    names = read_map_names(pseudonym_map)
    problems = check_conversations(list(plan.configs.values()), names)
    if problems:
        raise RuntimeError("refusing to publish " + plan.repo_id + ":\n  "
                           + "\n  ".join(problems))

    staging = Path(workdir) / plan.repo_id.split("/")[-1]
    staging.mkdir(parents=True, exist_ok=True)
    rows = {}
    for name, source in sorted(plan.configs.items()):
        rows[name] = to_parquet(
            source, staging / name / "test-00000-of-00001.parquet")
    (staging / "README.md").write_text(readme_for(plan), encoding="utf-8")

    report = {"repo_id": plan.repo_id, "private": plan.private,
              "configs": rows, "staging": str(staging),
              "checked_against": len(names)}
    if dry_run:
        report["url"] = f"(dry run) https://huggingface.co/datasets/{plan.repo_id}"
        return report

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id=plan.repo_id, repo_type="dataset",
                    private=plan.private, exist_ok=True)
    api.upload_folder(folder_path=str(staging), repo_id=plan.repo_id,
                      repo_type="dataset",
                      commit_message="Conv-FinRe+ evaluation sets")
    report["url"] = f"https://huggingface.co/datasets/{plan.repo_id}"
    return report
