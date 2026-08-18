# Agentic harness availability

Probed with `AgenticCLIProvider.available` on the Grace/McCleary login node.

| harness | available | version | reason if unavailable |
|---|---|---|---|
| `claude_code` | yes | `2.1.235 (Claude Code)` | — |
| `codex` | **no** | — | binary is on PATH at `~/.npm-global/bin/codex`, but its shebang needs `node`, which is not installed: `probe exited 127: /usr/bin/env: 'node': No such file or directory` |
| `openclaw` | **no** | — | `binary 'openclaw' not found` |
| `deepseek_harness` | **no** | — | not installed yet; the preset command line is a **placeholder** and must be confirmed against the real tool |

## What this means for RQ2

Only `claude_code` can run here today. To enable the others:

- **codex** — install Node.js (e.g. `module load` a Node module, or a conda
  `nodejs` package), then re-probe. The npm shim itself is already present.
- **openclaw** — not installed at all; needs installing before it can be used.
- **deepseek_harness** — not installed. Its preset command line
  (`deepseek-harness run {prompt}`) is a guess, so confirm the real invocation
  after installing.

## Wiring a harness up without touching code

`load_harness_specs()` merges YAML-declared definitions over the built-in
presets, so a newly installed harness only needs a config entry:

```yaml
harnesses:
  deepseek_harness:
    command: ["deepseek", "chat", "--prompt", "{prompt}"]
    version_command: ["deepseek", "--version"]
    timeout_seconds: 600
```

The `{prompt}` placeholder is required; `load_harness_specs` rejects a command
without it.

Until then, `GenerationRunner` skips unavailable harnesses and records the
reason in the run manifest, so a partial run is explicit rather than silent.

Re-probe at any time with:

```bash
export PYTHONPATH=./src
python -c "
from conv_finre_plus.generation.providers.agentic_cli import HARNESS_SPECS, AgenticCLIProvider
for name, spec in HARNESS_SPECS.items():
    p = AgenticCLIProvider(spec)
    print(f'{name:<12} available={p.available} version={p.version!r} reason={p.unavailable_reason!r}')
"
```
