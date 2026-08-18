# Agentic harness availability

Probed with `AgenticCLIProvider.available` on the Grace/McCleary login node.

| harness | available | version | reason if unavailable |
|---|---|---|---|
| `claude_code` | yes | `2.1.235 (Claude Code)` | — |
| `codex` | **no** | — | binary is on PATH at `~/.npm-global/bin/codex`, but its shebang needs `node`, which is not installed: `probe exited 127: /usr/bin/env: 'node': No such file or directory` |
| `openclaw` | **no** | — | `binary 'openclaw' not found` |

## What this means for RQ2

proposal §4.3 compares three system-level harnesses. Only `claude_code` can run
here today. To enable the other two:

- **codex** — install Node.js (e.g. `module load` a Node module, or a conda
  `nodejs` package), then re-probe. The npm shim itself is already present.
- **openclaw** — not installed at all; needs installing before it can be used.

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
