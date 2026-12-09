# Fenrir developer guide

The project keeps its historical `absolver` distribution name and flat Python
imports. The guided harness lives in `harness/`; the legacy pipeline entry points
remain `main.py` and `run.py`. Do not move modules without updating their callers.

## Repository map

| Location | Purpose |
| --- | --- |
| Root Python modules | Shared library and legacy pipeline stages |
| `harness/` | Guided command-line harness |
| `connectors/` | Optional remote execution integrations |
| `models/` | Source-checkout model configurations |
| `tests/` | CPU regression tests and recorded instrument fixtures |
| `campaigns/`, `experiments/`, `benchmarks/` | Research records and standalone scripts |
| `docs/` | Technical notes and instrument contracts |
| `.aiwg/` | Project planning and process artifacts |

Campaign history is evidence, not disposable build output. Keep generated weights,
credentials, private transcripts, and local run artifacts out of Git and packages.

## Setup and checks

From the repository root, with Python 3.11 or later and uv installed:

```sh
uv sync --locked --extra dev
uv run --locked --extra dev pytest tests/ -q
uv run --locked --extra dev ruff check .
uv build --wheel
```

`dev` is an optional dependency set, so plain `uv sync` does not install pytest,
Ruff, or the SQLite backend used by checkpoint regression tests. Runtime
dependencies include large ML libraries. Do not use another
application's Python environment or start a GPU/cloud run just to check packaging.

For a lightweight packaging check without installing the runtime dependencies:

```sh
uv run --no-project --with pytest pytest tests/test_packaging.py -q
uv build --wheel
```

Builds use isolated setuptools tooling. Wheels include the explicit root-module
list plus `harness` and `connectors`, not the research directories or model
configurations. Run commands needing `models/` or campaign records from a source
checkout. Remote integrations may require additional platform-specific packages.

## Cleanup rules

- Preserve public imports, CLI filenames, configuration keys, and recorded results.
- Keep changes small enough to validate; do not bulk-apply unsafe lint fixes.
- Run focused tests first, then the full CPU suite when dependencies are available.
- The symlink-specific test skips only Windows' missing symlink privilege; ordinary
  local-path coverage still runs. Enable that privilege to exercise the symlink case.
- Report failures and skipped checks honestly. A passing packaging check does not
  demonstrate that model execution, cloud integrations, or evaluation gates work.
- `STATUS.md` distinguishes current observations from historical run reports.
