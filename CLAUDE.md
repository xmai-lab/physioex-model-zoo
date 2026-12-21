# physioex-zoo

Model zoo for physioex: package `physioex_zoo` in `src/`, tests in `tests/`, docs (Sphinx) in `docs/`.

## Rules

- This repository is public: no subject ids, patient data, cluster paths or hostnames in code, docs,
  issues or pull requests. Aggregate numbers only.
- Development uses `uv` with CPU-only torch: `uv sync`, `uv run pytest`, `uv run ruff check .`.
- Docs build strict: `uv run --group docs sphinx-build -W -b html docs docs/_build/html`.

## How work is tracked

- Work is tracked on the XMAI GitHub board with the `xmai-issues` skill and the `xmai` tool: an
  **issue** is an approved plan or a large independent piece of work; a **sub-issue** is one measurable
  deliverable (merged code, finished run with numbers, document).
- Branches are named `<issue>-<slug>`; every commit message contains `refs #N`; pull requests contain
  `Closes #N`. Never push to `main`; the user merges.
- Sub-issues are executable specs. The `xmai-run` skill runs each as its own agent (`xmai run N`), gates it
  with `xmai check N` and has it reviewed by an independent reviewer (`xmai review N`).
- A sub-issue is closed only with a deliverables comment: commit sha, run folder, numbers.
