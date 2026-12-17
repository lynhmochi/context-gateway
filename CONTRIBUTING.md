# Contributing

## Setup (Windows PowerShell shown; the same commands work elsewhere with the venv's `bin/` path)

```powershell
python -m venv .venv                       # Python 3.12+
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
# optional real embeddings: -e ".[dev,embeddings-local]"
# native parser and vector integration tests: -e ".[dev,tree-sitter,sqlite-vec]"
```

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests -p no:cacheprovider                 # everything
.\.venv\Scripts\python.exe -m pytest tests\test_assembly.py -p no:cacheprovider  # one file
.\.venv\Scripts\python.exe -m pytest tests -m "not slow" -p no:cacheprovider     # skip subprocess/watcher/stdio tests
```

`pyproject.toml` already sets `-q`; do not add a second `-q` (it hides the summary line).

* The 18 required acceptance scenarios (SPEC §9) each have a test; `tests/test_hardening.py::test_all_eighteen_required_scenarios_have_tests`
  fails if one disappears. Name new scenario tests so they stay discoverable.
* `tests/test_server.py::SPEC_TOOLS` is the authoritative list of tools; adding or removing a tool means changing it
  (and SPEC/docs).
* `tests/test_stdio_integration.py` starts the real server as a subprocess and talks to it with the `mcp` client.
* Tests must be offline and deterministic. Use `tests/conftest.py` fixtures (`make_repo`, `svc`) rather than touching
  the real workspace; use a fake embedder when a test needs synonym behaviour (the default hashing embedder has none).
  To exercise the real local encoder, install `embeddings-local` and point `CG_TEST_SENTENCE_MODEL` to an existing
  pretrained sentence-transformers model directory; the integration test does not download weights.

## Benchmarks

```powershell
$env:TIKTOKEN_CACHE_DIR = "$PWD\logs\tiktoken-cache"     # lets the independent tiktoken check run (downloads once)
.\.venv\Scripts\python.exe benchmarks\run_benchmarks.py                      # all sections, ~4-6 min
.\.venv\Scripts\python.exe benchmarks\run_benchmarks.py --only packages,wire # a subset; results merge into the JSON
```

Results go to `benchmarks/results/latest.json`; `docs/BENCHMARKS.md` describes the method and records one real run.
Never edit numbers by hand: rerun and copy. Benchmarks use the repository itself and the Python standard library as
corpora; hand-labelled tasks live in the script, memory QA pairs in `benchmarks/memory_qa.json`.

## Conventions

* Python 3.12, type hints everywhere, Pydantic v2 for tool inputs/outputs and config. Keep modules small and
  dependency-injected through `services.py`; do not import concrete engines from each other.
* **All project-scoped SQL goes through `ProjectScope`** (`storage/scope.py`). Never concatenate `project_id` into SQL
  and never open a second connection that bypasses it.
* Schema changes are new numbered migrations in `storage/migrations.py`; never edit an applied migration.
* Tool functions are synchronous and registered through `gateway_tool` (error mapping, thread offload, analytics).
  Raise `GatewayError` subclasses (`errors.py`) with a `hint`; never leak a traceback to the model.
* Everything returned from the index or memory is untrusted data: wrap it (`security/untrusted.py`), never act on it.
* stdout belongs to the MCP protocol. Log to stderr only; never `print()` in server code paths.
* Token numbers are estimates unless tiktoken is in use; label them (`is_estimate`, `token_method`). Do not add
  billing or prompt-caching claims; savings are *estimated*.
* Comments only where the code is not self-explanatory. Do not claim a feature in docs unless a test or a measured
  run backs it;   list gaps under "Not implemented" in `ARCHITECTURE.md` and "Known limits" in `PROJECT_STATE.md`.
  * Keep `PROJECT_STATE.md` current (status, decisions, known limits) in the same change as the code. It describes the
    current state only; history lives in git.

## Commit style

`feat(scope): summary`, `fix(scope): ...`, `docs: ...`, `test: ...`. One logical change per commit.
