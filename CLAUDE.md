# CLAUDE.md

Project conventions for AI assistants working in this repo.

## Deployment

The deploy entry `src/tensorlake_docai/workflow.py` is **not** shipped via
PyPI. Always direct users to clone, not `pip install git+...`:

```bash
git clone https://github.com/tensorlakeai/document-ai
cd document-ai
pip install -e .
tl deploy src/tensorlake_docai/workflow.py
```

The entry file must live at the package root (`src/tensorlake_docai/`)
so that every `@function()`/`@application()` source file resolves to a
path under the same directory tree. Sub-packages (`pipeline/`, `ocr/`,
`vlm/`, …) are fine — the SDK's check is recursive (`import_file_path.
startswith(code_dir_path)`). It only rejects functions defined *outside*
that root, so don't move `workflow.py` into a sibling `deploy/` folder.

## Contributions

- Small, focused PRs. One change per PR.
- Big refactors or new model integrations: open an issue first.

## Lint checks

After editing any Python file under `src/`, `tests/`, or `examples/`, run
both formatters before reporting the task complete:

```bash
black src/ tests/ examples/
ruff check src/ tests/ examples/
```

Fix any `ruff` errors before handing back. Don't silence rules with
`# noqa` unless the violation is intentional and worth a brief comment.

## Dev commands

```bash
pytest tests/ -q
black src/ tests/ examples/
ruff check src/ tests/ examples/
```
