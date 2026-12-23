# Mix Copilot

Mix Copilot is a desktop application with a Python API backend. The initial project foundation contains no audio processing or DSP implementation.

## Requirements

- Python 3.13
- [uv](https://docs.astral.sh/uv/)
- Node.js 20 or newer with npm
- Rust stable and the platform prerequisites required by [Tauri](https://tauri.app/start/prerequisites/)

## Run locally

```sh
uv sync --all-groups
uv run uvicorn mix_copilot_backend.main:app --reload --app-dir apps/backend/src
```

In a second terminal:

```sh
cd apps/desktop
npm install
npm run tauri dev
```

The API health endpoint is available at `http://127.0.0.1:8000/`.

## Development checks

```sh
uv run ruff check .
uv run ruff format --check .
uv run mypy apps/backend/src
uv run pytest
uv run pre-commit run --all-files
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for contribution guidance.
