# Mix Copilot

Mix Copilot is a desktop application with a Python API backend. This repository currently provides the application shells and development foundation. Audio processing, DSP, rule-engine behavior, and LLM integration are not implemented. Product and subsystem documents in `docs/` are Draft.

## Repository layout

- `apps/backend/` — FastAPI service and API tests.
- `apps/desktop/` — Tauri 2 shell with React and TypeScript.
- `packages/dsp/` — the importable `dsp` package with WAV loading, NumPy-backed audio sample and spectrum type aliases, and DSP enums.
- Other `packages/` directories — reserved package boundaries for AI, core, rules, schemas, and shared code.
- `docs/` — product and architecture specifications.
- `.ai/` — repository guidance for coding agents.

## Prerequisites

- Python 3.13
- [uv](https://docs.astral.sh/uv/)
- Node.js 20 or newer with npm (CI uses Node.js 22)
- Rust stable and the platform prerequisites required by [Tauri](https://tauri.app/start/prerequisites/)
- Docker and the Docker Compose plugin, only for the containerized backend

## Run the backend locally

```sh
uv sync --all-groups
uv run uvicorn mix_copilot_backend.main:app --reload --app-dir apps/backend/src
```

The root endpoint at `http://127.0.0.1:8000/` returns:

```json
{"name":"Mix Copilot","version":"0.1.0"}
```

## Run the desktop locally

From the desktop directory:

```sh
cd apps/desktop
npm install
npm run tauri dev
```

## Run the backend with Docker

From the repository root:

```sh
docker compose up --build
```

The API is exposed on port `8000`.

## Development checks

```sh
uv run ruff check .
uv run ruff format --check .
uv run mypy -p mix_copilot_backend -p dsp
uv run pytest
uv run pre-commit run --all-files
```

For frontend type-checking and production bundling, run `npm install` and `npm run build` in `apps/desktop`.

## Contributing and project status

See [CONTRIBUTING.md](CONTRIBUTING.md) for contribution guidance, [ROADMAP.md](ROADMAP.md) for planned stages, and [BACKLOG.md](BACKLOG.md) for candidate work. Read [.ai/AGENTS.md](.ai/AGENTS.md) before making repository changes. Specifications marked Draft are not implemented contracts.
