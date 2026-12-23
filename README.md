# Mix Copilot

Mix Copilot is a desktop application with a Python API backend. This repository currently provides the application shells and development foundation. Audio analysis and processing, rule-engine behavior, and LLM integration are not implemented. Product and subsystem documents in `docs/` are Draft.

## Repository layout

- `apps/backend/` — FastAPI service and API tests.
- `apps/desktop/` — Tauri 2 shell with React and TypeScript.
- `packages/dsp/` — the importable `dsp` package with WAV loading, NumPy-backed audio sample and spectrum type aliases, and DSP enums.
- Other `packages/` directories — reserved package boundaries for AI, core, rules, schemas, and shared code.
- `docs/` — product and architecture specifications.
- `.ai/` — repository guidance for coding agents.

## Prerequisites

- Python 3.13 and [uv](https://docs.astral.sh/uv/); install instructions are below.
- Node.js 20 or newer with npm (CI uses Node.js 22)
- Rust stable and the platform prerequisites required by [Tauri](https://tauri.app/start/prerequisites/)
- Docker and the Docker Compose plugin, only for the containerized backend

## Development Environment

Mix Copilot uses Python 3.13 and uv. On macOS, install both with Homebrew. Homebrew's Python 3.13 formula is versioned, so add its `libexec/bin` directory to `PATH` to make `python3` resolve to the Homebrew version.

First ensure Homebrew is available in the shell. On Apple Silicon:

```sh
eval "$(/opt/homebrew/bin/brew shellenv)"
```

On an Intel Mac:

```sh
eval "$(/usr/local/bin/brew shellenv)"
```

Then install the required tools and update the current shell's path:

```sh
brew install python@3.13
brew install uv
export PATH="$(brew --prefix python@3.13)/libexec/bin:$(brew --prefix)/bin:$PATH"
```

To make the Homebrew path setup persist across terminal sessions, add the matching `brew shellenv` command above to `~/.zprofile`. Confirm the selected tools:

```sh
which python3
python3 --version
which uv
uv --version
```

The Python version should be 3.13 or newer. The repository's `.python-version` also tells uv to use Python 3.13 for the project environment.

## Первоначальная настройка

Run the following commands from the repository root after installing Homebrew, Python, and uv:

```sh
brew install python@3.13
brew install uv
uv sync --all-groups
source .venv/bin/activate
pre-commit install
make check
```

If Python 3.13 and uv are already installed, the `brew install` commands can be skipped. `uv sync --all-groups` installs the project and all development dependencies from `pyproject.toml`; no manual pip installation is needed. The virtual environment activation makes the `pre-commit` command available in the current shell.

## Local development

From the repository root, install all project and development dependencies and run the complete backend check suite:

```sh
uv sync --all-groups
make check
```

The Makefile also provides `make install`, `make lint`, `make typecheck`, `make test`, and `make format`. `make check` runs `ruff check .`, `mypy .`, and `pytest`. `make format` applies Ruff formatting and safe lint fixes.

## Development Workflow

For the required task lifecycle—including updating `main`, creating a feature branch, syncing dependencies, running checks, committing, pushing, and opening a Pull Request—see [.ai/DEVELOPMENT_WORKFLOW.md](.ai/DEVELOPMENT_WORKFLOW.md). Use [.ai/TASK_REPORT_TEMPLATE.md](.ai/TASK_REPORT_TEMPLATE.md) for final task reports.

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

For frontend type-checking and production bundling, run `npm install` and `npm run build` in `apps/desktop`. To run Git hooks manually, use `uv run pre-commit run --all-files`.

## Contributing and project status

See [CONTRIBUTING.md](CONTRIBUTING.md) for contribution guidance, [ROADMAP.md](ROADMAP.md) for planned stages, and [BACKLOG.md](BACKLOG.md) for candidate work. Read [.ai/AGENTS.md](.ai/AGENTS.md) before making repository changes. Specifications marked Draft are not implemented contracts.
