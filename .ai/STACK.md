# Technology Stack

## Backend

- Python 3.13 or newer, declared in `pyproject.toml`.
- uv for dependency resolution, environments, and command execution.
- FastAPI for the HTTP API and Uvicorn for local serving.
- Ruff for linting and formatting, mypy in strict mode for static typing, pytest with pytest-cov for tests and coverage, and pre-commit for local hooks.
- Setuptools is the PEP 517 build backend for the installable backend package.
- The root Makefile provides repeatable install, lint, typecheck, test, check, and format commands.

## Desktop

- Tauri 2 and Rust stable provide the native application shell.
- React 19 and TypeScript provide the frontend.
- Vite is the frontend development server and production bundler.
- npm manages frontend dependencies.

## Infrastructure and repository

- Docker and Docker Compose provide a containerized backend entry point.
- GitHub Actions runs backend checks and the frontend production build.
- `.editorconfig` defines baseline text formatting.

## Dependency policy

Keep dependencies explicit and scoped to the owning application. Update manifests and documentation together when changing the stack. Do not add audio, DSP, or AI libraries until a defined task requires them.
