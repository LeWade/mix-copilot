# Agent Instructions

## Project context

Mix Copilot is a desktop application with a Python API backend. Read `README.md`, `docs/ARCHITECTURE.md`, and the relevant specifications before changing code. The repository is a foundation; product behavior, DSP, rule evaluation, and LLM integration are not implemented.

## Scope and decisions

- Follow the active task and its acceptance criteria. Do not invent product behavior or add business logic outside the requested scope.
- Preserve the separation between `apps/backend`, `apps/desktop`, and the future packages under `packages/`.
- Treat specifications marked Draft as proposals, not implemented behavior.
- Do not add a dependency unless the task needs it; keep Python and TypeScript strict and avoid Python `Any`.
- Do not add TODO markers, placeholder implementations, generated artifacts, or unrelated refactors.

## Repository workflow

- Work on the branch requested for the task; never merge unless explicitly instructed.
- Inspect `git status` before editing and before committing. Keep unrelated user changes intact.
- Update documentation when changing an established interface, tool, or workflow.
- Run the relevant checks from `README.md` when tools are available. Report unavailable checks and their cause clearly.
- Keep commits focused and use an imperative summary.

## Backend conventions

- Target Python 3.13 and manage dependencies with uv through `pyproject.toml`.
- Keep API handlers typed and response shapes explicit.
- Keep code formatted and lint-clean with Ruff; maintain strict mypy and pytest compatibility.

## Desktop conventions

- Use Tauri 2, React, and TypeScript with strict compiler options.
- Keep the UI minimal until product requirements define workflows.
- Do not add native commands, permissions, or capabilities without a concrete requirement.
