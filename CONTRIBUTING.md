# Contributing

## Setup

Install uv, Node.js 20 or newer with npm, and the Rust toolchain and platform prerequisites required by Tauri. Python 3.13 is selected through `.python-version`. Run `uv sync --all-groups` and `make check` from the repository root, then run `npm install` in `apps/desktop` for frontend work.

## Before submitting changes

Run `make check` for Ruff, mypy, and pytest with coverage. For frontend changes, run `npm run build` in `apps/desktop`. Keep changes focused, use explicit types, and avoid introducing audio analysis or processing behavior until its specification is ready.
