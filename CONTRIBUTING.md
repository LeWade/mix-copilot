# Contributing

## Setup

Install Python 3.13, uv, Node.js 20 or newer with npm, and the Rust toolchain and platform prerequisites required by Tauri. Then run `uv sync --all-groups` and `npm install` in `apps/desktop`.

## Before submitting changes

Run the Ruff lint and format checks, mypy, and pytest commands listed in the README. Keep changes focused, use explicit types, and avoid introducing audio analysis or processing behavior until its specification is ready.
