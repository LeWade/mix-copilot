# Coding Rules

## General

- Write the smallest change that fully meets the task acceptance criteria.
- Use descriptive names and straightforward control flow; document public interfaces and non-obvious decisions.
- Do not leave TODOs, commented-out code, empty implementations, or unexplained magic values.
- Do not claim a capability in documentation unless the repository implements it.

## Python

- Support Python 3.13 and use four-space indentation.
- Add parameter and return annotations to functions. Keep mypy strict and do not use `Any`.
- Use explicit response types for API boundaries and avoid leaking internal details in responses.
- Format and lint with Ruff; write focused pytest cases for changed behavior.

## TypeScript and Rust

- Preserve strict TypeScript compiler settings; avoid `any` and unsafe casts.
- Use the existing React and Tauri 2 entry points and conventions.
- Keep Rust code safe and minimal. Add Tauri capabilities only to support specified functionality.

## Configuration and docs

- Keep configuration valid, minimal, and consistent with checked-in commands.
- Use Markdown headings and relative links for repository documentation.
- Mark specifications Draft until their requirements have been reviewed and accepted.
