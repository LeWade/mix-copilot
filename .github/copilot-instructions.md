# GitHub Copilot and Codex Instructions

Use `.ai/AGENTS.md` and `.ai/DEVELOPMENT_WORKFLOW.md` as primary repository guidance. Use `.ai/TASK_REPORT_TEMPLATE.md` for the final report, and consult the other `.ai/` documents plus the relevant specification before proposing or editing code.

- Implement only behavior required by the active task; Draft documents describe planned work, not existing contracts.
- This repository currently contains application shells and a health endpoint. Do not add business logic, DSP, rule evaluation, or LLM calls without a task that specifies them.
- Keep backend Python 3.13+ code typed, Ruff-clean, and compatible with strict mypy. Do not use `Any`.
- Keep the desktop on Tauri 2, React, and strict TypeScript. Avoid `any` and unnecessary Tauri permissions.
- Avoid TODOs, placeholders, unrelated refactors, and unjustified dependencies.
- Keep documentation, manifests, and CI commands consistent. Run the relevant checks in `README.md` and report unavailable tools accurately.
- Preserve existing user changes and never merge unless the user explicitly requests it.
- Before a task, update `main`, create a feature branch, and synchronize dependencies with `uv sync --all-groups`; follow the failure handling in `.ai/DEVELOPMENT_WORKFLOW.md` if remote access is unavailable.
- Run Ruff, mypy, and pytest through `make check`, fix failures, and report checks that could not run. Do not claim a blocked check passed.
- If a requested push or Pull Request is blocked by environment limits, report the specific action and cause without claiming remote success.
