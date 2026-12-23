# GitHub Copilot and Codex Instructions

Use `.ai/AGENTS.md` as the primary repository guidance and consult the other `.ai/` documents plus the relevant specification before proposing or editing code.

- Implement only behavior required by the active task; Draft documents describe planned work, not existing contracts.
- This repository currently contains application shells and a health endpoint. Do not add business logic, DSP, rule evaluation, or LLM calls without a task that specifies them.
- Keep backend Python 3.13+ code typed, Ruff-clean, and compatible with strict mypy. Do not use `Any`.
- Keep the desktop on Tauri 2, React, and strict TypeScript. Avoid `any` and unnecessary Tauri permissions.
- Avoid TODOs, placeholders, unrelated refactors, and unjustified dependencies.
- Keep documentation, manifests, and CI commands consistent. Run the relevant checks in `README.md` and report unavailable tools accurately.
- Preserve existing user changes and never merge unless the user explicitly requests it.
