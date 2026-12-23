# Claude Code Instructions

Follow the repository guidance in `.ai/AGENTS.md`, `.ai/DEVELOPMENT_WORKFLOW.md`, `.ai/TASK_REPORT_TEMPLATE.md`, `.ai/PROJECT.md`, `.ai/STACK.md`, `.ai/CODING_RULES.md`, `.ai/WORKFLOW.md`, and `.ai/ENGINEERING_PRINCIPLES.md` before working. Read the active task and relevant `docs/` specifications. A Draft specification is not authorization to implement behavior.

Keep changes within the task scope. Do not invent business logic, DSP, rule-engine behavior, or LLM integration. Preserve strict typing, avoid Python `Any` and TypeScript `any`, and do not leave TODOs or placeholder implementations. Do not add dependencies without need.

Follow `.ai/DEVELOPMENT_WORKFLOW.md` for main synchronization, feature branches, dependency setup, checks, commits, push, Pull Requests, and reporting. Run `uv sync --all-groups` and `make check`; fix failures and report any unavailable checks honestly. Never merge unless explicitly asked. Keep commits focused and do not include unrelated changes.
