# Autonomous Development Workflow

This document defines the required lifecycle for repository tasks. Follow it in order, keep the user informed about material blockers, and never claim an operation or check succeeded when it did not.

## 1. Read the task and inspect the repository

1. Read the full user request and applicable instructions in `.ai/AGENTS.md`, this file, and the relevant project documents.
2. From the repository root, inspect `git status --short --branch`, local and remote branches, and the latest commit.
3. Preserve unrelated work. If the worktree contains changes that are not part of the task, do not overwrite or include them.
4. Identify the task's required branch name, scope, acceptance criteria, and checks.

## 2. Update `main` and create a feature branch

When the worktree is clean and the repository has a usable `main` branch:

```sh
git fetch origin
git switch main
git pull --ff-only origin main
git switch -c feat/<task-id>-<short-name>
```

Use the branch name requested by the user when one is provided. Do not merge the feature branch.

If `main` does not exist locally, the remote cannot be reached, or authentication prevents fetching, state the specific limitation and do not claim that `main` was updated. Continue from the latest known local base only when the user's task authorizes the work and doing so is safe; include the base limitation in the final report. Never create or reset `main` merely to make the workflow appear successful.

## 3. Synchronize dependencies

Use uv as the Python package manager. Before implementation, run:

```sh
uv sync --all-groups
```

This installs the project and all declared development groups. Do not install project dependencies ad hoc with pip. If uv or the required Python version is unavailable, report the blocker and avoid claiming dependency synchronization succeeded.

## 4. Implement the task

1. Read existing code, tests, configuration, and specifications relevant to the acceptance criteria.
2. Make the smallest complete change within the requested scope. Do not add unrelated behavior or dependencies.
3. Add or update tests for changed behavior and keep documentation consistent with what is implemented.
4. Keep changes in the requested feature branch. Do not modify unrelated user changes.

## 5. Run checks and fix failures

Run the full backend quality gate:

```sh
make check
```

`make check` runs Ruff lint and formatting verification, strict mypy, and pytest with coverage. If working on the desktop, also run `npm install` and `npm run build` in `apps/desktop`. Run any task-specific checks as well.

Fix failures caused by the change and rerun the affected check. Before finishing, rerun the complete applicable check set. A task is not verified or complete while a required check is failing or has not run. If an environment restriction prevents a check, clearly report the task as blocked or unverified, name the check and cause, and do not describe it as passing.

## 6. Review and commit

Before committing:

```sh
git diff --check
git status --short
git diff --stat
```

Review the full diff, remove accidental artifacts, and ensure only task files are included. Commit the requested work with a concise imperative subject. Record the full commit hash and confirm the worktree is clean. Do not merge.

## 7. Push and create a Pull Request

When the task asks for a Pull Request, or the user otherwise requests publication:

```sh
git push -u origin <feature-branch>
gh pr create --base main --head <feature-branch> --fill
```

Use the repository PR template and summarize scope and checks. Confirm the resulting PR URL from the command output before reporting it. Do not merge the PR.

If DNS, network access, credentials, GitHub CLI availability, or repository permissions prevent push or PR creation, say exactly which action failed and why. Do not claim that a remote branch or PR exists, and do not retry by exposing or requesting secrets in chat.

## 8. Final report

Use `.ai/TASK_REPORT_TEMPLATE.md` for every task report. State the branch, changed files, actual check results, commit hash, and any remote or environment limitation. If checks did not pass or could not run, mark the work unverified or blocked rather than complete.
