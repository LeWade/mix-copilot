# Engineering Workflow

Follow `.ai/DEVELOPMENT_WORKFLOW.md` for the required end-to-end lifecycle and `.ai/TASK_REPORT_TEMPLATE.md` for final reports.

## Start

1. Read the task, acceptance criteria, and applicable repository instructions.
2. Inspect the active branch and working tree. Preserve unrelated changes.
3. Review the relevant code, configuration, and specifications before editing.
4. Make a focused change and update documentation when interfaces or commands change.

## Verify

From the repository root, run:

```sh
make check
```

For desktop changes, also run `npm install` and `npm run build` in `apps/desktop`. For container changes, validate with `docker compose config` when Docker is available. If a tool is unavailable, state that instead of implying a check passed.

## Finish

1. Review the complete diff, including whitespace and accidentally generated files.
2. Confirm checks and task acceptance criteria.
3. Commit focused changes on the requested branch when asked.
4. Report the branch, commit, files or areas changed, checks run, and any blocker. Do not merge unless explicitly requested.
