# Engineering Principles

## Clarity

Prefer explicit interfaces, small modules, predictable errors, and documentation that distinguishes current behavior from future plans.

## Boundaries

Keep the desktop presentation, HTTP API, shared schemas, rule system, AI integrations, and audio processing as separate concerns. Let dependency direction follow documented interfaces rather than incidental implementation details.

## Correctness

Use static types and automated checks to catch mistakes early. Test observable behavior at public boundaries. Avoid weakening checks to silence an unrelated failure.

## Safety and privacy

Treat audio, project files, credentials, and prompts as potentially sensitive. Minimize data movement and permissions. Specify retention, external calls, and user consent before implementing integrations.

## Incremental delivery

Build only what the task specifies. Keep draft specifications reviewable, dependencies justified, and changes reversible. Do not infer production guarantees from a scaffold.
