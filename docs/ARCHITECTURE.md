# Architecture

The repository is organized as a monorepo. `apps/backend` contains a FastAPI service; `apps/desktop` contains a Tauri 2 shell with a React and TypeScript frontend. `packages` holds future shared Python or frontend packages. Top-level `profiles`, `prompts`, `tasks`, and `docs` hold project data and specifications.

The backend exposes a root identity endpoint. The desktop currently renders a static application title. No DSP or AI execution logic is included.
