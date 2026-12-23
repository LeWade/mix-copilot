# Project Brief

## Identity

- Name: Mix Copilot
- Repository: `LeWade/mix-copilot`
- Current foundation version: `0.1.0`
- Product form: desktop application with a local Python API backend

## Purpose

Create a foundation for a future assistant for audio mixing workflows. The initial repository establishes packaging, application shells, documentation, and development checks. It does not yet define or implement user-facing mixing workflows.

## Current scope

- FastAPI backend with `GET /`, returning the application name and version.
- Tauri 2 desktop shell using React and TypeScript.
- Monorepo locations reserved for AI, core, DSP, rules, schemas, and shared packages.
- Draft product and technical specifications under `docs/`.

## Out of scope

Audio analysis or processing, DSP algorithms, a rule engine, LLM provider calls, project or session management, and production deployment behavior have not been implemented. Add such work only when a task and the relevant specification define it.

## Product constraints

- Preserve a clear boundary between UI, API, shared contracts, and future processing packages.
- Make user-visible behavior explainable and keep audio-specific decisions grounded in future validated requirements.
- Prefer local-first behavior where product and privacy requirements permit; detailed data handling remains to be specified.

## Sources of truth

The active task defines requested work. `docs/` defines product and subsystem requirements as they are approved. `pyproject.toml`, `apps/desktop/package.json`, and CI define executable tooling. This file summarizes context and does not override those sources.
