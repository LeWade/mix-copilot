# Architecture

Status: Draft

## Purpose and scope

Describe the system boundaries and deployment shape. Current repository behavior includes the API identity endpoint, a static desktop shell, and a DSP package for WAV loading, FFT/spectrum analysis, amplitude metrics, and Butterworth filters. See [DSP_ARCHITECTURE.md](../DSP_ARCHITECTURE.md) for DSP module relationships and limitations.

## Context and actors

System context, users, external systems, trust boundaries, and expected data flows.

## Repository and components

The monorepo contains `apps/backend` (FastAPI) and `apps/desktop` (Tauri 2, React, TypeScript). `packages/` reserves locations for AI, core, DSP, rules, schemas, and shared code. `docs/`, `profiles/`, `prompts/`, and `tasks/` hold project material.

## Runtime and deployment views

Process boundaries, local development, packaged desktop operation, and any future service deployment model.

## Interfaces and dependency direction

API contracts, package boundaries, serialization formats, and permitted dependency directions.

## Data and privacy

Data classification, storage, lifecycle, local processing, external data transfer, and consent expectations.

## Security and permissions

Threat assumptions, authentication needs, secrets handling, Tauri capabilities, and least-privilege requirements.

## Reliability and observability

Failure handling, diagnostics, logging, metrics, and recovery requirements.

## Architecture decisions and open questions

Links to decisions, constraints, and questions requiring resolution before implementation.
