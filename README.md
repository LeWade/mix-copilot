# Mix Copilot

Mix Copilot is a desktop application with a Python API backend and an initial DSP library. The DSP package includes WAV loading, NumPy FFT and spectrum analysis, amplitude and BS.1770 loudness and true-peak measurements, and Butterworth filters. Loudness Range and multichannel processing remain unimplemented. Product and subsystem documents in `docs/` are Draft.

## Repository layout

- `apps/backend/` — FastAPI service and API tests.
- `apps/desktop/` — Tauri 2 shell with React and TypeScript.
- `packages/dsp/` — the importable `dsp` package with WAV loading, typed audio/spectrum structures, FFT/IFFT, spectrum and loudness analysis, and Butterworth filters.
- Other `packages/` directories — reserved package boundaries for AI, core, rules, schemas, and shared code.
- `docs/` — product and architecture specifications.
- `.ai/` — repository guidance for coding agents.

DSP implementation and module relationships are described in [DSP_ARCHITECTURE.md](DSP_ARCHITECTURE.md). Completed DSP tasks and proposed next work are listed in [DSP_ROADMAP.md](DSP_ROADMAP.md).

## DSP capabilities

- Load supported WAV PCM and floating-point files as float32 samples with source metadata.
- Compute one-sided mono/stereo real FFTs and inverse transforms with Hann, Hamming, Blackman, or rectangular windows.
- Analyze frequency bins, magnitude, and phase using the shared FFT engine.
- Analyze offline or streaming float32/float64 mono/stereo spectra with configurable FFT windows, overlap, dB conversion, phase, peak bins, and exponential averaging.
- Measure sample peak, provisional true peak, RMS, and linear crest factor.
- Measure BS.1770 oversampled true peak with 4x or 8x polyphase FIR interpolation for mono/stereo float32 or float64 audio, offline or across streaming blocks.
- Normalize offline signals and streaming blocks toward an integrated-LUFS target with gain bounds and a true-peak ceiling, optionally using the limiter.
- Oversample and decimate mono/stereo float32/float64 audio at 1x, 2x, 4x, or 8x with polyphase FIR filters and latency reporting.
- Compose the existing EQ, compressor, limiter, loudness normalizer, gain, and analysis stages in an offline or streaming master-bus pipeline.
- Validate end-to-end master processing across noise, sweeps, impulses, silence, high-crest and gain-extreme signals, dtypes, channel layouts, and streaming boundaries.

## Benchmarks

Run the standalone deterministic DSP benchmark matrix and export Markdown, CSV, and JSON reports:

```sh
uv run python -m benchmarks
```

See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for matrix details and interpretation.
- Measure integrated, short-term, and momentary LUFS for mono/stereo at 44.1, 48, 88.2, and 96 kHz.
- Design and apply Butterworth filters and typed multi-band parametric EQ to mono or stereo, including stateful block-by-block IIR processing.
- Compress mono/stereo audio with configurable peak/RMS detection, knee, linked or dual-mono channels, lookahead, makeup gain, dry/wet mix, and bypass.
- Limit mono/stereo sample peaks with configurable ceiling, threshold, linked or dual-mono operation, lookahead, bypass, and gain-reduction metering.

The legacy aggregate loudness result and limiter do not yet use oversampled true-peak readings. Loudness Range, resampling, and multichannel processing are also unavailable. See [docs/DSP_SPEC.md](docs/DSP_SPEC.md) for implemented contracts and limitations.

## Prerequisites

- Python 3.13 and [uv](https://docs.astral.sh/uv/); install instructions are below.
- Node.js 20 or newer with npm (CI uses Node.js 22)
- Rust stable and the platform prerequisites required by [Tauri](https://tauri.app/start/prerequisites/)
- Docker and the Docker Compose plugin, only for the containerized backend

## Development Environment

Mix Copilot uses Python 3.13 and uv. On macOS, install both with Homebrew. Homebrew's Python 3.13 formula is versioned, so add its `libexec/bin` directory to `PATH` to make `python3` resolve to the Homebrew version.

First ensure Homebrew is available in the shell. On Apple Silicon:

```sh
eval "$(/opt/homebrew/bin/brew shellenv)"
```

On an Intel Mac:

```sh
eval "$(/usr/local/bin/brew shellenv)"
```

Then install the required tools and update the current shell's path:

```sh
brew install python@3.13
brew install uv
export PATH="$(brew --prefix python@3.13)/libexec/bin:$(brew --prefix)/bin:$PATH"
```

To make the Homebrew path setup persist across terminal sessions, add the matching `brew shellenv` command above to `~/.zprofile`. Confirm the selected tools:

```sh
which python3
python3 --version
which uv
uv --version
```

The Python version should be 3.13 or newer. The repository's `.python-version` also tells uv to use Python 3.13 for the project environment.

## Первоначальная настройка

Run the following commands from the repository root after installing Homebrew, Python, and uv:

```sh
brew install python@3.13
brew install uv
uv sync --all-groups
source .venv/bin/activate
pre-commit install
make check
```

If Python 3.13 and uv are already installed, the `brew install` commands can be skipped. `uv sync --all-groups` installs the project and all development dependencies from `pyproject.toml`; no manual pip installation is needed. The virtual environment activation makes the `pre-commit` command available in the current shell.

## Local development

From the repository root, install all project and development dependencies and run the complete backend check suite:

```sh
uv sync --all-groups
make check
```

The Makefile also provides `make install`, `make lint`, `make typecheck`, `make test`, and `make format`. `make check` runs `ruff check .`, `mypy .`, and `pytest`. `make format` applies Ruff formatting and safe lint fixes.

## Development Workflow

For the required task lifecycle—including updating `main`, creating a feature branch, syncing dependencies, running checks, committing, pushing, and opening a Pull Request—see [.ai/DEVELOPMENT_WORKFLOW.md](.ai/DEVELOPMENT_WORKFLOW.md). Use [.ai/TASK_REPORT_TEMPLATE.md](.ai/TASK_REPORT_TEMPLATE.md) for final task reports.

## Run the backend locally

```sh
uv sync --all-groups
uv run uvicorn mix_copilot_backend.main:app --reload --app-dir apps/backend/src
```

The root endpoint at `http://127.0.0.1:8000/` returns:

```json
{"name":"Mix Copilot","version":"0.1.0"}
```

## Run the desktop locally

From the desktop directory:

```sh
cd apps/desktop
npm install
npm run tauri dev
```

## Run the backend with Docker

From the repository root:

```sh
docker compose up --build
```

The API is exposed on port `8000`.

For frontend type-checking and production bundling, run `npm install` and `npm run build` in `apps/desktop`. To run Git hooks manually, use `uv run pre-commit run --all-files`.

## Contributing and project status

See [CONTRIBUTING.md](CONTRIBUTING.md) for contribution guidance, [ROADMAP.md](ROADMAP.md) for planned stages, and [BACKLOG.md](BACKLOG.md) for candidate work. Read [.ai/AGENTS.md](.ai/AGENTS.md) before making repository changes. Specifications marked Draft are not implemented contracts.
