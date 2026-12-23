UV ?= uv

.PHONY: install lint typecheck test check format

install:
	$(UV) sync --all-groups

lint:
	$(UV) run ruff check .
	$(UV) run ruff format --check .

typecheck:
	$(UV) run mypy -p mix_copilot_backend -p dsp

test:
	$(UV) run pytest --cov --cov-report=term-missing

check: lint typecheck test

format:
	$(UV) run ruff format .
