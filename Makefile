UV ?= uv

.PHONY: install lint typecheck test check format

install:
	$(UV) sync --all-groups

lint:
	$(UV) run ruff check .

typecheck:
	$(UV) run mypy .

test:
	$(UV) run pytest

check: lint typecheck test

format:
	$(UV) run ruff format .
	$(UV) run ruff check --fix .
