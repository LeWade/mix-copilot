"""FastAPI application entry point."""

from typing import TypedDict

from fastapi import FastAPI


class HealthResponse(TypedDict):
    """Public application identity returned by the root endpoint."""

    name: str
    version: str


app = FastAPI(title="Mix Copilot", version="0.1.0")


@app.get("/", response_model=None)
def read_root() -> HealthResponse:
    """Return the application name and version."""
    return {"name": "Mix Copilot", "version": "0.1.0"}
