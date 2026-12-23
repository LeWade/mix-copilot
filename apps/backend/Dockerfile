FROM python:3.13-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY apps/backend/src ./apps/backend/src
RUN pip install --no-cache-dir .

EXPOSE 8000
CMD ["uvicorn", "mix_copilot_backend.main:app", "--host", "0.0.0.0", "--port", "8000", "--app-dir", "apps/backend/src"]
