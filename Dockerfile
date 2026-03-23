FROM python:3.12-slim

# Install uv for fast dependency resolution
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv

# Set working directory
WORKDIR /app

# Copy dependency files
COPY pyproject.toml uv.lock ./

# Install dependencies into the system environment
RUN uv pip install --system -r pyproject.toml

# Copy the rest of the application
COPY . .

# Start the bot
CMD ["python", "main.py"]
