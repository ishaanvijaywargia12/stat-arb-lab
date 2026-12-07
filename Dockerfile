FROM python:3.11-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir -e ".[dev,fast]"
COPY tests ./tests
COPY scripts ./scripts
# Data is not baked into the image (CC0 but 300 MB); fetch it at run time:
#   docker run --rm -v "$PWD/data:/app/data" -v "$PWD/results:/app/results" stat-arb-lab \
#     sh -c "statarb download && statarb all"
CMD ["pytest", "-q"]
