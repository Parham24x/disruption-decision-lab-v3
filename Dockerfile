FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY examples ./examples
COPY data ./data
RUN pip install --no-cache-dir ".[solver,llm]"

ENTRYPOINT ["disruption-lab"]
CMD ["demo", "--message-file", "examples/message_en.txt", "--policy", "examples/policy.json"]
