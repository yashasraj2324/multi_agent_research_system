# Hugging Face Docker Space for the demo API (demo_api.app).
# The Space repo holds only this file and README.md. The code is cloned from
# GitHub at build time, so the Space and the GitHub repo cannot drift apart.
FROM python:3.11-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends git \
 && rm -rf /var/lib/apt/lists/*

# Spaces run as uid 1000.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1
WORKDIR /home/user/app

# Branch, tag or full commit SHA to build. Pin a SHA for a reproducible Space.
# TODO: switch REPO_REF from "dev" to "main" once dev has been merged into main.
ARG REPO_URL=https://github.com/yashasraj2324/multi_agent_research_system.git
ARG REPO_REF=dev
RUN git init -q . \
 && git fetch -q --depth 1 "$REPO_URL" "$REPO_REF" \
 && git checkout -q FETCH_HEAD

# Dependencies come from the repo's lockfile, plus the two demo API packages.
RUN pip install --user uv \
 && uv export --frozen --no-hashes --no-dev --no-emit-project -o /tmp/requirements.txt \
 && pip install --user -r /tmp/requirements.txt -r demo_api/requirements.txt

# Cost dials for the demo. Override in the Space's Variables if needed.
ENV MAX_SUBAGENTS=3 \
    MAX_SEARCH_RESULTS_PER_AGENT=4 \
    SEND_TO_LOGFIRE=false

EXPOSE 7860
# Secrets (AZURE_OPENAI_*, TAVILY_API_KEY, BACKEND_SECRET) are injected by the
# Space at run time. They are never baked into the image.
CMD ["python", "-m", "uvicorn", "demo_api.app:app", "--host", "0.0.0.0", "--port", "7860", "--timeout-keep-alive", "75"]
