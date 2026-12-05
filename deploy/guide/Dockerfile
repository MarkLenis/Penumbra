# The site's guide (penumbra/site/chat.py) on an Azure OpenAI deployment, for Azure Container Apps.
# Build context: the repository root, or the folder deploy/azure/deploy.ps1 stages with only the files below.
# Only what the guide imports and reads is copied: no data/, no models, no .git, no secrets (deploy/README.md).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN pip install flask numpy gunicorn huggingface_hub && useradd --create-home guide
WORKDIR /app

COPY pyproject.toml README.md ./
COPY penumbra/ penumbra/
RUN pip install --no-deps -e .
COPY docs/ docs/
COPY experiments/ experiments/
COPY umbra/README.md umbra/README.md
COPY umbra-website/public/data/penumbra/ umbra-website/public/data/penumbra/
COPY umbra-website/src/shared/content/en.json umbra-website/src/shared/content/en.json
COPY umbra-website/src/penumbra/content/en.json umbra-website/src/penumbra/content/en.json
COPY umbra-website/src/umbra/content/en.json umbra-website/src/umbra/content/en.json
COPY deploy/guide/serve.py deploy/guide/serve.py

# logs.py downloads the Hugging Face logs into data/logs/hf/ on first use
RUN mkdir -p data/logs && chown -R guide data
USER guide
EXPOSE 8000
# One process: the per-address limit and the daily cap are counted in memory (chat.create_app)
CMD ["gunicorn", "-w", "1", "--threads", "8", "--timeout", "120", "-b", "0.0.0.0:8000", "deploy.guide.serve:app"]
