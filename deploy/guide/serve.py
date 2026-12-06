"""The guide on the public site: chat.py's Flask app on an Azure OpenAI deployment, for gunicorn in Azure Container
Apps (deploy/guide/Dockerfile, deploy/README.md).

    gunicorn -w 1 --threads 8 -b 0.0.0.0:8000 deploy.guide.serve:app

The environment is read here, and only here: no module in penumbra/site/ reads it (tests/test_site_guide_rules.py).

    AZURE_OPENAI_ENDPOINT     https://<resource>.openai.azure.com
    AZURE_OPENAI_API_KEY      the resource's key (a Container Apps secret)
    AZURE_OPENAI_DEPLOYMENT   the model deployment's name
    GUIDE_ORIGINS             the site's origins that may call the guide, comma-separated
    GUIDE_DAILY_CAP           questions per UTC day, then "unavailable" (default 500; 0 or empty: no cap)
    HF_TOKEN                  optional, read by huggingface_hub itself: the log tools (penumbra/site/logs.py)
    GUIDE_MOCK=1              no model: chat.MockModel, for the container's smoke test without a key

Requests are read by keywords (no embedding model, meaning=None).
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from penumbra.site import chat  # noqa: E402

DEFAULT_CAP = 500


def build(env=None):
    """The app from the environment (or a dict standing in for it)."""
    env = os.environ if env is None else env
    origins = tuple(o.strip().rstrip("/") for o in env.get("GUIDE_ORIGINS", "").split(",") if o.strip())
    cap = env.get("GUIDE_DAILY_CAP", str(DEFAULT_CAP)).strip()
    cap = int(cap) if cap and int(cap) > 0 else None
    if env.get("GUIDE_MOCK") == "1":
        model = chat.MockModel()
    else:
        missing = [k for k in ("AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_DEPLOYMENT") if not env.get(k)]
        if missing:
            raise SystemExit(f"deploy/guide/serve.py: set {', '.join(missing)} (or GUIDE_MOCK=1)")
        model = chat.AzureModel(env["AZURE_OPENAI_ENDPOINT"], env["AZURE_OPENAI_API_KEY"], env["AZURE_OPENAI_DEPLOYMENT"])
    return chat.create_app(model, origins, None, cap)


def __getattr__(name):
    """deploy.guide.serve:app, built when gunicorn asks for it, so that importing the module reads nothing."""
    if name == "app":
        return build()
    raise AttributeError(name)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    build().run(host="0.0.0.0", port=port, threaded=True)
