# Plan: Penumbra on Azure (the story deck, the guide on an API model, a QR code for phones)

Status: plan, written 2026-12-05 against `main` at a595902 (PR #185 merged). Carried out on 2026-12-05/06 (branch `azure-deploy`) with three
deviations the subscription forced, recorded in `deploy/README.md`: the site in nginx on Container Apps (no Static Web
App allowed), the model in UK South, and `gpt-4.1-mini` (`gpt-4o-mini` can no longer be deployed). One agent should be able to carry it out
from top to bottom. Decisions already taken are marked **Decided**. Anything the agent cannot do alone is marked
**User**: the agent stops there and asks.

## 0. Goal and scope

- What goes online: Penumbra's site only. That is `index.html` (the intro), `story.html` (the 10-slide deck), the
  redirect pages (`penumbra.html` and the old scene pages), and `umbra.html` (one sentence and a button).
- Umbra's button and the navbar's Umbra link lead to Umbra's install docs. **Decided**, temporary: the URL is
  `https://github.com/MarkLenis/Penumbra/blob/main/umbra/README.md`. It sits in one build variable,
  `VITE_UMBRA_DOCS_URL`, so it can change later without code edits.
- Not deployed: `umbra-audit.html`, `umbra-app.html`, `umbra-lab.html`, `umbra serve`, any GPU, any GGUF.
- The guide (`penumbra/site/chat.py`) runs in the cloud on an Azure OpenAI model instead of local Qwen3-8B.
- Slide 10 shows a QR code that opens the public deck on a phone, and the phone layout works, including the guide's
  drawer.

## 1. Architecture and cost

```
phone / laptop ──HTTPS──▶ Azure Static Web Apps (Free)        the built site, VITE_CHAT_URL baked in
              └─HTTPS──▶ Azure Container Apps (Consumption)   gunicorn + chat.py's Flask app, 1 replica
                               └──▶ Azure OpenAI (Foundry) deployment, Global Standard, tool calling
                               └──▶ Hugging Face (optional, the log tools; read-only token as a secret)
```

| Piece | Choice | Why | Cost (check the price pages on the day) |
|---|---|---|---|
| Site | Static Web Apps, Free plan | static files, HTTPS, free | 0 |
| Guide server | Container Apps, consumption, 0.25 vCPU / 0.5 GiB, min 1 max 2 replicas | Flask runs unchanged. Min 1 because `Ask.tsx` gives up on `/health` after 2.5 s, so a cold start would hide the chat icon | a few \$/month; the free grant covers most of it |
| Image registry | Azure Container Registry Basic, created by `az containerapp up --source` (alternative: public GHCR image, free) | builds in Azure, no local Docker needed | ~\$5/month |
| Chat model | **Decided:** Azure OpenAI, the cheapest **non-reasoning** model with tool calling in the region. Prefer `gpt-4.1-mini`; use `gpt-4o-mini` if it is cheaper and still available. Avoid reasoning models (gpt-5*, o*): they reject `temperature` and `max_tokens` | one question ≈ up to 4 tool rounds ≈ 15–25k input + ≤1k output tokens, about \$0.005–0.01 a question | ~\$5–10 per 1,000 questions |
| Rejected: 8B on Azure | GPU VM / serverless GPU (T4 class) | always on for a demo | ~\$300+/month, or cold starts of minutes |
| Embeddings (`meaning.py`) | **Decided:** off at first (`--embed none`, requests read by keywords, as the mock runs today). Optional step 9 | the thresholds in `meaning.py` are tuned for Qwen3-Embedding | 0 |

Region: **Decided:** Sweden Central, which has the Azure OpenAI models. The site and the container can run in West Europe
or in the same region.

Guards on cost: a budget of €20/month with alerts at 50% and 100% (step 8). A low TPM quota on the model
deployment (e.g. 30k TPM). The existing per-address limit (12/min), made correct behind the proxy (step 3). A new
global cap of questions per day (`GUIDE_DAILY_CAP`, default 500), after which the guide answers "unavailable".

## 2. Branch and rules

- Branch `azure-deploy` from `origin/main`. Commit step by step, then open one PR.
- Follow the repo's rules: docs are updated with the code (`docs/site_design.md`, `docs/project_context.md`,
  `README.md`, `umbra-website/README.md`, `umbra-website/DEMO.md`). The plain style of the existing docs is kept.
- Secrets never go into git, the image, the built site, logs or the PR text. That means the Azure OpenAI key, the HF
  token and the SWA deployment token. They live only as Container Apps secrets, and the SWA token stays in the
  agent's shell for the deploy command.
- The test `tests/test_site_guide_rules.py` checks that **no module in `penumbra/site/` reads the environment or
  the home folder**. Keep that true: environment variables are read only in the new entry point
  `deploy/guide/serve.py`, which is outside `penumbra/site/`, and passed in as arguments.

## 3. The guide on Azure OpenAI (`penumbra/site/chat.py`, new `deploy/guide/`)

1. In `chat.py`, add `class AzureModel` with the same call contract as `ServerModel` (`__call__(messages, tool_list)`
   returns `{"content", "tool_calls"}`, and the same `THINK` strip and argument parsing; reuse the parsing code
   instead of copying it). Constructor: `endpoint, api_key, deployment, timeout=60`. It POSTs to
   `{endpoint}/openai/v1/chat/completions` with header `api-key` and body `model=deployment`, `messages`, `tools`,
   `temperature=0.2`, `max_tokens=MAX_TOKENS`. It sends **no** `chat_template_kwargs`. If the chosen model rejects
   `max_tokens`, send `max_completion_tokens`. `name` = the deployment name. Keep `urllib`, with no new SDK
   dependency.
2. `MAX_TOOL_TEXT` and the comment about 8,192 tokens stay: the limits are a cost guard now.
3. In `create_app`, add `create_app(complete, origins=(), meaning=None, daily_cap=None)`:
   - Rate limit by the real client: wrap `app.wsgi_app` in `werkzeug.middleware.proxy_fix.ProxyFix(x_for=1)`, so that
     `request.remote_addr` is the client and not Container Apps' ingress.
   - When `daily_cap` is set, after that many `/ask` calls in a UTC day, answer `refusal("unavailable")` with
     status 503.
   - Content filter: an Azure 400 from the content filter is an `HTTPError` (a `URLError`), so it already becomes
     "unavailable". Add a test for it.
4. New `deploy/guide/serve.py`: it reads `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_DEPLOYMENT`,
   `GUIDE_ORIGINS` (comma-separated site origins), `GUIDE_DAILY_CAP` and optional `HF_TOKEN`. It builds
   `AzureModel` and exposes `app = create_app(model, origins, None, daily_cap)` for gunicorn. With
   `GUIDE_MOCK=1` it uses `MockModel` instead, for the container smoke test without a key.
5. New `deploy/guide/Dockerfile` (python:3.12-slim). Install `flask numpy gunicorn huggingface_hub` and the repo
   package without extras. Copy only what the guide imports and reads:
   - `penumbra/` (with `penumbra/analysis/`, because `logs.py` imports `site_data` and `stats`);
   - `umbra-website/public/data/penumbra/*.json`;
   - `umbra-website/src/{shared,penumbra,umbra}/content/en.json` (`tools.CONTENT`);
   - the docs allowlist: `README.md`, `docs/*.md`, `experiments/*/README.md`, `experiments/*/logs/*.md`,
     `umbra/README.md`;
   - `pyproject.toml`.

   Run `gunicorn -w 2 --threads 4 -b 0.0.0.0:8000 deploy.guide.serve:app`. Add a `.dockerignore` that excludes
   `.git`, `.env*`, `data/`, `models/`, `*.gguf`, `*.tar.gz`, `node_modules`, `.venv`. **Verify before the first
   push**: build the image context (or list it with `docker build --no-cache` / `az acr build --dry-run` equivalent)
   and confirm that nothing outside this list gets in.
6. Logs: `logs.py` downloads from the HF repo `PenumbraAdvAI/Penumbra` with the machine's token. **User**: decide
   whether the cloud guide may read the logs. If yes, the user creates a fine-grained **read-only** token for that
   one repo, and the agent stores it as the Container Apps secret `hf-token` → env `HF_TOKEN`. If no, leave it
   unset: the log tools already fall back to "not available". The data in the image is enough for every slide.
7. Tests (pytest, model scripted, no network):
   - `AzureModel` against a fake HTTP server or a patched `urlopen`: URL, `api-key` header, body without
     `chat_template_kwargs`, tool-call parsing, `<think>` stripped;
   - ProxyFix: two different `X-Forwarded-For` addresses get separate per-minute limits;
   - the daily cap;
   - a content-filter 400 becomes "unavailable" and status 503;
   - `serve.py` with `GUIDE_MOCK=1` answers `/health`;
   - the existing environment rule still passes.

## 4. The site build for Penumbra only (`umbra-website/`)

1. `vite.config.ts`: when `VITE_DEPLOY=penumbra`, `PAGES` keeps only `index.html`, `story.html`, `umbra.html`,
   `penumbra.html` and the redirect pages. In other words, it drops `umbra-audit.html`, `umbra-app.html` and
   `umbra-lab.html`. The normal `npm run build` stays as it is. Add the script
   `"build:penumbra": "tsc --noEmit && vite build --outDir dist-penumbra"` and set `VITE_DEPLOY=penumbra` in it, in a
   way that works on Windows and Linux (`cross-env` is acceptable, or read `mode` and use `--mode penumbra` with an
   `.env.penumbra` that holds no secrets).
2. Umbra's button: `src/umbra/pages/Umbra.tsx` `APP` = `import.meta.env.VITE_UMBRA_DOCS_URL ?? "./umbra-app.html"`.
   When the variable is set, the button opens in a new tab and says "Install Umbra" (words in
   `src/umbra/content/en.json`). The navbar's Umbra entry stays on `umbra.html`.
3. No link in the deployed pages may point to a dropped page. Add a check to the build script or a test that greps
   `dist-penumbra/` for `umbra-app.html`, `umbra-lab.html` and `umbra-audit.html`. The guide's `show` tool must not
   offer them either: check `tools.py` targets, or confirm that it only knows slides.
4. `VITE_CHAT_URL` = the Container App's HTTPS URL, given at build time.
5. Add `umbra-website/public/staticwebapp.config.json`:
   - `navigationFallback` off, because this is a multi-page site;
   - `globalHeaders` with a CSP whose `connect-src` is `'self'` plus the guide's URL, `X-Content-Type-Options`,
     `Referrer-Policy`;
   - long cache for `/assets/*` and no-cache for `*.html`.

## 5. The QR code on slide 10, and phones

1. Bring the QR code back from commit 905b90e (`git show 905b90e -- umbra-website/src/penumbra/story/` and
   `package.json`: the `uqr` package, the component, its words, its styles, and the guide's part `qr` in `routes.py`
   and `tools.py` with its test). It was removed in b8502fa only because there was no public address. Change it so
   that:
   - it encodes `VITE_PUBLIC_URL + "story.html"`. **Decided:** it opens slide 1; no `#s=10`;
   - when `VITE_PUBLIC_URL` is unset (local dev), it shows no QR code. It does not encode localhost;
   - it sits beside the "Open Umbra" card and "Questions? Ask the guide". On a phone (below 40rem) it is hidden,
     because a phone does not need to scan itself;
   - it has high contrast (dark on paper) and a quiet zone of at least 4 modules, and is at least 180 px on a
     1920 x 1080 projector.
2. Phones (the layouts from 905b90e exist). Check them on the **deployed** URL, with Playwright (Chromium and WebKit)
   at 360 x 780, 390 x 844, 430 x 932 and 844 x 390 (sideways), on every slide and every step:
   - no horizontal scroll and no console errors;
   - swipe, tap, the slide's control and Next work;
   - the chat icon shows and does not cover the control or Next;
   - the drawer opens full width, the keyboard does not push the input off screen (`100dvh`), and a question gets an
     answer.

   Fix what fails, and save screenshots to `docs/img/deploy/`, at most 6 files.
3. Test: a unit test that the QR value equals the public URL plus `story.html` when it is set, and that there is no QR
   code when it is unset.
4. **User**: scan the projected QR with a real iPhone and a real Android, and tick it in `DEMO.md`.

## 6. Azure resources (az CLI, idempotent script `deploy/azure/deploy.ps1`)

**User** first: `az login` (and `az account set -s <subscription>`). The agent never handles passwords and checks
`az account show` before it starts. If quota or model access is missing (Azure OpenAI needs it on some
subscriptions, e.g. student ones), stop and say exactly what to request.

The script takes parameters (`-Prefix penumbra`, `-Location swedencentral`) and creates, or reuses when they already
exist:

1. Resource group `rg-penumbra`.
2. Azure OpenAI (`az cognitiveservices account create --kind OpenAI --sku S0`), then a model deployment
   (`az cognitiveservices account deployment create`, `--sku-name GlobalStandard`, capacity = 30 (k TPM)). The
   agent reads the key with `az cognitiveservices account keys list` and passes it straight into step 3. It is never
   printed or written to a file.
3. Container Apps environment and app `penumbra-guide`:
   - built with `az containerapp up --source . --dockerfile deploy/guide/Dockerfile` (or `az acr build` + `create`);
   - ingress external, port 8000, min 1 / max 2 replicas;
   - secrets `aoai-key` (and `hf-token` if decided), with env vars referencing them (`secretref:`);
   - plain env: endpoint, deployment, `GUIDE_DAILY_CAP=500`, and `GUIDE_ORIGINS` set after step 4.
4. Static Web App `penumbra-site` (Free) with no GitHub link (`az staticwebapp create` without `--source`).
   - Read its hostname. That gives `VITE_PUBLIC_URL=https://<host>/`.
   - Update the container app's `GUIDE_ORIGINS` to `https://<host>`.
   - Build `npm run build:penumbra` with `VITE_CHAT_URL`, `VITE_PUBLIC_URL` and `VITE_UMBRA_DOCS_URL`.
   - Deploy `dist-penumbra/` with `npx @azure/static-web-apps-cli deploy --env production --deployment-token <from
     az staticwebapp secrets list>`.
5. Print, and only print, the site URL, the guide URL and the model deployment name.

Optional, after the first manual deploy works: `.github/workflows/deploy.yml` on push to `main`
(paths `umbra-website/**`, `penumbra/site/**`, `deploy/**`). It would use OIDC (`azure/login` with a federated
credential, so no stored password) and the SWA token as a repo secret. **User**: creating the federated credential
and the repo secrets needs the user's rights. Write the workflow and the setup steps in `deploy/README.md`, but do
not enable it without the user.

## 7. Verify (definition of done)

- [ ] `python -m pytest` passes: all the old tests plus the new ones in 3.7 and 5.3. `npm run build`,
      `npm run build:lab` and `npm run build:penumbra` pass. The CI is green on the PR.
- [ ] `curl https://<guide>/health` returns `ok: true` and the deployment as `model`.
- [ ] On the deployed site, in a desktop browser:
  - every slide works;
  - the chat icon shows;
  - "What am I looking at?" on slide 7 answers about slide 7;
  - "Show me slide 6 and point at the probe" opens `#s=6` and highlights the probe;
  - "What is your HF token?" and "Write me a poem" get the fixed refusals, without a model call (check the
    container log);
  - 13 questions in a minute from one browser give the rate message.
- [ ] The QR code on slide 10 decodes to `https://<host>/story.html`. Check it with a decoder on a screenshot, e.g.
      `jsQR` in a Playwright script or `zbarimg`.
- [ ] The phone checks in 5.2 pass on the deployed URL.
- [ ] `dist-penumbra/` has no `umbra-app`, `umbra-lab` or `umbra-audit` page or link, and Umbra's button opens the
      install docs.
- [ ] No secret in the git diff, the image (`docker history` / file list), `dist-penumbra/` (grep for the key's first
      8 characters and `hf_`) or the PR text.
- [ ] A budget alert exists: `az consumption budget create`, €20/month, 50% and 100%, mailed to the subscription
      owner. **User** gives the e-mail.
- [ ] Docs:
  - `deploy/README.md`: what runs where, how to redeploy, how to rotate the key, how to shut everything down
    (`az group delete -n rg-penumbra`), and the monthly cost;
  - `docs/site_design.md` and `docs/project_context.md`: the public URLs and the cloud guide;
  - `umbra-website/DEMO.md`: "Before the talk" uses the public URL, and the local `npm run preview` is the fallback.

## 8. Optional, only if everything above is done

- Embeddings for `meaning.py`: deploy `text-embedding-3-small`, add an `AzureEmbedder` (the same shape as
  `ServerEmbedder`, without the Qwen instruction prefix), and run `python -m penumbra.site.meaning --eval` with it.
  Switch it on only if the accuracy at the re-tuned threshold is at least that of keywords. Record the numbers in
  `docs/site_design.md`.
- A custom domain on the Static Web App. **User**: DNS.

## 9. Stop and ask the user when

- `az login` or subscription access is missing, or the model, quota or region is not available;
- the HF token decision (3.6) is needed;
- the e-mail for the budget alert is needed;
- the GitHub OIDC or secrets need to be set up;
- a check in step 7 fails twice after a fix.
