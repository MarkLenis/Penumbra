# Penumbra on Azure

The public site: the story deck and the intro in nginx on Azure Container Apps, and the guide (`penumbra/site/chat.py`) on
Azure Container Apps, answering with a model on Azure OpenAI. The plan it follows: `docs/azure_deploy_plan.md`.

| What | Where | Address |
|---|---|---|
| The site (`npm run build:penumbra`: intro, `story.html`, the old pages' redirects, `umbra.html`) | Container App `penumbra-site` (nginx, `deploy/site/`), 0.25 vCPU / 0.5 GiB, 1 replica, Sweden Central | https://penumbra-site.purplemushroom-057203de.swedencentral.azurecontainerapps.io/ |
| The guide (`deploy/guide/serve.py` in gunicorn, one process, 8 threads) | Container App `penumbra-guide`, 0.25 vCPU / 0.5 GiB, 1 replica, Sweden Central | https://penumbra-guide.purplemushroom-057203de.swedencentral.azurecontainerapps.io |
| The two images | Container Registry `penumbraacr<suffix>`, Basic | |
| The model | Azure OpenAI `penumbra-aoai-<suffix>`, UK South; deployment `gpt-4.1-mini` (2025-04-14), Global Standard, 30k tokens a minute | |
| The logs the guide may read | Hugging Face, `PenumbraAdvAI/Penumbra`, with a read-only token | |

All of it is in the resource group `rg-penumbra` (subscription "Azure for Students"). Not on the public site: Umbra's
app, lab and audit pages and `umbra serve` (they need the reader's machine); Umbra's button opens its install docs.

Why these choices: the site in a container because the subscription's policy allows no Static Web App in any of
its regions (West Europe, East US 2, Central US, West US 2, East Asia were refused); nginx sends the headers the build
writes to `staticwebapp.config.json` (the CSP with the guide's address, nosniff, the referrer policy, the cache). The
model in UK South because this subscription allows one Azure OpenAI account per region and
Sweden Central already has one (another project); `gpt-4.1-mini` because `gpt-4o-mini` can no longer be deployed
anew (both retire on 2027-04-14: move to the next small non-reasoning model before then). One replica because the
per-address limit (12 questions a minute) and the daily cap (500 questions a UTC day) are counted in the process's
memory: a second replica or worker would double them.

## Deploy and redeploy

```
az login                                    # once; az account set -s <subscription> if there are several
powershell -File deploy\azure\deploy.ps1 -OpenAILocation uksouth -HfTokenFile <file with the HF token>
```

The script is idempotent: it creates what is missing, reuses the rest, builds a new image of the guide from the
commit at `HEAD` (only the files the Dockerfile copies, by `git archive` and `.dockerignore`), and builds the site with
the guide's address, the site's address (the QR code) and Umbra's docs address into a new nginx image. At the end it prints
the site, the guide and the model deployment, and nothing else.

- Only the site changed: add `-SkipImage`. Only the guide: `-SkipSite`.
- Without `-HfTokenFile` the guide's log tools answer "not available"; every slide works from the data in the image.
- `-Budget` creates or updates a monthly budget (`-BudgetAmount`, default 20 in the subscription's currency) with
  e-mails at 50% and 100% to the signed-in account.
- After a deploy: `python deploy/check_site.py --site https://penumbra-site.purplemushroom-057203de.swedencentral.azurecontainerapps.io/ --guide https://penumbra-guide.purplemushroom-057203de.swedencentral.azurecontainerapps.io` runs the checks of
  the plan's sections 5.2 and 7 in Playwright (about 12 model questions).

Secrets: the Azure OpenAI key, the Hugging Face token and the registry's password live only as Container Apps secrets
(`aoai-key`, `hf-token`, the registry's, which the script reads from the registry's admin login). None is printed, written to a file, put in git, the image or the built site.

## Rotate the key

```
az cognitiveservices account keys regenerate -n <aoai account> -g rg-penumbra --key-name key1
powershell -File deploy\azure\deploy.ps1 -OpenAILocation uksouth -HfTokenFile <file> -SkipImage -SkipSite
```

The script reads `key1` again and stores it in the app's secret `aoai-key`; the app restarts with it. The Hugging Face
token is rotated on Hugging Face, then the same command with the new file.

## Shut it down

```
az group delete -n rg-penumbra
```

This removes the site, the guide, the registry and the model (the budget is on the subscription:
`az consumption budget delete --budget-name penumbra-monthly`). A deleted Azure OpenAI account stays soft-deleted for
48 hours: `az cognitiveservices account purge` frees its name sooner.

## What it costs a month

Prices of December 2026; check the price pages on the day.

| Piece | Cost |
|---|---|
| Container Apps, 2 apps of 1 replica, 0.25 vCPU / 0.5 GiB, always on (idle most of the time; the monthly free grant covers part) | about \$6–10 |
| Container Registry, Basic | about \$5 |
| Azure OpenAI, `gpt-4.1-mini` (\$0.40 per million tokens in, \$1.60 out): a question is up to 4 tool rounds, about 15–25k tokens in and 1k out | about \$0.01 a question, \$10 per 1,000 |

About \$15 a month with no questions; the daily cap of 500 questions bounds the model at about \$5 a day.

## Deploy from GitHub (not enabled)

`deploy/azure/github-deploy.yml` runs the same script on every push to `main` that touches `umbra-website/`,
`penumbra/site/` or `deploy/`, logged in to Azure by OIDC (no stored password). It is not in `.github/workflows/`, so
it does not run. To enable it, the repository owner:

1. Creates an app registration and its service principal (`az ad app create --display-name penumbra-deploy`,
   `az ad sp create --id <appId>`), and gives it Contributor on `rg-penumbra` and the right to read the subscription's
   budgets if `-Budget` is wanted.
2. Adds a federated credential to the app for `repo:MarkLenis/Penumbra:environment:production`
   (`az ad app federated-credential create`).
3. Creates the GitHub environment `production` and its secrets `AZURE_CLIENT_ID`, `AZURE_TENANT_ID`,
   `AZURE_SUBSCRIPTION_ID` (the IDs, not passwords).
4. Copies the file to `.github/workflows/deploy.yml`.

The Hugging Face token stays the app's secret from the manual deploy: the script keeps it when `-HfTokenFile` is not
given.
