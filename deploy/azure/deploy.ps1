<#
.SYNOPSIS
Puts Penumbra's public site on Azure: the guide (penumbra/site/chat.py) in Container Apps on an Azure OpenAI
deployment, and the story deck (npm run build:penumbra) in a second container app (nginx). See deploy/README.md.

.DESCRIPTION
Idempotent: every resource is created when missing and reused when it exists; a rerun builds a new image of the
guide and deploys the site again. Run from the repository root, after `az login` (and `az account set -s <id>`).

Secrets (the Azure OpenAI key, the Hugging Face token, the registry's password) go from one az command into the
next through variables. They are never printed, never written to a file and never put in the image or the site.
The image is built from the files committed at HEAD (git archive), filtered again by .dockerignore.

.EXAMPLE
powershell -File deploy\azure\deploy.ps1
powershell -File deploy\azure\deploy.ps1 -HfTokenFile $HOME\.penumbra\hf_token -Budget
#>
param(
    [string]$Prefix = "penumbra",
    [string]$Location = "swedencentral",       # Container Apps and the registry
    [string]$OpenAILocation = "",              # Azure OpenAI; default: $Location (a subscription may allow one account per region)
    [string]$Model = "gpt-4.1-mini",
    [string]$ModelVersion = "2025-04-14",
    [int]$Capacity = 30,                       # thousands of tokens per minute on the deployment
    [int]$DailyCap = 500,                      # questions per UTC day, then the guide answers "unavailable"
    [string]$HfTokenFile = "",                 # a file holding a read-only Hugging Face token: the log tools
    [string]$UmbraDocsUrl = "https://github.com/MarkLenis/Penumbra/blob/main/umbra/README.md",
    [switch]$Budget,                           # also a monthly budget with alerts at 50% and 100%
    [int]$BudgetAmount = 20,
    [switch]$SkipImage,                        # keep the guide's current image
    [switch]$SkipSite                          # do not build or deploy the site
)
$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"   # az acr build streams the build log; Windows' console code page breaks on some characters

function Invoke-Az {
    # az with its output returned as text; a failure stops the script (the command line is not echoed: it may hold a secret)
    $ErrorActionPreference = "Continue"   # Windows PowerShell turns az's warnings on stderr into errors otherwise
    $out = & az @args --only-show-errors
    if ($LASTEXITCODE -ne 0) { throw "az $($args[0]) $($args[1]) failed (exit $LASTEXITCODE)" }
    return $out
}

function Test-Az {
    # az show: $true when the resource exists
    $ErrorActionPreference = "Continue"
    & az @args --only-show-errors -o none 2>$null
    return $LASTEXITCODE -eq 0
}

$root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $root
$account = Invoke-Az account show -o json | ConvertFrom-Json
Write-Host "subscription: $($account.name)"
$sub = $account.id
# a short, stable suffix for the names that must be unique in Azure
$suffix = ([System.BitConverter]::ToString((New-Object System.Security.Cryptography.SHA256Managed).ComputeHash(
    [System.Text.Encoding]::UTF8.GetBytes("$sub/$Prefix"))) -replace "-", "").Substring(0, 6).ToLower()

$rg = "rg-$Prefix"
$aoai = "$Prefix-aoai-$suffix"
$deployment = $Model
$acr = ("$Prefix" + "acr$suffix") -replace "[^a-z0-9]", ""
$envName = "$Prefix-env"
$app = "$Prefix-guide"
$site = $Prefix                          # the site's address: https://penumbra.<environment>/

Invoke-Az extension add -n containerapp --upgrade -y | Out-Null

# ---- 1. resource group -------------------------------------------------------------------------------------------
if (-not (Test-Az group show -n $rg)) {
    Invoke-Az group create -n $rg -l $Location -o none
}

# ---- 2. Azure OpenAI and the model deployment --------------------------------------------------------------------
if (-not $OpenAILocation) { $OpenAILocation = $Location }
if (-not (Test-Az cognitiveservices account show -n $aoai -g $rg)) {
    Invoke-Az cognitiveservices account create -n $aoai -g $rg -l $OpenAILocation --kind OpenAI --sku S0 `
        --custom-domain $aoai --yes -o none
}
$endpoint = (Invoke-Az cognitiveservices account show -n $aoai -g $rg --query properties.endpoint -o tsv).Trim()
if (-not (Test-Az cognitiveservices account deployment show -n $aoai -g $rg --deployment-name $deployment)) {
    Invoke-Az cognitiveservices account deployment create -n $aoai -g $rg --deployment-name $deployment `
        --model-name $Model --model-version $ModelVersion --model-format OpenAI `
        --sku-name GlobalStandard --sku-capacity $Capacity -o none
}
$key = (Invoke-Az cognitiveservices account keys list -n $aoai -g $rg --query key1 -o tsv).Trim()

# ---- 3. the guide: registry, image, Container Apps ---------------------------------------------------------------
if (-not (Test-Az acr show -n $acr -g $rg)) {
    Invoke-Az acr create -n $acr -g $rg -l $Location --sku Basic -o none
}
$tag = (git rev-parse --short HEAD).Trim()
if (git status --porcelain -- penumbra deploy umbra-website/public/data umbra-website/src) {
    Write-Warning "uncommitted changes in the guide's files: the image is built from HEAD ($tag), without them"
}
$image = "$acr.azurecr.io/penumbra-guide:$tag"
if (-not $SkipImage) {
    $stage = Join-Path ([System.IO.Path]::GetTempPath()) "penumbra-guide-$tag"
    if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
    New-Item -ItemType Directory $stage | Out-Null
    # only committed files, only the ones the Dockerfile copies (the same list as .dockerignore)
    $paths = @("pyproject.toml", "README.md", ".dockerignore", "penumbra", "deploy/guide", "umbra/README.md",
        "umbra-website/public/data/penumbra",
        ":(glob)docs/*.md", ":(glob)experiments/*/README.md", ":(glob)experiments/*/logs/*.md",
        ":(glob)umbra-website/src/*/content/en.json")
    $tar = Join-Path $stage "src.tar"
    git archive --format=tar -o $tar HEAD -- @paths
    tar -xf $tar -C $stage
    Remove-Item $tar
    # --no-logs waits for the build without streaming its log (the stream breaks on Windows' console code page)
    $status = (Invoke-Az acr build -r $acr -g $rg -t "penumbra-guide:$tag" -f deploy/guide/Dockerfile $stage --no-logs --query status -o tsv).Trim()
    if ($status -ne "Succeeded") { throw "the image build ended $status (az acr task logs -r $acr)" }
    Remove-Item -Recurse -Force $stage
}

if (-not (Test-Az containerapp env show -n $envName -g $rg)) {
    Invoke-Az containerapp env create -n $envName -g $rg -l $Location --logs-destination none -o none
}

$hf = ""
if ($HfTokenFile) { $hf = (Get-Content -Raw $HfTokenFile).Trim() }
$secrets = @("aoai-key=$key") + $(if ($hf) { @("hf-token=$hf") } else { @() })
$envVars = @("AZURE_OPENAI_ENDPOINT=$endpoint", "AZURE_OPENAI_DEPLOYMENT=$deployment", "AZURE_OPENAI_API_KEY=secretref:aoai-key",
    "GUIDE_DAILY_CAP=$DailyCap") + $(if ($hf) { @("HF_TOKEN=secretref:hf-token") } else { @() })

if (-not (Test-Az containerapp show -n $app -g $rg)) {
    # the registry's admin login (a Container Apps express environment takes no managed identity for the registry);
    # the password goes into the app's secrets, never to the screen
    Invoke-Az acr update -n $acr -g $rg --admin-enabled true -o none
    $acrPassword = (Invoke-Az acr credential show -n $acr -g $rg --query "passwords[0].value" -o tsv).Trim()
    Invoke-Az containerapp create -n $app -g $rg --environment $envName --image $image `
        --registry-server "$acr.azurecr.io" --registry-username $acr --registry-password $acrPassword `
        --ingress external --target-port 8000 --min-replicas 1 --max-replicas 1 `
        --cpu 0.25 --memory 0.5Gi --secrets @secrets --env-vars @envVars -o none
} else {
    Invoke-Az containerapp secret set -n $app -g $rg --secrets @secrets -o none
    $update = @("--min-replicas", "1", "--max-replicas", "1", "--set-env-vars") + $envVars
    if (-not $SkipImage) { $update = @("--image", $image) + $update }
    Invoke-Az containerapp update -n $app -g $rg @update -o none
}
$key = $null; $hf = $null; $secrets = $null; $acrPassword = $null
$guideHost = (Invoke-Az containerapp show -n $app -g $rg --query properties.configuration.ingress.fqdn -o tsv).Trim()
$guideUrl = "https://$guideHost"

# ---- 4. the site: a second container app (nginx) ---------------------------------------------------------------------
# The subscription's policy allows no Static Web App in any of its regions, so the site is served by nginx in the same
# environment, with the headers the build writes to staticwebapp.config.json (deploy/site/).
$domain = (Invoke-Az containerapp env show -n $envName -g $rg --query properties.defaultDomain -o tsv).Trim()
$siteHost = "$site.$domain"
$siteUrl = "https://$siteHost/"

# the guide answers the site's origin (the revision restarts with the new value)
Invoke-Az containerapp update -n $app -g $rg --set-env-vars "GUIDE_ORIGINS=https://$siteHost" -o none

if (-not $SkipSite) {
    Push-Location umbra-website
    try {
        $env:VITE_CHAT_URL = $guideUrl
        $env:VITE_PUBLIC_URL = $siteUrl
        $env:VITE_UMBRA_DOCS_URL = $UmbraDocsUrl
        npm run build:penumbra
        if ($LASTEXITCODE -ne 0) { throw "npm run build:penumbra failed" }
    } finally {
        Remove-Item Env:VITE_CHAT_URL, Env:VITE_PUBLIC_URL, Env:VITE_UMBRA_DOCS_URL -ErrorAction SilentlyContinue
        Pop-Location
    }
    $stage = Join-Path ([System.IO.Path]::GetTempPath()) "penumbra-site-$tag"
    if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
    New-Item -ItemType Directory (Join-Path $stage "deploy/site") | Out-Null
    Copy-Item -Recurse umbra-website/dist-penumbra (Join-Path $stage "html")
    Copy-Item deploy/site/Dockerfile, deploy/site/nginx.conf (Join-Path $stage "deploy/site")
    # the headers of staticwebapp.config.json as nginx lines
    $headers = (Get-Content -Raw umbra-website/dist-penumbra/staticwebapp.config.json | ConvertFrom-Json).globalHeaders
    $lines = $headers.PSObject.Properties | ForEach-Object { "add_header $($_.Name) `"$($_.Value)`" always;" }
    [System.IO.File]::WriteAllLines((Join-Path $stage "headers.inc"), [string[]]$lines)
    $siteTag = "penumbra-site:$tag-$(Get-Date -Format yyyyMMddHHmmss)"
    $status = (Invoke-Az acr build -r $acr -g $rg -t $siteTag -f deploy/site/Dockerfile $stage --no-logs --query status -o tsv).Trim()
    Remove-Item -Recurse -Force $stage
    if ($status -ne "Succeeded") { throw "the site's image build ended $status (az acr task logs -r $acr)" }
    $siteImage = "$acr.azurecr.io/$siteTag"
    if (-not (Test-Az containerapp show -n $site -g $rg)) {
        $acrPassword = (Invoke-Az acr credential show -n $acr -g $rg --query "passwords[0].value" -o tsv).Trim()
        Invoke-Az containerapp create -n $site -g $rg --environment $envName --image $siteImage `
            --registry-server "$acr.azurecr.io" --registry-username $acr --registry-password $acrPassword `
            --ingress external --target-port 8080 --min-replicas 1 --max-replicas 1 --cpu 0.25 --memory 0.5Gi -o none
        $acrPassword = $null
    } else {
        Invoke-Az containerapp update -n $site -g $rg --image $siteImage -o none
    }
}

# ---- budget (optional): monthly, alerts at 50% and 100% to the signed-in account -----------------------------------
if ($Budget) {
    $mail = (Invoke-Az account show --query user.name -o tsv).Trim()
    $start = (Get-Date -Day 1).ToString("yyyy-MM-01")
    $body = @{ properties = @{
        category = "Cost"; amount = $BudgetAmount; timeGrain = "Monthly"
        timePeriod = @{ startDate = "$($start)T00:00:00Z"; endDate = "2028-12-31T00:00:00Z" }
        notifications = @{
            half = @{ enabled = $true; operator = "GreaterThanOrEqualTo"; threshold = 50; contactEmails = @($mail) }
            full = @{ enabled = $true; operator = "GreaterThanOrEqualTo"; threshold = 100; contactEmails = @($mail) }
        } } } | ConvertTo-Json -Depth 6 -Compress
    $bodyFile = New-TemporaryFile
    Set-Content -Path $bodyFile -Value $body -Encoding utf8
    try {
        Invoke-Az rest --method put `
            --url "https://management.azure.com/subscriptions/$sub/providers/Microsoft.Consumption/budgets/$Prefix-monthly?api-version=2023-05-01" `
            --body "@$bodyFile" -o none
    } finally { Remove-Item $bodyFile }
    Write-Host "budget: $BudgetAmount a month (the subscription's currency), alerts at 50% and 100%"
}

# ---- 5. what was made ---------------------------------------------------------------------------------------------
Write-Host "site:  $siteUrl"
Write-Host "guide: $guideUrl"
Write-Host "model: $deployment ($Model $ModelVersion, $Capacity k TPM)"
