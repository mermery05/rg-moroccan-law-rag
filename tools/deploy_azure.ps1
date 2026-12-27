# Minimal demo deployer for Azure Container Apps.
# Prerequisites: Azure CLI (`az login`), a Qdrant Cloud cluster, a Groq API key.
param(
    [Parameter(Mandatory = $true)][string]$ResourceGroup,
    [Parameter(Mandatory = $true)][string]$AcrName,
    [Parameter(Mandatory = $true)][string]$QdrantUrl,
    [Parameter(Mandatory = $true)][string]$QdrantApiKey,
    [Parameter(Mandatory = $true)][string]$GroqApiKey,
    [string]$Location = "westeurope",
    [string]$AppName = "moroccan-law-rag",
    [string]$QdrantCollection = "moroccan_law_qalam_e5_small_v1",
    [string]$ImageTag = "v1"
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
$envName = "$AppName-env"
$acrServer = "$AcrName.azurecr.io"
$image = "$acrServer/${AppName}:${ImageTag}"

az account show --output none
if ($LASTEXITCODE -ne 0) { throw "Run 'az login' first." }

az extension add --name containerapp --upgrade --output none
if ($LASTEXITCODE -ne 0) { throw "Could not install the Azure Container Apps CLI extension." }

az provider register --namespace Microsoft.App --wait --output none
if ($LASTEXITCODE -ne 0) { throw "Could not register Microsoft.App." }
az provider register --namespace Microsoft.OperationalInsights --wait --output none
if ($LASTEXITCODE -ne 0) { throw "Could not register Microsoft.OperationalInsights." }

az group show --name $ResourceGroup --output none 2>$null
if ($LASTEXITCODE -ne 0) {
    az group create --name $ResourceGroup --location $Location --output none
    if ($LASTEXITCODE -ne 0) { throw "Could not create resource group '$ResourceGroup'." }
}

az acr show --name $AcrName --resource-group $ResourceGroup --output none 2>$null
if ($LASTEXITCODE -ne 0) {
    az acr create --name $AcrName --resource-group $ResourceGroup --location $Location --sku Basic --output none
    if ($LASTEXITCODE -ne 0) { throw "Could not create Azure Container Registry '$AcrName'." }
}
az acr update --name $AcrName --admin-enabled true --output none
if ($LASTEXITCODE -ne 0) { throw "Could not enable registry admin credentials for this demo." }

Push-Location $repoRoot
try {
    az acr build --registry $AcrName --image "${AppName}:${ImageTag}" .
    if ($LASTEXITCODE -ne 0) { throw "Container image build/push failed." }
} finally {
    Pop-Location
}

$acrCreds = az acr credential show --name $AcrName --output json | ConvertFrom-Json
if ($LASTEXITCODE -ne 0) { throw "Could not read registry credentials." }

az containerapp env show --name $envName --resource-group $ResourceGroup --output none 2>$null
if ($LASTEXITCODE -ne 0) {
    az containerapp env create --name $envName --resource-group $ResourceGroup --location $Location --output none
    if ($LASTEXITCODE -ne 0) { throw "Could not create Container Apps environment '$envName'." }
}

az containerapp create `
    --name $AppName `
    --resource-group $ResourceGroup `
    --environment $envName `
    --image $image `
    --registry-server $acrServer `
    --registry-username $acrCreds.username `
    --registry-password $acrCreds.passwords[0].value `
    --target-port 8000 `
    --ingress external `
    --cpu 1.0 `
    --memory 2.0Gi `
    --min-replicas 0 `
    --max-replicas 1 `
    --secrets `
        "groq-api-key=$GroqApiKey" `
        "qdrant-api-key=$QdrantApiKey" `
    --env-vars `
        "QDRANT_URL=$QdrantUrl" `
        "QDRANT_COLLECTION=$QdrantCollection" `
        "GROQ_API_KEY=secretref:groq-api-key" `
        "QDRANT_API_KEY=secretref:qdrant-api-key" `
        "AZURE_STORAGE_CONNECTION_STRING=unused" `
        "AZURE_STORAGE_CONTAINER_NAME=raw-laws" `
        "AZURE_DI_ENDPOINT=https://example.invalid" `
        "AZURE_DI_KEY=unused" `
        "DATA_DIR=/app/data" `
    --output none
if ($LASTEXITCODE -ne 0) { throw "Could not create/update Container App '$AppName'." }

$fqdn = az containerapp show --name $AppName --resource-group $ResourceGroup --query "properties.configuration.ingress.fqdn" --output tsv
if ($LASTEXITCODE -ne 0 -or -not $fqdn) { throw "Could not read the Container App URL." }

Write-Host "Deployed: https://$fqdn"
Write-Host "Checks:   https://$fqdn/health/live  and  https://$fqdn/health/ready"
