# Lance la démo locale : MLflow (5001), API FastAPI (8000), console Flask (5000).
# Usage : clic droit > Exécuter avec PowerShell, ou dans un terminal :
#   powershell -ExecutionPolicy Bypass -File .\DEMO.ps1
# Chaque service s'ouvre dans sa propre fenêtre ; fermer la fenêtre arrête le service.

$racine = $PSScriptRoot
$py = Join-Path $racine ".venv\Scripts\python.exe"

if (-not (Test-Path $py)) {
    Write-Host "Environnement .venv introuvable : lancez d'abord l'installation." -ForegroundColor Red
    exit 1
}
if (-not (Test-Path (Join-Path $racine ".env"))) {
    Write-Host "Fichier .env manquant : copiez .env.example en .env et remplissez-le." -ForegroundColor Red
    exit 1
}

function Start-Service-Demo([string]$titre, [string]$commande) {
    $script = "`$Host.UI.RawUI.WindowTitle = '$titre'; Set-Location -LiteralPath '$racine'; & '$py' $commande"
    Start-Process powershell -WorkingDirectory $racine -ArgumentList "-NoExit", "-NoProfile", "-Command", $script
}

Start-Service-Demo "MLflow (5001)" "-m mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001"
Start-Service-Demo "API fraude (8000)" "-m uvicorn api.main:app --port 8000"
Start-Sleep -Seconds 3
Start-Service-Demo "Console Flask (5000)" "-m flask --app web.app run --port 5000"

Write-Host ""
Write-Host "Services lancés dans des fenêtres séparées. URL à ouvrir :" -ForegroundColor Green
Write-Host "  MLflow          : http://localhost:5001"
Write-Host "  API (Swagger)   : http://localhost:8000/docs"
Write-Host "  Console analyste: http://localhost:5000"
Write-Host ""
Write-Host "Application mobile (optionnel) : cd mobile ; npx expo start --web"
if (Get-Command docker -ErrorAction SilentlyContinue) {
    Write-Host "Docker Desktop est installé : 'docker compose up --build' lance aussi l'API et la console."
}
