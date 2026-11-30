# Start PitWall AI for local development on Windows: backend on :8000, frontend on :5173.
#   powershell -ExecutionPolicy Bypass -File dev.ps1              (add -NoBrowser to not open a tab)
# The first run also sets everything up: backend\.venv with the Python packages, and
# frontend\node_modules. Later runs skip straight to starting the servers.
param([switch]$NoBrowser)

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$backend = Join-Path $root "backend"
$frontend = Join-Path $root "frontend"
$venvPy = Join-Path $backend ".venv\Scripts\python.exe"

function Stop-WithError([string]$message) {
    Write-Host $message -ForegroundColor Red
    exit 1
}
# Asks .NET rather than Get-NetTCPConnection, which can take several seconds per call: Find-Port
# may test dozens of ports, and the browser wait below tests one every half second.
function Test-Listening([int]$port) {
    $listeners = [System.Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners()
    [bool]($listeners | Where-Object { $_.Port -eq $port })
}
function Test-PortFree([int]$port) {
    try {
        $listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, $port)
        $listener.Start(); $listener.Stop(); $true
    } catch { $false }
}
# Windows can reserve port ranges for Hyper-V or WSL (see `netsh interface ipv4 show
# excludedportrange protocol=tcp`), and nothing can use a reserved port even though no program
# listens on it. The ranges move between reboots. So each server gets the first port from its
# default that is either serving already (from an earlier run) or free.
function Find-Port([int]$start) {
    for ($port = $start; $port -lt $start + 200; $port++) {
        if ((Test-Listening $port) -or (Test-PortFree $port)) { return $port }
    }
    Stop-WithError "No usable port between $start and $($start + 199)."
}
function Format-Quoted([string]$text) { "'" + $text.Replace("'", "''") + "'" }

# --- Python ----------------------------------------------------------------------------
if (-not (Test-Path $venvPy)) {
    Write-Host "Creating backend\.venv ..." -ForegroundColor Cyan
    if (Get-Command py -ErrorAction SilentlyContinue) { py -3 -m venv "$backend\.venv" }
    elseif (Get-Command python -ErrorAction SilentlyContinue) { python -m venv "$backend\.venv" }
    if (-not (Test-Path $venvPy)) {
        Stop-WithError "Could not create a Python environment. Install Python 3.11+ from https://www.python.org/downloads/ and run this again."
    }
}
& $venvPy -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)"
if ($LASTEXITCODE -ne 0) {
    Stop-WithError "backend\.venv uses Python older than 3.11. Delete backend\.venv and run this again with Python 3.11+."
}
& $venvPy -c "import fastapi, uvicorn, lightgbm, shap, scipy, requests_cache" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Installing Python packages (the first time takes a few minutes) ..." -ForegroundColor Cyan
    & $venvPy -m pip install --disable-pip-version-check -r "$backend\requirements.txt"
    if ($LASTEXITCODE -ne 0) { Stop-WithError "pip install failed, see the messages above." }
}

# --- Node ------------------------------------------------------------------------------
if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
    Stop-WithError "npm not found. Install Node.js 20+ from https://nodejs.org and run this again."
}
if (-not (Test-Path (Join-Path $frontend "node_modules\.bin\vite.cmd"))) {
    Write-Host "Installing frontend packages ..." -ForegroundColor Cyan
    Push-Location $frontend
    npm ci
    $npmOk = $LASTEXITCODE -eq 0
    Pop-Location
    if (-not $npmOk) { Stop-WithError "npm ci failed, see the messages above." }
}

# --- Start both servers, each in its own window ------------------------------------------
$apiPort = Find-Port 8000
$webPort = Find-Port 5173
if (Test-Listening $apiPort) {
    Write-Host "Port $apiPort is already in use, so the backend is probably running already." -ForegroundColor Yellow
} else {
    Start-Process powershell -ArgumentList "-NoExit", "-Command",
        "Set-Location $(Format-Quoted $backend); & $(Format-Quoted $venvPy) -m uvicorn app.main:app --reload --port $apiPort"
}
if (Test-Listening $webPort) {
    Write-Host "Port $webPort is already in use, so the frontend is probably running already." -ForegroundColor Yellow
} else {
    Start-Process powershell -ArgumentList "-NoExit", "-Command",
        "Set-Location $(Format-Quoted $frontend); `$env:PITWALL_API_PORT = '$apiPort'; `$env:PITWALL_WEB_PORT = '$webPort'; npm run dev"
}

Write-Host "Backend:  http://127.0.0.1:$apiPort/docs"
Write-Host "Frontend: http://localhost:$webPort"
if (-not $NoBrowser) {
    for ($i = 0; $i -lt 60 -and -not (Test-Listening $webPort); $i++) { Start-Sleep -Milliseconds 500 }
    Start-Process "http://localhost:$webPort"
}
