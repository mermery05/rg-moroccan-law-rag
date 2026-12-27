$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$env:QDRANT__STORAGE__STORAGE_PATH = Join-Path (Resolve-Path (Join-Path $root '..\..')) 'data\qdrant_storage'
$env:QDRANT__TELEMETRY_DISABLED = 'true'
$logDir = Join-Path $root 'logs'
New-Item -ItemType Directory -Force $logDir | Out-Null
$healthUrl = 'http://127.0.0.1:6333/'
try {
    Invoke-RestMethod -Uri $healthUrl -TimeoutSec 2 | Out-Null
    Write-Output 'Qdrant already running at http://localhost:6333'
    exit 0
} catch {}
Start-Process -FilePath (Join-Path $root 'qdrant.exe') -WorkingDirectory $root -RedirectStandardOutput (Join-Path $logDir 'qdrant.out.log') -RedirectStandardError (Join-Path $logDir 'qdrant.err.log') -WindowStyle Hidden
for ($i = 0; $i -lt 30; $i++) {
    Start-Sleep -Milliseconds 500
    try {
        $r = Invoke-RestMethod -Uri $healthUrl -TimeoutSec 2
        Write-Output "Qdrant $($r.version) ready at http://localhost:6333"
        exit 0
    } catch {}
}
Write-Output 'Qdrant did not start; check tools\qdrant\logs\qdrant.err.log'
exit 1
