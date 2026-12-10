# Start Local Agent Studio. Run from any directory.
param([ValidateSet('pytorch','vllm','trtllm')][string]$Backend)
$ErrorActionPreference = 'Stop'
if (-not $Backend) {
    $Backend = (Read-Host 'Inference backend: pytorch, vllm or trtllm [pytorch]').Trim().ToLowerInvariant()
    if (-not $Backend) { $Backend = 'pytorch' }
    if ($Backend -notin @('pytorch','vllm','trtllm')) { throw 'Unsupported inference backend.' }
}
$Backend = $Backend.ToLowerInvariant()
$projectRoot = Split-Path -Parent $PSScriptRoot
$pythonExe = Join-Path $projectRoot '.venv314\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonExe)) {
    $pythonExe = Join-Path $projectRoot '.venv\Scripts\python.exe'
}
$inferencePython = Join-Path $projectRoot '.venv-inference\Scripts\python.exe'
$nodeExe = 'C:\Program Files\nodejs\node.exe'
if (-not (Test-Path -LiteralPath $nodeExe)) {
    $nodeExe = (Get-Command node.exe -ErrorAction Stop).Source
}
$angularCli = Join-Path $projectRoot 'frontend\node_modules\@angular\cli\bin\ng.js'
if (-not (Test-Path -LiteralPath $angularCli)) { throw 'Angular dependencies missing. Run npm ci in frontend first.' }
$env:PATH = (Split-Path $nodeExe) + ';' + $env:PATH
foreach ($exe in @($pythonExe, $inferencePython)) {
    if (-not (Test-Path -LiteralPath $exe)) { throw "Python environment missing: $exe" }
}
$logRoot = Join-Path $projectRoot '.logs'
New-Item -ItemType Directory -Path $logRoot -Force | Out-Null
$envFile = Join-Path $projectRoot '.env'
$lanAccess = $false
if (Test-Path -LiteralPath $envFile) {
    $setting = Get-Content -LiteralPath $envFile | Where-Object { $_ -match '^\s*LAN_ACCESS\s*=' } | Select-Object -Last 1
    if ($setting) { $lanAccess = (($setting -split '=', 2)[1].Trim().Trim('"', "'").ToLowerInvariant() -eq 'true') }
}
function Get-Health($url) {
    try { Invoke-RestMethod -Uri $url -TimeoutSec 2 -ErrorAction Stop } catch { $null }
}
$started = @{}
function Fail-Service($name, $reason) {
    $details = foreach ($suffix in @('err', 'out')) {
        $path = Join-Path $logRoot "$name.$suffix.log"
        if (Test-Path -LiteralPath $path) { "${path}:`n" + ((Get-Content -LiteralPath $path -Tail 12) -join "`n") }
    }
    throw "$name failed: $reason`n$($details -join "`n")"
}
function Wait-Ready($name, [scriptblock]$check, [int]$seconds = 90) {
    $deadline = (Get-Date).AddSeconds($seconds)
    do {
        if ($started.ContainsKey($name) -and $started[$name].HasExited) {
            Fail-Service $name "process exited with code $($started[$name].ExitCode)"
        }
        if (& $check) { Write-Host "$name ready." -ForegroundColor Green; return }
        Start-Sleep -Milliseconds 500
    } while ((Get-Date) -lt $deadline)
    Fail-Service $name "readiness timed out after $seconds seconds"
}
function Start-ServiceProcess($name, $exe, $arguments, $directory) {
    Write-Host "Starting $name..."
    $started[$name] = Start-Process -FilePath $exe -ArgumentList $arguments -WorkingDirectory $directory -PassThru `
        -WindowStyle Hidden -RedirectStandardOutput (Join-Path $logRoot "$name.out.log") `
        -RedirectStandardError (Join-Path $logRoot "$name.err.log")
}
Push-Location $projectRoot
try {
    # Preserve the original dev script's initial account setup.
    $usersCsv = Join-Path $projectRoot 'data\auth\users.csv'
    if (-not (Test-Path -LiteralPath $usersCsv)) {
        New-Item -ItemType Directory -Path (Split-Path -Parent $usersCsv) -Force | Out-Null
        $initialPassword = [guid]::NewGuid().ToString('N')
        Set-Content -LiteralPath $usersCsv -Encoding utf8 -Value @('usuario,senha', "admin,$initialPassword")
        Write-Host "Created a local admin account. Read its generated password in $usersCsv"
    }

    # The managed gateway can be ready without a loaded GPU model.
    $gateway = Get-Health 'http://127.0.0.1:1235/health/live'
    if ($gateway -and $gateway.active_backend -ne $Backend) { throw 'A different backend is running. Run scripts/stop.ps1 before changing the global backend.' }
    @{backend=$Backend} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $logRoot 'inference-launch.json') -Encoding utf8
    if (-not $gateway -or $gateway.service -ne 'local-inference-gateway') {
        if (Get-NetTCPConnection -LocalPort 1235 -State Listen -ErrorAction SilentlyContinue) {
            throw 'Port 1235 is occupied by another service. Stop the old service first.'
        }
        Start-ServiceProcess 'gateway' $inferencePython @('-u','-m','inference.gateway','--config','inference/engines.example.json','--port','1235','--backend',$Backend) $projectRoot
    }
    Wait-Ready 'gateway' {
        $h = Get-Health 'http://127.0.0.1:1235/health/live'
        [bool]($h -and $h.status -eq 'ready' -and $h.service -eq 'local-inference-gateway')
    }

    Write-Host "Preparing global backend: $Backend (PyTorch preloads CPU masters within its RAM budget)..."
    & $inferencePython -u -m inference.startup
    if ($LASTEXITCODE -ne 0) { throw "Backend/model startup failed. See $logRoot\managed-$Backend.log" }

    $django = Get-Health 'http://127.0.0.1:8000/api/health'
    if (-not $django) {
        if (Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue) {
            throw 'Port 8000 is occupied by another service.'
        }
        & $pythonExe 'backend\manage.py' migrate --noinput
        if ($LASTEXITCODE -ne 0) { throw 'Django migrations failed.' }
        & $pythonExe 'backend\manage.py' seed_demo_flow
        if ($LASTEXITCODE -ne 0) { throw 'Demo playbook initialization failed.' }
        Start-ServiceProcess 'django' $pythonExe @('-u','backend\manage.py','runserver','127.0.0.1:8000','--noreload') $projectRoot
    }
    Wait-Ready 'django' { [bool](Get-Health 'http://127.0.0.1:8000/api/health') }

    $django = Get-Health 'http://127.0.0.1:8000/api/health'
    if ($django.worker.active -ne $true) {
        Start-ServiceProcess 'agent-worker' $pythonExe @('-u','backend\manage.py','run_agent_worker') $projectRoot
    }
    Wait-Ready 'agent-worker' {
        (Get-Health 'http://127.0.0.1:8000/api/health').worker.active -eq $true
    }

    $frontendReady = $false
    try { $frontendReady = (Invoke-WebRequest -UseBasicParsing 'http://127.0.0.1:4200' -TimeoutSec 2).StatusCode -eq 200 } catch {}
    if (-not $frontendReady) {
        if (Get-NetTCPConnection -LocalPort 4200 -State Listen -ErrorAction SilentlyContinue) {
            throw 'Port 4200 is already listening but not serving the frontend.'
        }
        $frontendHost = if ($lanAccess) { '0.0.0.0' } else { '127.0.0.1' }
        Start-ServiceProcess 'frontend' $nodeExe @('"' + $angularCli + '"', 'serve', '--host', $frontendHost, '--port', '4200', '--proxy-config', 'proxy.conf.json') (Join-Path $projectRoot 'frontend')
    }
    Wait-Ready 'frontend' {
        try { (Invoke-WebRequest -UseBasicParsing 'http://127.0.0.1:4200' -TimeoutSec 2).StatusCode -eq 200 } catch { $false }
    } 120

    Write-Host "`nLocal Agent Studio: http://127.0.0.1:4200" -ForegroundColor Cyan
    Write-Host "Global inference backend: $Backend. Other backends remain stopped."
    Write-Host "Logs: $logRoot"
    Write-Host 'To stop: .\scripts\stop.ps1'
} finally {
    Pop-Location
}
