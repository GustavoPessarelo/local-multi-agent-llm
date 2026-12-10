# Stop only this project's services and inference engines.
# -TerminateWsl also stops every process in Ubuntu-24.04.
param([switch]$TerminateWsl, [switch]$ShutdownWsl)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$inferencePython = Join-Path $projectRoot '.venv-inference\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $inferencePython)) { throw "Missing: $inferencePython" }

# Use psutil (already used by inference.managed_process) to identify processes
# by their actual working directory and command, not just by a port or name.
$stopLocal = @'
import os
import sys
import psutil

root = os.path.normcase(os.path.realpath(sys.argv[1]))

def inside(path):
    try:
        return os.path.commonpath([root, os.path.normcase(os.path.realpath(path))]) == root
    except (ValueError, TypeError, OSError):
        return False

def classify(p):
    try:
        args = p.cmdline()
        if not args or not inside(p.cwd()):
            return None
        name = p.name().lower()
        cmd = " ".join(args).lower().replace("\\", "/")
        if name.startswith("python"):
            if "manage.py" in cmd and "run_agent_worker" in args:
                return "worker"
            if "inference.gateway" in args:
                return "gateway"
            if "manage.py" in cmd and "runserver" in args:
                return "django"
        if name in ("node.exe", "node", "cmd.exe") and (
            "npm-cli.js" in cmd or "angular/cli" in cmd or
            "ng.js" in cmd or "npm.cmd" in cmd or "ng serve" in cmd
        ):
            return "frontend"
    except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
        pass
    return None

failed = False
# Stop job producers/consumers before the gateway and GPU engines.
for kind in ("worker", "frontend", "django", "gateway"):
    owned = {}
    for p in psutil.process_iter():
        if classify(p) == kind:
            try:
                for child in p.children(recursive=True):
                    owned[child.pid] = child
                owned[p.pid] = p
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
    if not owned:
        print(f"{kind}: not running")
        continue
    print(f"{kind}: stopping {len(owned)} process(es)")
    for p in owned.values():
        try:
            p.terminate()
        except psutil.NoSuchProcess:
            pass
        except psutil.AccessDenied:
            failed = True
    _, alive = psutil.wait_procs(list(owned.values()), timeout=5)
    for p in alive:
        try:
            p.kill()
        except psutil.NoSuchProcess:
            pass
        except psutil.AccessDenied:
            failed = True
    _, alive = psutil.wait_procs(alive, timeout=5)
    if alive:
        print(f"{kind}: still running {[p.pid for p in alive]}", file=sys.stderr)
        failed = True
sys.exit(int(failed))
'@

$failed = $false
Push-Location $projectRoot
try {
    $stopLocal | & $inferencePython - $projectRoot
    if ($LASTEXITCODE -ne 0) { $failed = $true; Write-Warning 'Some Windows services could not be stopped.' }

    Write-Host 'Stopping PyTorch...'
    & $inferencePython -m inference.managed_process stop pytorch
    if ($LASTEXITCODE -ne 0) { $failed = $true; Write-Warning 'PyTorch shutdown failed.' }
    else {
        $residencySnapshot = Join-Path $projectRoot '.logs\model-lifecycle.json'
        if (Test-Path -LiteralPath $residencySnapshot) { Remove-Item -LiteralPath $residencySnapshot -Force }
    }

    # Avoid starting WSL just to stop engines if it is already stopped.
    $distro = 'Ubuntu-24.04'
    $running = @(& wsl.exe --list --running --quiet 2>$null)
    $wslExit = $LASTEXITCODE
    $running = @($running | ForEach-Object { (($_ -replace "`0", '') -replace ([string][char]0xFEFF), '').Trim() })
    if ($wslExit -ne 0) {
        $failed = $true
        Write-Warning 'Could not determine WSL status.'
    } elseif ($ShutdownWsl) {
        Write-Host 'Shutting down WSL (all distributions) to release VM memory...'
        & wsl.exe --shutdown
        if ($LASTEXITCODE -ne 0) { $failed = $true; Write-Warning 'WSL shutdown failed.' }
    } elseif ($running -contains $distro) {
        if ($TerminateWsl) {
            Write-Host "Terminating $distro (all processes in this distribution)..."
            & wsl.exe --terminate $distro
            if ($LASTEXITCODE -ne 0) { $failed = $true; Write-Warning 'WSL termination failed.' }
        } else {
            $linuxRoot = (& wsl.exe -d $distro -e wslpath -a $projectRoot | Out-String).Trim()
            if ($LASTEXITCODE -ne 0 -or -not $linuxRoot) {
                $failed = $true
                Write-Warning 'Could not resolve the project directory in WSL.'
            } else {
                foreach ($engine in @('vllm','trtllm')) {
                    Write-Host "Stopping $engine..."
                    & wsl.exe -d $distro --cd $linuxRoot -e python3 -m inference.managed_process stop $engine
                    if ($LASTEXITCODE -ne 0) { $failed = $true; Write-Warning "$engine shutdown failed." }
                }
            }
        }
    } else {
        Write-Host "$distro is not running."
    }

    # Do not kill unrelated processes just because they occupy a known port.
    $listeners = @(Get-NetTCPConnection -LocalPort @(4200,8000,1235,1237,1238,1239) -State Listen -ErrorAction SilentlyContinue)
    if ($listeners.Count -gt 0) {
        $listeners | Select-Object LocalAddress,LocalPort,OwningProcess | Format-Table -AutoSize
        $failed = $true
        Write-Warning 'Some expected service ports are still listening. Check their owners; no unrelated processes were killed.'
    }
    if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
        & nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
    }
    if ($failed) { throw 'Shutdown completed with warnings. Review the messages above.' }
    Write-Host 'Local Agent Studio services stopped. Model memory released by process exit.' -ForegroundColor Green
    if (-not $TerminateWsl -and -not $ShutdownWsl -and $running -contains $distro) {
        Write-Host 'WSL remains running. Use -ShutdownWsl to release VM memory, or -TerminateWsl for Ubuntu-24.04 only.'
    }
} finally {
    Pop-Location
}
