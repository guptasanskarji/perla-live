# Perla one-command global installer for Windows 10 / 11 (PowerShell).
#
# Usage:
#   .\install.ps1            # Install .venv, register global PATH shims, and run setup wizard
#   .\install.ps1 -NoWizard  # Non-interactive install (skips interactive setup wizard)

[CmdletBinding()]
param(
    [switch]$NoWizard
)

$ErrorActionPreference = "Stop"

$RepoDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $RepoDir

function Find-CompatiblePython {
    $candidates = @(
        @{ Exe = "py";      Args = @("-3.12") },
        @{ Exe = "py";      Args = @("-3.13") },
        @{ Exe = "py";      Args = @("-3.11") },
        @{ Exe = "py";      Args = @("-3.10") },
        @{ Exe = "python";  Args = @() },
        @{ Exe = "python3"; Args = @() }
    )

    foreach ($cand in $candidates) {
        $cmd = Get-Command $cand.Exe -ErrorAction SilentlyContinue
        if (-not $cmd) {
            continue
        }
        try {
            $checkArgs = @($cand.Args) + @("-c", "import sys; raise SystemExit(0 if (3, 10) <= sys.version_info[:2] < (3, 14) else 1)")
            & $cand.Exe @checkArgs *> $null
            if ($LASTEXITCODE -eq 0) {
                return $cand
            }
        } catch {
            continue
        }
    }
    return $null
}

Write-Host "==> Perla Global Installer (Windows 10 / 11)"

$py = Find-CompatiblePython
if (-not $py) {
    Write-Error "Python 3.10-3.13 is required. Install Python 3.12 (e.g. 'winget install Python.Python.3.12') and re-run .\install.ps1."
    exit 1
}

$verArgs = @($py.Args) + @("-c", "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')")
$pyVer = (& $py.Exe @verArgs).Trim()
Write-Host "==> Using Python $pyVer ($($py.Exe) $($py.Args -join ' '))"

$venvPython = Join-Path $RepoDir ".venv\Scripts\python.exe"
$venvSetup  = Join-Path $RepoDir ".venv\Scripts\perla-setup.exe"

$recreateVenv = $false
if (-not (Test-Path -LiteralPath $venvPython)) {
    $recreateVenv = $true
} else {
    $venvOk = $false
    try {
        & $venvPython -c "import sys; sys.exit(0 if (3, 10) <= sys.version_info[:2] < (3, 14) else 1)" *> $null
        if ($LASTEXITCODE -eq 0) {
            $venvOk = $true
        }
    } catch {
        $venvOk = $false
    }
    if (-not $venvOk) {
        Write-Host "==> Existing .venv Python is incompatible or broken (requires Python 3.10-3.13); recreating .venv..."
        $venvDir = Join-Path $RepoDir ".venv"
        if (Test-Path -LiteralPath $venvDir) {
            Remove-Item -LiteralPath $venvDir -Recurse -Force
        }
        $recreateVenv = $true
    } else {
        Write-Host "==> Reusing existing virtual environment (.venv)"
    }
}

if ($recreateVenv) {
    Write-Host "==> Creating virtual environment (.venv)..."
    $venvArgs = @($py.Args) + @("-m", "venv", ".venv")
    & $py.Exe @venvArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to create .venv (exit code $LASTEXITCODE)"
    }
}

Write-Host "==> Installing Perla dependencies into .venv..."
& $venvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) {
    throw "pip upgrade failed (exit code $LASTEXITCODE)"
}

& $venvPython -m pip install -e .
if ($LASTEXITCODE -ne 0) {
    throw "pip install -e . failed (exit code $LASTEXITCODE)"
}

Write-Host "==> Registering global CLI shims in %LOCALAPPDATA%\Perla\bin and User PATH..."
& $venvSetup --install-global
if ($LASTEXITCODE -ne 0) {
    throw "perla-setup --install-global failed (exit code $LASTEXITCODE)"
}

$globalBin = Join-Path $env:LOCALAPPDATA "Perla\bin"
if ((($env:Path -split ';') | Where-Object { $_ -ieq $globalBin }).Count -eq 0) {
    $env:Path = "$globalBin;$env:Path"
}

if (-not $NoWizard) {
    Write-Host "==> Launching 60-second Perla setup wizard..."
    & $venvSetup --no-global
    if ($LASTEXITCODE -ne 0) {
        throw "perla-setup failed (exit code $LASTEXITCODE)"
    }
} else {
    Write-Host "==> Skipped setup wizard (-NoWizard). Run 'perla-setup' anytime to configure Perla."
}

Write-Host ""
Write-Host "==> Done! Open a new PowerShell/Terminal window and run:"
Write-Host "    perla-live"
Write-Host "    (works globally from ANY folder!)"
