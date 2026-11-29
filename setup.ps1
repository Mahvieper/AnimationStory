<#
.SYNOPSIS
    Install and prepare the local cartoon story pipeline.

.DESCRIPTION
    Creates the virtual environment, installs Python dependencies, downloads
    Rhubarb and the Kokoro voice bank if missing, fetches OFL fonts, and
    generates the starter art pack.

    Re-running is safe: existing pieces are reused.

.EXAMPLE
    .\setup.ps1
    .\setup.ps1 -Check
    .\setup.ps1 -ForceAssets
#>
[CmdletBinding()]
param(
    [switch]$Check,
    [switch]$SkipAssets,
    [switch]$ForceAssets
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

$py = Join-Path $root '.venv\Scripts\python.exe'
if (-not (Test-Path $py)) { $py = 'python' }

$bootstrapArgs = @()
if ($Check) { $bootstrapArgs += '--check' }
if ($SkipAssets) { $bootstrapArgs += '--skip-assets' }
if ($ForceAssets) { $bootstrapArgs += '--force-assets' }

Write-Host ''
Write-Host '  Cartoon Story Pipeline - setup' -ForegroundColor Cyan
Write-Host '  -------------------------------' -ForegroundColor DarkGray
Write-Host "  root: $root"
Write-Host ''

& $py (Join-Path $root 'bootstrap.py') @bootstrapArgs
$code = $LASTEXITCODE

if ($code -ne 0) {
    Write-Host ''
    Write-Host "Setup failed with exit code $code." -ForegroundColor Red
    exit $code
}

if (-not $Check) {
    Write-Host ''
    Write-Host 'Setup complete.' -ForegroundColor Green
    Write-Host ''
    Write-Host '  Preview the art pack:'
    Write-Host '    .\.venv\Scripts\python.exe scripts\preview_assets.py'
    Write-Host ''
    Write-Host '  Render a story:'
    Write-Host '    .\.venv\Scripts\python.exe main.py --idea "A clever farmer outsmarts a greedy merchant" --lang en'
    Write-Host ''
}
exit 0
