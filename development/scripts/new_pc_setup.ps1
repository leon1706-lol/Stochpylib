<#
.SYNOPSIS
  Sets up a Windows machine for Stochpylib development.

.DESCRIPTION
  -Check (default) only reports. -InstallTools installs missing tools with winget.
  -Project clones the repo (from a git bundle or GitHub), builds .venv and installs the
  package. Every step is idempotent. GPU drivers are never installed by this script.

.EXAMPLE
  powershell -File development\scripts\new_pc_setup.ps1 -Check
  powershell -File development\scripts\new_pc_setup.ps1 -InstallTools
  powershell -File development\scripts\new_pc_setup.ps1 -Project -RepoPath C:\dev\Stochpylib -FromBundle D:\spl-transfer\repo.bundle -Gpu
#>
[CmdletBinding()]
param(
    [switch]$Check,
    [switch]$InstallTools,
    [switch]$Project,
    [string]$RepoPath,
    [string]$PythonVersion = "3.14",
    [string]$FromBundle,
    [string]$Remote = "leon1706-lol/Stochpylib",
    [switch]$Gpu,
    [switch]$Optional
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

if (-not ($InstallTools -or $Project)) { $Check = $true }

function Invoke-Checked {
    param([string]$Exe, [string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Exe $($Arguments -join ' ') failed (exit $LASTEXITCODE)" }
}

function Test-Command { param([string]$Name) [bool](Get-Command $Name -ErrorAction SilentlyContinue) }

function Write-Row {
    param([string]$Status, [string]$Name, [string]$Detail)
    Write-Host ("[{0,-4}] {1,-22} {2}" -f $Status, $Name, $Detail)
}

$Tools = @(
    @{ Name = "git";      Command = "git";    WingetId = "Git.Git" },
    @{ Name = "gh";       Command = "gh";     WingetId = "GitHub.cli" },
    @{ Name = "python";   Command = "py";     WingetId = "Python.Python.$PythonVersion" },
    @{ Name = "obsidian"; Command = "obsidian"; WingetId = "Obsidian.Obsidian"; Soft = $true }
)

function Get-NvidiaDriver {
    if (-not (Test-Command "nvidia-smi")) { return $null }
    $out = & nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>$null
    if ($LASTEXITCODE -ne 0 -or -not $out) { return $null }
    return ($out | Select-Object -First 1).Trim()
}

function Invoke-Check {
    $missing = 0
    foreach ($tool in $Tools) {
        if (Test-Command $tool.Command) { Write-Row "ok" $tool.Name "found" }
        elseif ($tool.ContainsKey("Soft")) { Write-Row "info" $tool.Name "not found (optional, used for the vault)" }
        else { Write-Row "MISS" $tool.Name "winget install --id $($tool.WingetId)"; $missing++ }
    }
    if (Test-Command "py") {
        & py "-$PythonVersion" --version 2>$null | Out-Null
        if ($LASTEXITCODE -eq 0) { Write-Row "ok" "python $PythonVersion" "available through the launcher" }
        else { Write-Row "MISS" "python $PythonVersion" "winget install --id Python.Python.$PythonVersion"; $missing++ }
    }
    $driver = Get-NvidiaDriver
    if ($null -eq $driver) { Write-Row "info" "nvidia driver" "no GPU found (CPU paths only)" }
    else {
        $major = [int]($driver.Split(".")[0])
        if ($major -ge 580) { Write-Row "ok" "nvidia driver" "R$driver (CUDA 13 CuPy wheels work)" }
        else { Write-Row "WARN" "nvidia driver" "R$driver is older than R580: update it from nvidia.com (this script never installs drivers)" }
    }
    $plan = (powercfg /getactivescheme 2>$null)
    if ($plan) { Write-Row "info" "power plan" ($plan -replace "^.*:\s*", "") }
    if ($missing -gt 0) { Write-Host "$missing item(s) missing: run with -InstallTools"; return }
    Write-Host "all required tools found"
}

function Install-Tools {
    if (-not (Test-Command "winget")) { throw "winget is not available: install App Installer from the Microsoft Store" }
    foreach ($tool in $Tools) {
        if (Test-Command $tool.Command) { Write-Row "ok" $tool.Name "already installed"; continue }
        Write-Row "run" $tool.Name "winget install --id $($tool.WingetId)"
        Invoke-Checked "winget" @("install", "--id", $tool.WingetId, "--exact", "--source", "winget")
    }
    Write-Host "open a new terminal so PATH picks up the new tools, then run -Check again"
}

function Install-Project {
    if (-not $RepoPath) { throw "-Project needs -RepoPath <folder to clone into>" }
    if (-not (Test-Path (Join-Path $RepoPath ".git"))) {
        if ($FromBundle) {
            if (-not (Test-Path $FromBundle)) { throw "bundle not found: $FromBundle" }
            Invoke-Checked "git" @("clone", $FromBundle, $RepoPath)
            Invoke-Checked "git" @("-C", $RepoPath, "remote", "set-url", "origin", "https://github.com/$Remote.git")
        }
        else {
            Invoke-Checked "gh" @("repo", "clone", $Remote, $RepoPath)
        }
    }
    else { Write-Row "ok" "repo" "$RepoPath already cloned" }

    $venv = Join-Path $RepoPath ".venv"
    $python = Join-Path $venv "Scripts\python.exe"
    if (-not (Test-Path $python)) { Invoke-Checked "py" @("-$PythonVersion", "-m", "venv", $venv) }
    Invoke-Checked $python @("-m", "pip", "install", "--upgrade", "pip")
    $extras = "dev"
    if ($Gpu) { $extras = "dev,gpu-cuda13,numba" }
    Invoke-Checked $python @("-m", "pip", "install", "-e", "$RepoPath[$extras]", "lifelines")
    if ($Optional) {
        Invoke-Checked $python @("-m", "pip", "install", "pandas", "jax", "matplotlib")
        Write-Host "torch is not installed here: pick the CPU or CUDA index yourself (pytorch.org) and pip install torch"
    }
    $spl = Join-Path $venv "Scripts\spl.exe"
    Invoke-Checked $spl @("--version")
    Invoke-Checked $spl @("hardware", "show")
    Write-Host ""
    Write-Host "next steps:"
    Write-Host "  spl migrate import <spl-transfer folder or zip> --repo $RepoPath"
    Write-Host "  spl migrate verify <spl-transfer folder or zip> --repo $RepoPath"
    Write-Host "  spl hardware verify"
    Write-Host "  spl bench --matrix --save"
    Write-Host "  spl hardware profile --set workstation"
    Write-Host "  python development\scripts\run_tests.py --workers auto"
}

if ($Check) { Invoke-Check }
if ($InstallTools) { Install-Tools }
if ($Project) { Install-Project }
