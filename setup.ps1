param(
  [switch]$InstallPlugin,
  [switch]$OpenDashboard
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$PluginId = "roshi-audio-sentiment-mcp"
$PluginsDir = Join-Path $env:USERPROFILE ".gemini\config\plugins\$PluginId"

Write-Host "Bootstrapping $PluginId isolated virtual environment..." -ForegroundColor Cyan
python (Join-Path $RepoRoot "bootstrap_mcp.py") --cli doctor | Out-Null

if ($InstallPlugin) {
  Write-Host "Installing Antigravity plugin bundle to $PluginsDir ..." -ForegroundColor Cyan
  New-Item -ItemType Directory -Force -Path $PluginsDir | Out-Null
  robocopy $RepoRoot $PluginsDir /E /XD .git .venv venv .pytest_cache __pycache__ roshi_audio_sentiment_mcp.egg-info /XF *.pyc *.db /NFL /NDL /NJH /NJS | Out-Null
  Write-Host "Installed plugin bundle cleanly at $PluginsDir" -ForegroundColor Green
}

if ($OpenDashboard) {
  python (Join-Path $RepoRoot "bootstrap_mcp.py") --cli hosting open-dashboard
}

Write-Host "Done! Canonical Studio URL: https://roshi.audio-sentiment.local/" -ForegroundColor Green
