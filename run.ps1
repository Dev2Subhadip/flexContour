# Starts flexContour on http://localhost:8501 (local only, no telemetry).
$py = Join-Path $env:USERPROFILE ".venvs\flexcontour\Scripts\python.exe"
if (-not (Test-Path $py)) { Write-Error "Run .\setup.ps1 first."; exit 1 }
& $py -m streamlit run (Join-Path $PSScriptRoot "app.py") --server.address localhost --browser.gatherUsageStats false @args
