# One-time setup: creates the flexContour virtual environment OUTSIDE OneDrive
# (a venv inside a synced folder would upload thousands of files).
$venv = Join-Path $env:USERPROFILE ".venvs\flexcontour"
if (-not (Test-Path "$venv\Scripts\python.exe")) { py -3 -m venv $venv }
& "$venv\Scripts\python.exe" -m pip install --upgrade pip
& "$venv\Scripts\python.exe" -m pip install -r (Join-Path $PSScriptRoot "requirements.txt")
Write-Host "Done. Start the app with .\run.ps1"
