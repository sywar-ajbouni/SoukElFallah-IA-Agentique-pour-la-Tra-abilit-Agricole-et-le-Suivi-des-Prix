# Usage (PowerShell, from this folder):  .\make_submission.ps1 -Name "BIS1_G3_DS2_Track8"
# Builds ..\<Name>.zip WITHOUT .env (secrets), __pycache__, .git, virtualenvs, sqlite files.
param([string]$Name = "Section_GroupNumber_DS2_Track8")
$src = $PSScriptRoot
$tmp = Join-Path $env:TEMP "submission_$Name"
if (Test-Path $tmp) { Remove-Item $tmp -Recurse -Force }
robocopy $src "$tmp\$Name" /E /XD __pycache__ .git .venv venv env /XF .env db.sqlite3 "*.pyc" make_submission.ps1 | Out-Null
Compress-Archive -Path "$tmp\$Name" -DestinationPath (Join-Path (Split-Path $src -Parent) "$Name.zip") -Force
Write-Host "OK -> $(Join-Path (Split-Path $src -Parent) "$Name.zip")"
