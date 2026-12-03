<#
 Builds, on Windows only:  dist\Python-API-Server-Setup-x64.exe  and  dist\Python-API-Server-Portable-x64.zip
 Prerequisites: Windows 10/11 x64, Python 3.12 x64 on PATH, Inno Setup 6 (iscc.exe). See BUILD.md.
 Nothing here is verified by building on macOS/Linux: run it on a Windows machine or the CI runner.
#>
param([switch]$TrustOnFirstUse, [switch]$SkipInstaller, [string]$Python = "python")
$ErrorActionPreference = "Stop"
$Root = (Resolve-Path "$PSScriptRoot\..\..").Path
Set-Location $Root
$Version = (Get-Content "$Root\VERSION" -Raw).Trim()
$Dist = "$Root\dist"; $Stage = "$Root\build\stage\PythonAPIServer"
if ($env:OS -ne "Windows_NT") { throw "This script builds Windows executables and must run on Windows." }

Remove-Item -Recurse -Force "$Root\build", $Dist -ErrorAction SilentlyContinue
& $Python -m venv "$Root\build\venv"; $Py = "$Root\build\venv\Scripts\python.exe"
& $Py -m pip install --upgrade pip
& $Py -m pip install -r requirements.txt -r requirements-test.txt -r packaging\windows\requirements-build.txt
if ($LASTEXITCODE) { throw "dependency installation failed" }
& $Py -m pip freeze | Out-File -Encoding ascii "$Root\build\build-manifest.txt"

Write-Host "== tests before packaging"
& $Py -m pytest tests_controlpanel -o addopts="" -m "not integration" -p no:cacheprovider
if ($LASTEXITCODE) { throw "control panel unit tests failed" }

Write-Host "== engine (fsa-api.exe) and panel (ControlPanel.exe)"
& $Py -m PyInstaller --noconfirm --distpath "$Dist\parts" --workpath "$Root\build\pi-engine" packaging\windows\engine.spec
if ($LASTEXITCODE) { throw "engine build failed" }
& $Py -m PyInstaller --noconfirm --distpath "$Dist\parts" --workpath "$Root\build\pi-panel" packaging\windows\controlpanel.spec
if ($LASTEXITCODE) { throw "panel build failed" }

Write-Host "== WinSW (pinned)"
$lock = Get-Content packaging\windows\tools.lock.json -Raw | ConvertFrom-Json
New-Item -ItemType Directory -Force "$Root\build\winsw" | Out-Null
$winsw = "$Root\build\winsw\WinSW-x64.exe"
Invoke-WebRequest -Uri $lock.winsw.url -OutFile $winsw
$hash = (Get-FileHash $winsw -Algorithm SHA256).Hash.ToLower()
if ($lock.winsw.sha256) { if ($hash -ne $lock.winsw.sha256) { throw "WinSW hash mismatch: $hash" } }
elseif ($TrustOnFirstUse) { Write-Warning "WinSW sha256 = $hash  (verify against the release page, then commit to tools.lock.json)" }
else { throw "tools.lock.json has no WinSW hash. Re-run with -TrustOnFirstUse and commit the printed hash." }

Write-Host "== stage"
New-Item -ItemType Directory -Force "$Stage\services", "$Stage\tools\winsw", "$Stage\resources" | Out-Null
Copy-Item "$Dist\parts\controlpanel\*" $Stage -Recurse
Rename-Item "$Stage\ControlPanel.exe" "ControlPanel.exe" -ErrorAction SilentlyContinue
Copy-Item "$Dist\parts\api-engine" "$Stage\services\api-engine" -Recurse
Copy-Item $winsw "$Stage\tools\winsw\WinSW-x64.exe"
Copy-Item README.md, VERSION, packaging\windows\BUILD.md, packaging\windows\OPERATIONS.md "$Stage\resources" -ErrorAction SilentlyContinue
Copy-Item "$Root\build\build-manifest.txt" "$Stage\resources\build-manifest.txt"

Write-Host "== smoke test of the frozen engine (no source tree, no venv on PATH)"
$env:CP_HOME = "$Root\build\smoke-home"; $env:CP_APP_DIR = $Stage
$ver = & "$Stage\services\api-engine\fsa-api.exe" version
if ($LASTEXITCODE) { throw "frozen engine does not start" }
Write-Host $ver
Remove-Item Env:CP_HOME, Env:CP_APP_DIR

Write-Host "== portable zip"
$portable = "$Root\build\portable\PythonAPIServer"
New-Item -ItemType Directory -Force $portable | Out-Null
Copy-Item "$Stage\*" $portable -Recurse
Set-Content "$portable\portable.flag" "portable"   # data goes beside the exe (data-home\)
New-Item -ItemType Directory -Force $Dist | Out-Null
Compress-Archive -Path $portable -DestinationPath "$Dist\Python-API-Server-Portable-x64.zip" -Force

if (-not $SkipInstaller) {
  Write-Host "== installer"
  $iscc = (Get-Command iscc.exe -ErrorAction SilentlyContinue).Source
  if (-not $iscc) { $iscc = "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe" }
  & $iscc "/DAppVersion=$Version" "/DStageDir=$Stage" "/O$Dist" packaging\windows\installer.iss
  if ($LASTEXITCODE) { throw "installer build failed" }
}
Get-ChildItem $Dist -File | Format-Table Name, Length
