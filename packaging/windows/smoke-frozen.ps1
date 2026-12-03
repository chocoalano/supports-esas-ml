<# End-to-end check of the FROZEN engine, run on Windows against the real production API (no stand-in):
   boot -> health -> authentication enforced (401 without key, 200 with) -> duplicate refused ->
   graceful stop -> port free. Usage: smoke-frozen.ps1 -Exe <fsa-api.exe> #>
param([Parameter(Mandatory)][string]$Exe, [int]$Port = 18999)
$ErrorActionPreference = "Stop"
$Home_ = Join-Path $env:TEMP ("cp-smoke-" + [guid]::NewGuid()); New-Item -ItemType Directory $Home_ | Out-Null
$env:CP_HOME = $Home_
$cfg = Join-Path $Home_ "config"; New-Item -ItemType Directory "$cfg\secrets" -Force | Out-Null
@{version=1; services=@(@{name="face"; role="face"; port=$Port})} | ConvertTo-Json -Depth 5 | Set-Content "$cfg\services.json" -Encoding utf8
$key = [Convert]::ToBase64String((1..32 | % { Get-Random -Max 256 }) -as [byte[]]).Replace("+","-").Replace("/","_").TrimEnd("=")
Set-Content "$cfg\secrets\face.env" "FSA_API_KEYS=smoke:$key`nFSA_CHALLENGE_SECRET=$key$key" -Encoding ascii
$p = Start-Process $Exe -ArgumentList "run","--service","face" -PassThru -WindowStyle Hidden
function Fail($m) { if (!$p.HasExited) { Stop-Process $p -Force }; throw "SMOKE FAILED: $m" }
$base = "http://127.0.0.1:$Port/api/v1"
$up = $false
foreach ($i in 1..90) { try { if ((Invoke-WebRequest "$base/health" -UseBasicParsing).StatusCode -eq 200) { $up = $true; break } } catch { Start-Sleep 1 } }
if (-not $up) { Fail "no healthy answer within 90 s" }
try { Invoke-WebRequest "$base/liveness/challenge" -Method POST -Body "{}" -ContentType "application/json" -UseBasicParsing; Fail "route answered without a key" }
catch { if ($_.Exception.Response.StatusCode.value__ -ne 401) { Fail "expected 401 without a key, got $($_.Exception.Response.StatusCode)" } }
$r = Invoke-WebRequest "$base/liveness/challenge" -Method POST -Body "{}" -ContentType "application/json" -Headers @{ "X-API-Key" = $key } -UseBasicParsing
if ($r.StatusCode -ne 200) { Fail "authenticated call failed" }
$dup = Start-Process $Exe -ArgumentList "run","--service","face" -PassThru -WindowStyle Hidden -Wait
if ($dup.ExitCode -ne 3) { Fail "second instance was not refused (exit $($dup.ExitCode))" }
& $Exe stop --service face --timeout 30
Start-Sleep 2
if (-not $p.HasExited) { Fail "engine did not stop gracefully" }
if (Test-NetConnection 127.0.0.1 -Port $Port -InformationLevel Quiet -WarningAction SilentlyContinue) { Fail "port still open" }
$leak = Select-String -Path (Join-Path $Home_ "logs\face\*") -Pattern $key -SimpleMatch -ErrorAction SilentlyContinue
if ($leak) { Fail "API key found in logs" }
Write-Host "SMOKE PASSED: frozen engine boots, enforces auth, refuses duplicates, stops gracefully, logs clean"
