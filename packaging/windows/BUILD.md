# Building the Windows package

Everything below must run **on Windows** (10/11 x64). The repository was developed on macOS; the
Control Panel, the engine host and the supervisor are exercised there with the real API, but no
`.exe` has been produced or run by this work. Treat the first Windows build as the first test.

## Prerequisites
- Python 3.12 x64 on `PATH` (the engine supports 3.10-3.12; the build uses 3.12).
- Inno Setup 6 (`iscc.exe`): `choco install innosetup`.
- Internet for `pip` and the one WinSW download (pinned in `tools.lock.json`).

## Build
```powershell
.\packaging\windows\build-windows.ps1 -TrustOnFirstUse   # first time only; then commit the printed hash
.\packaging\windows\build-windows.ps1                    # reproducible afterwards
```
`build-windows.bat` is a wrapper for cmd.exe. Output in `dist\`:
`Python-API-Server-Setup-x64.exe`, `Python-API-Server-Portable-x64.zip`. The exact package set of the
build is recorded in `build\build-manifest.txt` (also shipped under `resources\`).

## Layout produced
```
PythonAPIServer\
  ControlPanel.exe            panel (PySide6, no ML libraries)
  services\api-engine\        fsa-api.exe + its libraries (updated independently of the panel)
  tools\winsw\WinSW-x64.exe   Windows Service wrapper
  resources\                  docs, build manifest
```
Writable data is **never** beside the binaries (except portable mode): `%ProgramData%\PythonAPIServer\`
holds `config\`, `config\secrets\`, `logs\`, `runtime\`, `data\`, `models\`.

## What is NOT bundled (and why)
| Item | Why | How to provide |
|---|---|---|
| Face model files (YuNet/SFace) | weights are not in Git; commercial licence unverified and gated by `FSA_FACE_MODEL_LICENSE_ACK` | `scripts/provision_face_models.py`, copy to `%ProgramData%\PythonAPIServer\models\face` |
| Speech model (faster-whisper) | ~460 MB | `scripts/provision_stt_model.py` -> `models\speech` |
| Tesseract + language data (OCR) | external engine | place `tesseract.exe` in `tools\tesseract\`, tessdata in `models\ocr\tessdata` (`scripts/provision_ocr_languages.py`) |
| Semantic model for field extraction | optional, licence under review | see README "Kebijakan OCR" |
| NVIDIA driver / CUDA | not bundleable | only if GPU monitoring is wanted (optional) |
| VC++ 2015-2022 x64 runtime | installer checks and explains | https://aka.ms/vs/17/release/vc_redist.x64.exe |

## CI
`.github/workflows/windows-build.yml` runs the same script on `windows-latest`, then
`smoke-frozen.ps1` (frozen engine against the real API) and a silent install/upgrade/uninstall check.
