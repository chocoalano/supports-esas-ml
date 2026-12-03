# PyInstaller spec for the API engine host (fsa-api.exe), one-directory.
# Heavy ML packages stay out of the panel; they live only here.
from PyInstaller.utils.hooks import collect_all, collect_submodules

datas, binaries, hiddenimports = [], [], []
for pkg in ("onnxruntime", "cv2", "av", "faster_whisper", "ctranslate2", "edge_tts", "pypdfium2",
            "tokenizers", "uvicorn", "pydantic", "pydantic_settings", "multipart", "anyio"):
    try:
        d, b, h = collect_all(pkg)
    except Exception as exc:  # a package not installed in this build environment
        print(f"engine.spec: skipping {pkg}: {exc}")
        continue
    datas += d; binaries += b; hiddenimports += h

# `app.main:app` is imported by string at run time, so PyInstaller cannot see these.
hiddenimports += collect_submodules("app") + collect_submodules("controlpanel")
hiddenimports += ["uvicorn.logging", "uvicorn.loops.auto", "uvicorn.protocols.http.auto",
                  "uvicorn.protocols.websockets.auto", "uvicorn.lifespan.on", "h11"]
datas += [("../../static", "static")]  # the demo page the face runtime serves

a = Analysis(["../../controlpanel/api_host.py"], pathex=["../.."], binaries=binaries,
             datas=datas, hiddenimports=hiddenimports,
             excludes=["PySide6", "tkinter", "pytest", "ruff"], noarchive=False)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="fsa-api", console=True, upx=False)
coll = COLLECT(exe, a.binaries, a.datas, name="api-engine", upx=False)
