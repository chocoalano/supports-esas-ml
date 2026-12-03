# PyInstaller spec for ControlPanel.exe (windowed, one-directory). No ML libraries: the panel is
# updated independently of the engine and stays small.
a = Analysis(["../../controlpanel/__main__.py"], pathex=["../.."],
             hiddenimports=["controlpanel.gui.app", "controlpanel.gui.main_window", "psutil", "pynvml"],
             excludes=["cv2", "onnxruntime", "numpy", "av", "faster_whisper", "ctranslate2",
                       "fastapi", "uvicorn", "tkinter", "pytest"])
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="ControlPanel", console=False, upx=False,
          uac_admin=False)  # never the whole panel as administrator
coll = COLLECT(exe, a.binaries, a.datas, name="controlpanel", upx=False)
