from __future__ import annotations

import os
import sys
import xml.etree.ElementTree as ET

import pytest

from controlpanel import config, launch, winsvc


def test_winsw_definition_is_well_formed_has_no_secrets_and_no_shell(monkeypatch):
    monkeypatch.setenv(
        "CP_ENGINE_EXE", r"C:\Program Files\PythonAPIServer\services\api-engine\fsa-api.exe"
    )
    from controlpanel import secrets_store

    key = secrets_store.add_api_key("ocr", "x")
    spec = config.default_specs()[2]
    spec.auto_start = True
    xml = winsvc.render_xml(spec)
    root = ET.fromstring(xml.split("\n", 1)[1])  # skip the XML declaration line
    assert root.findtext("id") == "PythonAPIServer-ocr"
    assert root.findtext("arguments") == "run --service ocr"
    assert root.findtext("startmode") == "Automatic"
    assert any(
        e.get("name") == "CP_MODE" and e.get("value") == "windows-service" for e in root.iter("env")
    )
    assert key not in xml and "API_KEYS" not in xml  # credentials are read from the restricted file
    assert winsvc.MARKER in xml


def test_service_mode_needs_the_packaged_engine(monkeypatch):
    monkeypatch.delenv("CP_ENGINE_EXE", raising=False)
    with pytest.raises(RuntimeError):
        winsvc.render_xml(config.default_specs()[0])


@pytest.mark.skipif(sys.platform == "win32", reason="asserts the non-Windows refusal")
def test_windows_service_operations_refuse_off_windows(monkeypatch):
    assert winsvc.query("face").state == "unsupported"
    with pytest.raises(winsvc.WinServiceError):
        winsvc.control("face", "start")  # not installed by us -> refused before anything is run


def test_ocr_on_windows_uses_in_process_pdf(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    env = launch.build_env(config.default_specs()[2], base={})
    assert env["FSA_OCR_PDF_ISOLATION"] == "off"


def test_gui_builds_and_renders_headless(tmp_path):
    pytest.importorskip("PySide6")
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PySide6.QtWidgets import QApplication

    from controlpanel.gui.app import make_icon
    from controlpanel.gui.main_window import MainWindow
    from controlpanel.gui.theme import STYLE
    from controlpanel.supervisor import Supervisor

    app = QApplication.instance() or QApplication([])
    app.setStyleSheet(STYLE)
    sup = Supervisor(config.load())
    window = MainWindow(sup, make_icon())
    window.show()
    for tab in ("Services", "Logs", "Monitor", "API", "Settings"):
        window.show_tab(tab)
        window._tick()
        app.processEvents()
    assert window.services.table.rowCount() == 3
    assert window.services.table.item(0, 1).text().endswith("Stopped")
    # invalid input from the form is refused and the file on disk is untouched
    before = config.config_path().read_text()
    window.settings.f_host.setText("bad host!")
    window.settings.save.__func__  # exists
    from PySide6.QtWidgets import QMessageBox

    QMessageBox.warning = staticmethod(lambda *a, **k: None)  # no modal dialog in a test
    window.settings.save()
    assert config.config_path().read_text() == before
    window._quitting = True
    sup.shutdown()
