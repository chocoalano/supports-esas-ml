from __future__ import annotations

import sys

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QApplication, QMessageBox

from controlpanel import APP_NAME, config, paths, procs
from controlpanel.supervisor import Supervisor

from .main_window import MainWindow
from .theme import STYLE


def make_icon() -> QIcon:
    pix = QPixmap(64, 64)
    pix.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pix)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setBrush(QColor("#2563eb"))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.drawRoundedRect(4, 4, 56, 56, 14, 14)
    painter.setBrush(QColor("white"))
    for y in (18, 30, 42):
        painter.drawRoundedRect(16, y, 32, 7, 3, 3)
    painter.end()
    return QIcon(pix)


def headless(argv: list[str]) -> int | None:
    """Commands the installer runs (elevated, no window). Returns None for a normal GUI start."""
    from controlpanel import __version__, winsvc

    if "--version" in argv:
        print(__version__)
        return 0
    if "--install-services" in argv or "--uninstall-services" in argv:
        paths.ensure_tree()
        failed = 0
        for spec in config.load():
            try:
                if "--install-services" in argv:
                    winsvc.install(spec)
                else:
                    winsvc.uninstall(spec.name)  # only services this panel installed
            except winsvc.WinServiceError as exc:
                print(f"{spec.name}: {exc}", file=sys.stderr)
                failed += 1
        return 1 if failed else 0
    return None


def main() -> int:
    if (code := headless(sys.argv[1:])) is not None:
        return code
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setStyleSheet(STYLE)
    app.setWindowIcon(make_icon())
    app.setQuitOnLastWindowClosed(False)  # closing the window minimises to the tray
    paths.ensure_tree()
    try:
        specs = config.load()
    except config.ConfigError as exc:
        QMessageBox.critical(
            None,
            APP_NAME,
            "services.json is invalid and was not applied:\n\n- " + "\n- ".join(exc.problems),
        )
        return 2
    # One panel per data directory: two panels would race to supervise the same services.
    panel_lock = procs.InstanceLock("_panel")
    if not panel_lock.acquire():
        QMessageBox.information(None, APP_NAME, "The control panel is already running.")
        return 0
    supervisor = Supervisor(specs)
    window = MainWindow(supervisor, make_icon())
    supervisor.start_monitoring()
    supervisor.start_auto()
    if "--minimized" not in sys.argv:
        window.show()
    code = app.exec()
    supervisor.shutdown()
    panel_lock.release()
    return code
