"""One stylesheet for the whole panel: neutral surfaces, one accent, status colours that match
the panel's contract (green healthy, amber starting, red error, grey stopped, blue restarting)."""

from __future__ import annotations

from controlpanel.supervisor import Status

STATUS_COLOR = {
    Status.RUNNING: "#2e9e5b",
    Status.STARTING: "#d9a400",
    Status.UNHEALTHY: "#d64545",
    Status.ERROR: "#d64545",
    Status.STOPPED: "#8a919c",
    Status.RESTARTING: "#3b82f6",
    Status.STOPPING: "#d9a400",
}
STATUS_LABEL = {
    Status.RUNNING: "Running",
    Status.STARTING: "Starting",
    Status.UNHEALTHY: "Unhealthy",
    Status.ERROR: "Error",
    Status.STOPPED: "Stopped",
    Status.RESTARTING: "Restarting",
    Status.STOPPING: "Stopping",
}

STYLE = """
* { font-family: "Segoe UI", "Inter", sans-serif; font-size: 13px; }
QMainWindow, QWidget#page { background: #f5f6f8; }
QTabWidget::pane { border: 0; }
QTabBar::tab { padding: 9px 18px; margin-right: 2px; color: #4b5563; background: transparent;
               border-bottom: 2px solid transparent; }
QTabBar::tab:selected { color: #111827; border-bottom: 2px solid #2563eb; font-weight: 600; }
QPushButton { background: #ffffff; border: 1px solid #d5d9e0; border-radius: 6px; padding: 6px 12px; }
QPushButton:hover { background: #eef1f6; }
QPushButton:disabled { color: #9aa1ad; background: #f0f1f4; }
QPushButton#primary { background: #2563eb; color: white; border: 1px solid #2563eb; }
QPushButton#primary:hover { background: #1d4fd0; }
QPushButton#danger { color: #b42318; }
QTableWidget { background: white; border: 1px solid #e1e4ea; border-radius: 8px;
               gridline-color: #eef0f4; selection-background-color: #e6efff;
               selection-color: #111827; }
QHeaderView::section { background: #f0f2f6; padding: 7px; border: 0; font-weight: 600;
                       color: #374151; }
QPlainTextEdit, QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox { background: white;
    border: 1px solid #d5d9e0; border-radius: 6px; padding: 5px; }
QPlainTextEdit#log { font-family: "Cascadia Mono", "Consolas", monospace; font-size: 12px;
                     background: #0f1720; color: #d7e0ea; border-radius: 8px; }
QGroupBox { border: 1px solid #e1e4ea; border-radius: 8px; margin-top: 14px; padding: 12px;
            background: white; }
QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 6px; font-weight: 600; }
QProgressBar { border: 0; background: #e6e9ef; border-radius: 4px; height: 8px; text-align: center; }
QProgressBar::chunk { background: #2563eb; border-radius: 4px; }
QLabel#banner { background: #fff4e5; border: 1px solid #f5c26b; border-radius: 6px; padding: 8px; }
QStatusBar { background: #ffffff; border-top: 1px solid #e1e4ea; }
"""
