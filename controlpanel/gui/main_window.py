from __future__ import annotations

import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PySide6.QtCore import QObject, QTimer, QUrl, Signal
from PySide6.QtGui import QAction, QColor, QDesktopServices, QGuiApplication, QIcon
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSystemTrayIcon,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)  # fmt: skip

from controlpanel import (
    APP_NAME,
    __version__,
    config,
    logs,
    monitor,
    netcheck,
    paths,
    secrets_store,
    winsvc,
)
from controlpanel.supervisor import Status, Supervisor

from .theme import STATUS_COLOR, STATUS_LABEL

COLUMNS = [
    "Service",
    "Status",
    "Health",
    "PID",
    "Host",
    "Port",
    "Uptime",
    "CPU",
    "Memory",
    "Actions",
]


def open_path(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True) if not path.suffix else None
    QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))


class _Result(QObject):
    done = Signal(str)  # text for the API tab


class ServicesTab(QWidget):
    def __init__(self, sup: Supervisor, window: MainWindow) -> None:
        super().__init__()
        self.sup, self.window = sup, window
        layout = QVBoxLayout(self)
        bar = QHBoxLayout()
        for text, fn, name in (
            ("Start All", sup.start_all, "primary"),
            ("Stop All", sup.stop_all, ""),
            ("Restart All", sup.restart_all, ""),
        ):
            button = QPushButton(text)
            button.setObjectName(name)
            button.clicked.connect(lambda _=False, f=fn: f())
            bar.addWidget(button)
        bar.addStretch(1)
        self.auto_btn = QPushButton("Toggle Auto Start")
        self.auto_btn.clicked.connect(self.toggle_auto)
        for text, fn in (
            ("Open API Docs", self.open_docs),
            ("Service Config", lambda: window.show_tab("Settings")),
            ("Log Folder", lambda: open_path(paths.logs_dir())),
            ("Test Connection", self.test_connection),
        ):
            b = QPushButton(text)
            b.clicked.connect(lambda _=False, f=fn: f())
            bar.addWidget(b)
        bar.insertWidget(3, self.auto_btn)
        layout.addLayout(bar)
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        self.table.horizontalHeader().setStretchLastSection(False)
        self.table.setShowGrid(False)
        layout.addWidget(self.table)
        self.note = QLabel("")
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        self._rows: list[str] = []

    def selected(self) -> str | None:
        row = self.table.currentRow()
        return self._rows[row] if 0 <= row < len(self._rows) else None

    def _ensure_rows(self, names: list[str]) -> None:
        if names == self._rows:
            return
        self._rows = names
        self.table.setRowCount(len(names))
        for row, name in enumerate(names):
            for col in range(len(COLUMNS) - 1):
                self.table.setItem(row, col, QTableWidgetItem(""))
            holder = QWidget()
            lay = QHBoxLayout(holder)
            lay.setContentsMargins(4, 2, 4, 2)
            for text, fn in (
                ("Start", self.sup.start),
                ("Stop", self.sup.stop),
                ("Restart", self.sup.restart),
            ):
                b = QPushButton(text)
                b.clicked.connect(lambda _=False, f=fn, n=name: f(n))
                lay.addWidget(b)
            self.table.setCellWidget(row, len(COLUMNS) - 1, holder)
            self.table.setRowHeight(row, 42)
        for col, width in enumerate((250, 120, 120, 70, 100, 60, 90, 70, 90, 240)):
            self.table.setColumnWidth(col, width)

    def refresh(self) -> None:
        states = self.sup.snapshot()
        self._ensure_rows([s.spec.name for s in states])
        for row, st in enumerate(states):
            spec = st.spec
            if st.health_ok is None:
                health = "-"
            else:
                health = (
                    f"OK  {st.health_ms:.0f} ms" if st.health_ok else f"FAIL  {st.health_detail}"
                )
            mode = f" ({st.mode})" if st.mode and st.mode != "manual" else ""
            values = [
                spec.title + ("  ⟳ auto" if spec.auto_start else ""),
                "● " + STATUS_LABEL[st.status] + mode,
                health,
                str(st.pid or "-"),
                spec.host,
                str(spec.port),
                monitor.human_duration(st.process.uptime) if st.pid else "-",
                f"{st.process.cpu_percent:.1f}%" if st.pid else "-",
                monitor.human_bytes(st.process.rss) if st.pid else "-",
            ]
            for col, text in enumerate(values):
                item = self.table.item(row, col)
                if item.text() != text:
                    item.setText(text)
            self.table.item(row, 1).setForeground(QColor(STATUS_COLOR[st.status]))
            self.table.item(row, 1).setToolTip(st.last_error)
        errors = [f"{s.spec.title}: {s.last_error}" for s in states if s.last_error]
        self.note.setText("\n".join(errors[:3]))
        self.note.setStyleSheet("color:#b42318;" if errors else "")

    def toggle_auto(self) -> None:
        name = self.selected()
        if not name:
            return QMessageBox.information(self, APP_NAME, "Select a service first.")
        self.window.update_spec(name, auto_start=not self.sup.spec(name).auto_start)

    def open_docs(self) -> None:
        if name := self.selected():
            QDesktopServices.openUrl(QUrl(self.sup.spec(name).docs_url()))
        else:
            QMessageBox.information(self, APP_NAME, "Select a service first.")

    def test_connection(self) -> None:
        if name := self.selected():
            self.window.show_tab("API")
            self.window.api.select(name)
            self.window.api.test_connection()
        else:
            QMessageBox.information(self, APP_NAME, "Select a service first.")


class LogsTab(QWidget):
    LIMIT = 5000

    def __init__(self, sup: Supervisor) -> None:
        super().__init__()
        self.sup = sup
        self.tails: dict[tuple[str, str], logs.Tail] = {}
        self.buffer: deque[logs.LogLine] = deque(maxlen=self.LIMIT)
        layout = QVBoxLayout(self)
        bar = QHBoxLayout()
        self.service = QComboBox()
        self.stream = QComboBox()
        self.stream.addItems(["all", *logs.STREAMS])
        self.level = QComboBox()
        self.level.addItems(["ALL", "DEBUG", "INFO", "WARNING", "ERROR"])
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search…")
        self.auto = QCheckBox("Auto scroll")
        self.auto.setChecked(True)
        for label, widget in (
            ("Service", self.service),
            ("Stream", self.stream),
            ("Level", self.level),
        ):
            bar.addWidget(QLabel(label))
            bar.addWidget(widget)
        bar.addWidget(self.search, 1)
        bar.addWidget(self.auto)
        for text, fn in (
            ("Clear", self.clear),
            ("Export", self.export),
            ("Log Folder", lambda: open_path(paths.logs_dir())),
        ):
            b = QPushButton(text)
            b.clicked.connect(lambda _=False, f=fn: f())
            bar.addWidget(b)
        layout.addLayout(bar)
        self.view = QPlainTextEdit()
        self.view.setObjectName("log")
        self.view.setReadOnly(True)
        self.view.setMaximumBlockCount(self.LIMIT)
        layout.addWidget(self.view)
        self.service.addItem("all")
        self.service.addItems(sup.names())
        for combo in (self.service, self.stream, self.level):
            combo.currentIndexChanged.connect(self.rerender)
        self.search.textChanged.connect(self.rerender)
        self._known: set[str] = set()

    def _attach(self) -> None:
        for name in self.sup.names():
            if name in self._known:
                continue
            self._known.add(name)
            if self.service.findText(name) < 0:
                self.service.addItem(name)
            sanitizer = None
            for stream, file in logs.STREAMS.items():
                tail = logs.Tail(name, stream, logs.service_log_dir(name) / file, sanitizer)
                self.tails[(name, stream)] = tail
                for line in tail.read_last(60):
                    self.buffer.append(line)
        self.rerender()

    def _match(self, line: logs.LogLine) -> bool:
        if self.service.currentText() not in ("all", line.service):
            return False
        if self.stream.currentText() not in ("all", line.stream):
            return False
        wanted = self.level.currentText()
        order = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
        if wanted != "ALL" and order.index(line.level) < order.index(wanted):
            return False
        return not self.search.text() or self.search.text().lower() in line.text.lower()

    def _fmt(self, line: logs.LogLine) -> str:
        return f"[{line.service}/{line.stream}] {line.text}"

    def rerender(self) -> None:
        self.view.setPlainText("\n".join(self._fmt(x) for x in self.buffer if self._match(x)))
        self._scroll()

    def _scroll(self) -> None:
        if self.auto.isChecked():
            bar = self.view.verticalScrollBar()
            bar.setValue(bar.maximum())

    def poll(self) -> None:
        if len(self._known) != len(self.sup.names()):
            self._attach()
        fresh: list[logs.LogLine] = []
        for tail in self.tails.values():
            fresh += tail.poll()
        for line in fresh:
            self.buffer.append(line)
            if self._match(line):
                self.view.appendPlainText(self._fmt(line))
        if fresh:
            self._scroll()

    def clear(self) -> None:
        self.buffer.clear()
        self.view.clear()  # the view only: files on disk are untouched

    def export(self) -> None:
        target, _ = QFileDialog.getSaveFileName(
            self, "Export log", "service-log.txt", "Text (*.txt)"
        )
        if target:
            count = logs.export_lines([x for x in self.buffer if self._match(x)], Path(target))
            QMessageBox.information(self, APP_NAME, f"Exported {count} lines (credentials masked).")


class MonitorTab(QWidget):
    def __init__(self, sup: Supervisor) -> None:
        super().__init__()
        self.sup, self.system = sup, monitor.SystemMonitor()
        self.gpu = monitor.GpuProbe().init()
        layout = QVBoxLayout(self)
        box = QGroupBox("System")
        form = QFormLayout(box)
        self.bars: dict[str, QProgressBar] = {}
        self.texts: dict[str, QLabel] = {}
        for key, label in (("cpu", "CPU"), ("ram", "Memory"), ("disk", "Disk (data drive)")):
            bar, text = QProgressBar(), QLabel("")
            bar.setRange(0, 100)
            bar.setTextVisible(False)
            row = QHBoxLayout()
            row.addWidget(bar, 1)
            row.addWidget(text)
            form.addRow(label, row)
            self.bars[key], self.texts[key] = bar, text
        self.net = QLabel("")
        form.addRow("Network", self.net)
        layout.addWidget(box)
        self.gpu_box = QGroupBox("NVIDIA GPU")
        self.gpu_label = QLabel("")
        QVBoxLayout(self.gpu_box).addWidget(self.gpu_label)
        layout.addWidget(self.gpu_box)
        self.gpu_box.setVisible(self.gpu.available)
        if not self.gpu.available:
            hint = QLabel(
                "No NVIDIA GPU monitoring available (optional): " + (self.gpu.reason or "n/a")
            )
            hint.setStyleSheet("color:#6b7280;")
            hint.setWordWrap(True)
            layout.addWidget(hint)
        self.procs = QLabel("")
        layout.addWidget(self.procs)
        layout.addStretch(1)

    def refresh(self) -> None:
        s = self.system.sample()
        self.bars["cpu"].setValue(int(s.cpu_percent))
        self.texts["cpu"].setText(f"{s.cpu_percent:.0f}%")
        self.bars["ram"].setValue(int(s.ram_percent))
        self.texts["ram"].setText(
            f"{monitor.human_bytes(s.ram_used)} / {monitor.human_bytes(s.ram_total)}"
        )
        self.bars["disk"].setValue(int(s.disk_percent))
        self.texts["disk"].setText(f"{monitor.human_bytes(s.disk_free)} free")
        self.net.setText(
            f"↓ {monitor.human_bytes(s.net_down_bps)}/s    ↑ {monitor.human_bytes(s.net_up_bps)}/s"
        )
        if self.gpu.available:
            self.gpu_label.setText(
                "\n".join(
                    f"GPU {g.index}: {g.name} — {g.util_percent:.0f}% — VRAM "
                    f"{monitor.human_bytes(g.mem_used)}/{monitor.human_bytes(g.mem_total)}"
                    + (f" — {g.temperature_c:.0f} °C" if g.temperature_c is not None else "")
                    + (f" — {g.power_w:.0f} W" if g.power_w is not None else "")
                    for g in self.gpu.samples()
                )
            )
        lines = [
            f"{st.spec.title}: pid {st.pid}, {st.process.processes} process(es), "
            f"{monitor.human_bytes(st.process.rss)}, {st.process.cpu_percent:.1f}% CPU, "
            f"up {monitor.human_duration(st.process.uptime)}"
            for st in self.sup.snapshot()
            if st.pid
        ]
        self.procs.setText("\n".join(lines) or "No service is running.")


class ApiTab(QWidget):
    def __init__(self, sup: Supervisor) -> None:
        super().__init__()
        self.sup = sup
        self.pool = ThreadPoolExecutor(max_workers=2)
        self.result = _Result()
        self.result.done.connect(lambda t: self.out.appendPlainText(t))
        layout = QVBoxLayout(self)
        bar = QHBoxLayout()
        self.service = QComboBox()
        self.service.addItems(sup.names())
        bar.addWidget(QLabel("Service"))
        bar.addWidget(self.service)
        for text, fn in (
            ("Swagger UI", lambda: self.open("/docs")),
            ("ReDoc", lambda: self.open("/redoc")),
            ("Test Connection", self.test_connection),
            ("Test Endpoint (auth)", self.test_endpoint),
            ("Copy Base URL", self.copy_url),
        ):
            b = QPushButton(text)
            b.clicked.connect(lambda _=False, f=fn: f())
            bar.addWidget(b)
        bar.addStretch(1)
        layout.addLayout(bar)
        self.out = QPlainTextEdit()
        self.out.setReadOnly(True)
        layout.addWidget(self.out)

    def select(self, name: str) -> None:
        self.service.setCurrentText(name)

    def _spec(self) -> config.ServiceSpec:
        return self.sup.spec(self.service.currentText())

    def open(self, path: str) -> None:
        root = self._spec().docs_url().removesuffix("/docs")
        QDesktopServices.openUrl(QUrl(root + path))

    def copy_url(self) -> None:
        QGuiApplication.clipboard().setText(self._spec().base_url())
        self.out.appendPlainText(f"Copied {self._spec().base_url()}")

    def test_connection(self) -> None:
        spec = self._spec()

        def work() -> None:
            health = netcheck.check_health(spec.effective_health_url())
            version = netcheck.http_get(spec.docs_url().removesuffix("/docs") + "/openapi.json")
            api_version = ((version.body or {}).get("info") or {}).get("version", "?")
            self.result.done.emit(
                f"[{spec.title}] {spec.effective_health_url()} → "
                f"{'OK' if health.ok else 'FAILED'} ({health.detail}, {health.ms:.0f} ms), API version {api_version}"
            )

        self.pool.submit(work)

    def test_endpoint(self) -> None:
        spec = self._spec()

        def work() -> None:
            level, message = netcheck.auth_probe(spec.base_url(), spec.role)
            self.result.done.emit(
                f"[{spec.title}] authentication check: {level.upper()} — {message}"
            )

        self.pool.submit(work)


class SettingsTab(QWidget):
    def __init__(self, sup: Supervisor, window: MainWindow) -> None:
        super().__init__()
        self.sup, self.window = sup, window
        layout = QVBoxLayout(self)
        top = QHBoxLayout()
        self.pick = QComboBox()
        self.pick.addItems(sup.names())
        self.pick.currentTextChanged.connect(self.load)
        top.addWidget(QLabel("Service"))
        top.addWidget(self.pick, 1)
        edit = QPushButton("Edit services.json")
        edit.clicked.connect(lambda: open_path(config.config_path()))
        top.addWidget(edit)
        layout.addLayout(top)
        self.banner = QLabel("")
        self.banner.setObjectName("banner")
        self.banner.setWordWrap(True)
        layout.addWidget(self.banner)
        box = QGroupBox("Configuration (applies at the next start)")
        form = QFormLayout(box)
        self.f_display, self.f_host = QLineEdit(), QLineEdit()
        self.f_port, self.f_workers = QSpinBox(), QSpinBox()
        self.f_port.setRange(1024, 65535)
        self.f_workers.setRange(1, 32)
        self.f_env = QComboBox()
        self.f_env.addItems(config.ENVIRONMENTS)
        self.f_log = QComboBox()
        self.f_log.addItems(config.LOG_LEVELS)
        self.f_auto, self.f_restart = (
            QCheckBox("Start with the panel"),
            QCheckBox("Restart after a crash"),
        )
        self.f_delay, self.f_hi = QDoubleSpinBox(), QDoubleSpinBox()
        self.f_st, self.f_sd = QDoubleSpinBox(), QDoubleSpinBox()
        for w, hi in (
            (self.f_delay, 3600),
            (self.f_hi, 3600),
            (self.f_st, 3600),
            (self.f_sd, 3600),
        ):
            w.setRange(0.5, hi)
        self.f_max = QSpinBox()
        self.f_max.setRange(0, 1000)
        self.f_health, self.f_wd = QLineEdit(), QLineEdit()
        self.f_model, self.f_gpu, self.f_deps = QLineEdit(), QLineEdit(), QLineEdit()
        self.f_mode = QComboBox()
        self.f_mode.addItems(["manual", "windows-service"])
        for label, widget in (
            ("Display name", self.f_display), ("Host", self.f_host), ("Port", self.f_port),
            ("Workers", self.f_workers), ("Environment", self.f_env), ("Log level", self.f_log),
            ("Auto start", self.f_auto), ("Auto restart", self.f_restart),
            ("Restart delay (s)", self.f_delay), ("Max restart attempts", self.f_max),
            ("Health check URL (blank = default)", self.f_health), ("Health interval (s)", self.f_hi),
            ("Startup timeout (s)", self.f_st), ("Shutdown timeout (s)", self.f_sd),
            ("Working directory", self.f_wd), ("Model directory", self.f_model),
            ("GPU device (e.g. 0)", self.f_gpu), ("Depends on (comma separated)", self.f_deps),
            ("Run mode", self.f_mode),
        ):  # fmt: skip
            form.addRow(label, widget)
        layout.addWidget(box)
        row = QHBoxLayout()
        save = QPushButton("Save")
        save.setObjectName("primary")
        save.clicked.connect(self.save)
        row.addWidget(save)
        keys = QPushButton("API Keys…")
        keys.clicked.connect(self.manage_keys)
        row.addWidget(keys)
        row.addStretch(1)
        layout.addLayout(row)
        self.winbox = QGroupBox("Windows Service mode")
        wl = QHBoxLayout(self.winbox)
        self.win_state = QLabel("")
        wl.addWidget(self.win_state, 1)
        for verb in ("Install", "Start", "Stop", "Restart", "Uninstall"):
            b = QPushButton(verb)
            b.clicked.connect(lambda _=False, v=verb.lower(): self.win_action(v))
            wl.addWidget(b)
        layout.addWidget(self.winbox)
        layout.addStretch(1)
        self.load(self.pick.currentText())

    def load(self, name: str) -> None:
        if not name:
            return
        s = self.sup.spec(name)
        self.f_display.setText(s.display_name)
        self.f_host.setText(s.host)
        self.f_port.setValue(s.port)
        self.f_workers.setValue(s.workers)
        self.f_env.setCurrentText(s.environment)
        self.f_log.setCurrentText(s.log_level)
        self.f_auto.setChecked(s.auto_start)
        self.f_restart.setChecked(s.auto_restart)
        self.f_delay.setValue(s.restart_delay)
        self.f_max.setValue(s.max_restart_attempts)
        self.f_health.setText(s.health_url or "")
        self.f_hi.setValue(s.health_interval)
        self.f_st.setValue(s.startup_timeout)
        self.f_sd.setValue(s.shutdown_timeout)
        self.f_wd.setText(s.working_dir or "")
        self.f_model.setText(s.model_dir or "")
        self.f_gpu.setText(s.gpu_device or "")
        self.f_deps.setText(", ".join(s.depends_on))
        self.f_mode.setCurrentText(s.mode)
        self._banner(s)
        self.refresh_win()

    def _banner(self, s: config.ServiceSpec) -> None:
        if s.exposed_to_network():
            self.banner.setText(
                f"⚠ {s.host} makes this API reachable from other machines. Authentication stays on, but "
                "Windows Firewall must allow the port explicitly (the panel never changes it for you) and "
                "traffic is plain HTTP: put a TLS reverse proxy in front before using it beyond a trusted LAN."
            )
            self.banner.show()
        else:
            self.banner.hide()

    def save(self) -> None:
        name = self.pick.currentText()
        old = self.sup.spec(name)
        data = old.to_dict()
        data.update(
            display_name=self.f_display.text().strip(), host=self.f_host.text().strip(),
            port=self.f_port.value(), workers=self.f_workers.value(), environment=self.f_env.currentText(),
            log_level=self.f_log.currentText(), auto_start=self.f_auto.isChecked(),
            auto_restart=self.f_restart.isChecked(), restart_delay=self.f_delay.value(),
            max_restart_attempts=self.f_max.value(), health_url=self.f_health.text().strip() or None,
            health_interval=self.f_hi.value(), startup_timeout=self.f_st.value(),
            shutdown_timeout=self.f_sd.value(), working_dir=self.f_wd.text().strip() or None,
            model_dir=self.f_model.text().strip() or None, gpu_device=self.f_gpu.text().strip() or None,
            depends_on=[d.strip() for d in self.f_deps.text().split(",") if d.strip()],
            mode=self.f_mode.currentText(),
        )  # fmt: skip
        self.window.apply_spec(name, config.ServiceSpec.from_dict(data), self)

    def manage_keys(self) -> None:
        name = self.pick.currentText()
        labels = secrets_store.api_key_labels(name)
        choice, ok = QInputDialog.getItem(
            self,
            "API keys",
            f"Keys of {name}: {', '.join(labels) or 'none'}\n\nAction:",
            ["Generate new key", "Remove a key"],
            0,
            False,
        )
        if not ok:
            return
        try:
            if choice.startswith("Generate"):
                label, ok = QInputDialog.getText(
                    self, "API key", "Label for the new key (the caller's name):"
                )
                if ok and label:
                    key = secrets_store.add_api_key(name, label.strip())
                    QGuiApplication.clipboard().setText(key)
                    QMessageBox.information(
                        self, APP_NAME,
                        f"Key for '{label}' created and copied to the clipboard.\n\nIt is shown only now; "
                        "it is stored in a restricted file and never logged. Restart the service to apply.",
                    )  # fmt: skip
                    secrets_store.ensure_challenge_secret(name)
            elif labels:
                label, ok = QInputDialog.getItem(self, "Remove key", "Label:", labels, 0, False)
                if ok:
                    secrets_store.remove_api_key(name, label)
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, APP_NAME, str(exc))

    def refresh_win(self) -> None:
        name = self.pick.currentText()
        info = winsvc.query(name) if name else winsvc.ServiceInfo(False, "n/a")
        self.winbox.setEnabled(sys.platform == "win32")
        self.win_state.setText(
            f"Windows service {winsvc.service_id(name)}: {info.state}"
            + ("" if sys.platform == "win32" else " (Windows only)")
        )

    def win_action(self, verb: str) -> None:
        name = self.pick.currentText()
        spec = self.sup.spec(name)
        try:
            if verb == "install":
                winsvc.install(spec)
            elif verb == "uninstall":
                winsvc.uninstall(name)
            else:
                if (
                    verb in ("start", "restart")
                    and self.sup.snapshot()[self.sup.names().index(name)].mode == "manual"
                ):
                    return QMessageBox.warning(self, APP_NAME, "Stop the manual instance first: the same service cannot run twice.")  # fmt: skip
                winsvc.control(name, verb)
            QMessageBox.information(self, APP_NAME, f"{verb.title()} requested. Windows asks for administrator permission when needed.")  # fmt: skip
        except winsvc.WinServiceError as exc:
            QMessageBox.warning(self, APP_NAME, str(exc))
        self.refresh_win()


class MainWindow(QMainWindow):
    def __init__(self, sup: Supervisor, icon: QIcon) -> None:
        super().__init__()
        self.sup = sup
        self.setWindowTitle(f"{APP_NAME} — Control Panel {__version__}")
        self.resize(1280, 720)
        self.tabs = QTabWidget()
        self.services = ServicesTab(sup, self)
        self.logs_tab = LogsTab(sup)
        self.monitor_tab = MonitorTab(sup)
        self.api = ApiTab(sup)
        self.settings = SettingsTab(sup, self)
        for tab, name in ((self.services, "Services"), (self.logs_tab, "Logs"), (self.monitor_tab, "Monitor"), (self.api, "API"), (self.settings, "Settings")):  # fmt: skip
            self.tabs.addTab(tab, name)
        self.setCentralWidget(self.tabs)
        self.statusBar().showMessage(f"Data: {paths.home()}")
        self.tray = QSystemTrayIcon(icon, self)
        menu = QMenu()
        for text, fn in (
            ("Show", self.restore),
            ("Start All", sup.start_all),
            ("Stop All", sup.stop_all),
        ):
            action = QAction(text, self)
            action.triggered.connect(lambda _=False, f=fn: f())
            menu.addAction(action)
        menu.addSeparator()
        quit_action = QAction("Quit", self)
        quit_action.triggered.connect(self.quit_app)
        menu.addAction(quit_action)
        self._tray_menu = menu
        self.tray.setContextMenu(menu)
        self.tray.activated.connect(
            lambda r: self.restore() if r == QSystemTrayIcon.ActivationReason.Trigger else None
        )
        self.tray.setToolTip(APP_NAME)
        self.tray.show()
        self._quitting = False
        self.fast = QTimer(self)
        self.fast.timeout.connect(self._tick)
        self.fast.start(1000)
        self.logs_timer = QTimer(self)
        self.logs_timer.timeout.connect(self.logs_tab.poll)
        self.logs_timer.start(700)
        self._tick()

    def _tick(self) -> None:
        self.services.refresh()
        if self.tabs.currentWidget() is self.monitor_tab:
            self.monitor_tab.refresh()
        elif self.tabs.currentWidget() is self.settings:
            self.settings.refresh_win()
        up = sum(1 for s in self.sup.snapshot() if s.status == Status.RUNNING)
        self.tray.setToolTip(f"{APP_NAME}: {up}/{len(self.sup.snapshot())} running")

    def show_tab(self, title: str) -> None:
        for i in range(self.tabs.count()):
            if self.tabs.tabText(i) == title:
                self.tabs.setCurrentIndex(i)

    def restore(self) -> None:
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def apply_spec(self, name: str, new: config.ServiceSpec, parent: QWidget | None = None) -> bool:
        specs = [new if s.spec.name == name else s.spec for s in self.sup.snapshot()]
        try:
            config.save(specs)  # validates everything first; atomic write
            self.sup.set_specs(specs)
        except config.ConfigError as exc:
            QMessageBox.warning(
                parent or self, APP_NAME, "Not saved:\n\n- " + "\n- ".join(exc.problems)
            )
            return False
        self.settings._banner(new)  # noqa: SLF001
        self.statusBar().showMessage(f"{name} saved; applies at its next start", 5000)
        return True

    def update_spec(self, name: str, **changes) -> None:
        data = self.sup.spec(name).to_dict()
        data.update(changes)
        self.apply_spec(name, config.ServiceSpec.from_dict(data))

    def closeEvent(self, event) -> None:  # noqa: N802
        if self._quitting or not QSystemTrayIcon.isSystemTrayAvailable():
            event.accept()
            return
        event.ignore()
        self.hide()
        self.tray.showMessage(APP_NAME, "Still running in the tray. Services keep running.")

    def quit_app(self) -> None:
        running = [s.spec.title for s in self.sup.snapshot() if s.pid and s.mode == "manual"]
        if running:
            answer = QMessageBox.question(
                self, APP_NAME, "These services were started by the panel and are still running:\n\n"
                + "\n".join(running) + "\n\nStop them before quitting?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No | QMessageBox.StandardButton.Cancel,
            )  # fmt: skip
            if answer == QMessageBox.StandardButton.Cancel:
                return
            if answer == QMessageBox.StandardButton.Yes:
                from controlpanel.supervisor import stop_everything_blocking

                stop_everything_blocking(self.sup)
        self._quitting = True
        self.tray.hide()
        QApplication.quit()
