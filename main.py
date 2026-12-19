"""TPG Ground Station Telemetry UI entry point (PySide6 + pyqtgraph).

Presents the two documented acquisition paths on separate tabs so they cannot
be conflated:
1. Ground DAQ (LabJack T7 stream mode via LabJack LJM).
2. Flight Telemetry (avionics sub-GHz RF serial/UART interface).

No COM port, baud rate, input range, channel-to-sensor mapping, or calibration
coefficients are fabricated. Simulation controls are explicitly isolated and
labeled as test-only synthetic data.
"""

from pathlib import Path
import sys

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QSplitter,
    QStatusBar,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from daq import VALID_CONNECTION_TYPES, is_ljm_available
from logger import build_log_path
from receiver import list_available_ports
from telemetry import (
    DaqStreamBlock,
    DaqStreamConfig,
    LABJACK_T7_ANALOG_CHANNELS,
    LABJACK_T7_PROPOSED_SCAN_RATE_HZ,
    TELEMETRY_FIELD_METADATA,
    TelemetryData,
)
from workers import (
    DaqAcquisitionWorker,
    RollingTimeSeriesBuffer,
    SerialMonitorWorker,
    SimulatedTelemetryWorker,
)

_TELEMETRY_FIELDS: tuple[str, ...] = (
    "pressure",
    "temperature",
    "battery_voltage",
    "yaw",
    "pitch",
    "roll",
)

_CHANNEL_COLORS: tuple[str, ...] = (
    "#4cc9f0",
    "#f77f00",
    "#80ed99",
    "#f72585",
    "#ffd166",
    "#a8dadc",
    "#c77dff",
    "#ff6b6b",
    "#06d6a0",
    "#4895ef",
    "#fcbf49",
    "#e0aaff",
    "#90be6d",
    "#f28482",
)

_SIM_BANNER_STYLE = (
    "background-color: #fff3cd; color: #664d03; border: 1px solid #ffecb5; "
    "font-weight: bold; padding: 6px; border-radius: 3px;"
)
_ERROR_BANNER_STYLE = (
    "background-color: #f8d7da; color: #842029; border: 1px solid #f5c2c7; "
    "padding: 6px; border-radius: 3px;"
)
_INFO_BANNER_STYLE = (
    "background-color: #e7f1ff; color: #084298; border: 1px solid #b6d4fe; "
    "padding: 6px; border-radius: 3px;"
)


def _configure_plot(
    plot: pg.PlotWidget,
    *,
    bottom_label: str,
    left_label: str,
    title: str | None = None,
    add_legend: bool = False,
) -> pg.PlotWidget:
    """Apply consistent grid, background, and axis labeling to a plot widget."""
    plot.setBackground("#181c22")
    plot.showGrid(x=True, y=True, alpha=0.25)
    plot.setLabel("bottom", bottom_label)
    plot.setLabel("left", left_label)
    if title:
        plot.setTitle(title, color="#e6edf3")
    if add_legend:
        plot.addLegend(offset=(10, 10))
    return plot


class GroundDaqTab(QWidget):
    """Tab for LabJack T7 ground DAQ stream acquisition, live plotting, and logging."""

    status_message = Signal(str)
    error_message = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        """Build the ground DAQ control panel, readout table, and live plot."""
        super().__init__(parent)
        self._worker: DaqAcquisitionWorker | None = None
        self._buffer: RollingTimeSeriesBuffer | None = None
        self._curves: dict[str, pg.PlotDataItem] = {}
        self._t0: float | None = None
        self._total_scans: int = 0
        self._running: bool = False

        self._build_ui()
        self._on_source_changed()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)

        ljm_status = (
            "Installed"
            if is_ljm_available()
            else "Not installed (hardware mode unavailable)"
        )
        pdr_banner = QLabel(
            f"LabJack LJM: {ljm_status}  |  PDR: 14 analog inputs (AIN0–AIN13), "
            "16-bit ADC, proposed 1 kHz stream mode (simultaneous output restricted; "
            "Controls data path TBD). Channel-to-sensor mappings are unconfirmed."
        )
        pdr_banner.setWordWrap(True)
        pdr_banner.setStyleSheet(_INFO_BANNER_STYLE)
        root.addWidget(pdr_banner)

        self.sim_banner = QLabel(
            "SIMULATION MODE — Synthetic test voltages only "
            "(NOT LabJack T7 hardware measurements)"
        )
        self.sim_banner.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.sim_banner.setWordWrap(True)
        self.sim_banner.setStyleSheet(_SIM_BANNER_STYLE)
        self.sim_banner.setVisible(False)
        root.addWidget(self.sim_banner)

        self.error_label = QLabel("")
        self.error_label.setWordWrap(True)
        self.error_label.setStyleSheet(_ERROR_BANNER_STYLE)
        self.error_label.setVisible(False)
        root.addWidget(self.error_label)

        controls_group = QGroupBox("Ground DAQ Stream Configuration")
        controls_layout = QVBoxLayout(controls_group)

        top_form_grid = QGridLayout()
        self.source_combo = QComboBox()
        self.source_combo.addItem("LabJack T7 (Hardware / LJM)", False)
        self.source_combo.addItem("Simulation (Test Only)", True)
        self.source_combo.currentIndexChanged.connect(self._on_source_changed)

        self.connection_combo = QComboBox()
        for conn_type in VALID_CONNECTION_TYPES:
            self.connection_combo.addItem(conn_type, conn_type)

        self.identifier_edit = QLineEdit("ANY")
        self.identifier_edit.setPlaceholderText("ANY, serial, IP, or name")

        self.scan_rate_spin = QDoubleSpinBox()
        self.scan_rate_spin.setRange(1.0, 50000.0)
        self.scan_rate_spin.setDecimals(1)
        self.scan_rate_spin.setValue(LABJACK_T7_PROPOSED_SCAN_RATE_HZ)

        self.scans_per_read_spin = QSpinBox()
        self.scans_per_read_spin.setRange(1, 10000)
        self.scans_per_read_spin.setValue(50)

        self.range_combo = QComboBox()
        self.range_combo.addItem("Unconfigured (Hardware Default)", None)
        self.range_combo.addItem("±10 V", 10.0)
        self.range_combo.addItem("±5 V", 5.0)
        self.range_combo.addItem("±1 V", 1.0)
        self.range_combo.addItem("±0.1 V", 0.1)
        self.range_combo.addItem("±0.01 V", 0.01)

        self.window_spin = QDoubleSpinBox()
        self.window_spin.setRange(1.0, 60.0)
        self.window_spin.setDecimals(1)
        self.window_spin.setValue(10.0)

        top_form_grid.addWidget(QLabel("Source:"), 0, 0)
        top_form_grid.addWidget(self.source_combo, 0, 1)
        top_form_grid.addWidget(QLabel("Connection:"), 0, 2)
        top_form_grid.addWidget(self.connection_combo, 0, 3)
        top_form_grid.addWidget(QLabel("Identifier:"), 0, 4)
        top_form_grid.addWidget(self.identifier_edit, 0, 5)

        top_form_grid.addWidget(QLabel("Scan Rate (Hz):"), 1, 0)
        top_form_grid.addWidget(self.scan_rate_spin, 1, 1)
        top_form_grid.addWidget(QLabel("Scans / Read:"), 1, 2)
        top_form_grid.addWidget(self.scans_per_read_spin, 1, 3)
        top_form_grid.addWidget(QLabel("Input Range:"), 1, 4)
        top_form_grid.addWidget(self.range_combo, 1, 5)
        top_form_grid.addWidget(QLabel("Window (s):"), 1, 6)
        top_form_grid.addWidget(self.window_spin, 1, 7)
        controls_layout.addLayout(top_form_grid)

        ch_group = QGroupBox("Analog Input Channels (Unmapped Raw Voltages in V)")
        ch_grid = QGridLayout(ch_group)
        self.channel_checks: dict[str, QCheckBox] = {}
        for idx, ch_name in enumerate(LABJACK_T7_ANALOG_CHANNELS):
            cb = QCheckBox(ch_name)
            cb.setChecked(idx in (0, 1))
            cb.setToolTip(
                f"Unmapped raw LabJack T7 analog input {ch_name} (V). "
                "Sensor assignment is not yet confirmed."
            )
            self.channel_checks[ch_name] = cb
            ch_grid.addWidget(cb, idx // 7, idx % 7)
        controls_layout.addWidget(ch_group)

        log_row = QHBoxLayout()
        self.log_checkbox = QCheckBox("Record raw CSV")
        self.log_dir_edit = QLineEdit(str(Path.cwd() / "logs"))
        self.browse_log_btn = QPushButton("Browse...")
        self.browse_log_btn.clicked.connect(self._browse_log_dir)
        self.log_status_label = QLabel("Logging: off")

        self.start_btn = QPushButton("Start Stream")
        self.start_btn.clicked.connect(self.start_stream)
        self.stop_btn = QPushButton("Stop Stream")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop_stream)
        self.clear_btn = QPushButton("Clear Plot")
        self.clear_btn.clicked.connect(self.clear_plot)

        log_row.addWidget(self.log_checkbox)
        log_row.addWidget(QLabel("Dir:"))
        log_row.addWidget(self.log_dir_edit, stretch=1)
        log_row.addWidget(self.browse_log_btn)
        log_row.addWidget(self.log_status_label)
        log_row.addStretch()
        log_row.addWidget(self.start_btn)
        log_row.addWidget(self.stop_btn)
        log_row.addWidget(self.clear_btn)
        controls_layout.addLayout(log_row)
        root.addWidget(controls_group)

        summary_row = QHBoxLayout()
        self.state_label = QLabel("State: Idle")
        self.actual_rate_label = QLabel("Actual Rate: -- Hz")
        self.total_scans_label = QLabel("Total Scans: 0")
        self.device_backlog_label = QLabel("Device Backlog: 0")
        self.ljm_backlog_label = QLabel("LJM Backlog: 0")
        for lbl in (
            self.state_label,
            self.actual_rate_label,
            self.total_scans_label,
            self.device_backlog_label,
            self.ljm_backlog_label,
        ):
            summary_row.addWidget(lbl)
        summary_row.addStretch()
        root.addLayout(summary_row)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.plot_widget = _configure_plot(
            pg.PlotWidget(),
            bottom_label="Elapsed Time (s)",
            left_label="Voltage (V)",
            title="LabJack T7 Raw Analog Inputs",
            add_legend=True,
        )
        splitter.addWidget(self.plot_widget)

        self.readout_table = QTableWidget(0, 5)
        self.readout_table.setHorizontalHeaderLabels(
            ["Channel", "Latest (V)", "Min (V)", "Max (V)", "Mean (V)"]
        )
        self.readout_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.readout_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.readout_table.verticalHeader().setVisible(False)
        self.readout_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        splitter.addWidget(self.readout_table)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        root.addWidget(splitter, stretch=1)

    def _on_source_changed(self) -> None:
        is_sim = bool(self.source_combo.currentData())
        self.connection_combo.setEnabled(not is_sim and not self._running)
        self.identifier_edit.setEnabled(not is_sim and not self._running)
        self.sim_banner.setVisible(is_sim)

    def _browse_log_dir(self) -> None:
        chosen = QFileDialog.getExistingDirectory(
            self, "Select Ground DAQ Log Directory", self.log_dir_edit.text()
        )
        if chosen:
            self.log_dir_edit.setText(chosen)

    def _set_error(self, message: str) -> None:
        if message:
            self.error_label.setText(message)
            self.error_label.setVisible(True)
            self.error_message.emit(message)
        else:
            self.error_label.clear()
            self.error_label.setVisible(False)

    def _set_running_state(self, running: bool) -> None:
        self._running = running
        self.start_btn.setEnabled(not running)
        self.stop_btn.setEnabled(running)
        self.source_combo.setEnabled(not running)
        self.scan_rate_spin.setEnabled(not running)
        self.scans_per_read_spin.setEnabled(not running)
        self.range_combo.setEnabled(not running)
        self.window_spin.setEnabled(not running)
        self.log_checkbox.setEnabled(not running)
        self.log_dir_edit.setEnabled(not running)
        self.browse_log_btn.setEnabled(not running)
        for cb in self.channel_checks.values():
            cb.setEnabled(not running)
        self._on_source_changed()

    def _init_plot_for_channels(
        self, channels: tuple[str, ...], scan_rate_hz: float
    ) -> None:
        window_s = float(self.window_spin.value())
        max_points = max(100, min(100_000, int(round(scan_rate_hz * window_s))))
        self._buffer = RollingTimeSeriesBuffer(channels, max_points=max_points)
        self._t0 = None
        self._total_scans = 0

        self.plot_widget.clear()
        self._curves.clear()
        self.readout_table.setRowCount(len(channels))
        for row, ch_name in enumerate(channels):
            color = _CHANNEL_COLORS[row % len(_CHANNEL_COLORS)]
            curve = self.plot_widget.plot(
                [], [], name=ch_name, pen=pg.mkPen(color=color, width=1.5)
            )
            curve.setDownsampling(auto=True, method="peak")
            curve.setClipToView(True)
            self._curves[ch_name] = curve
            self.readout_table.setItem(row, 0, QTableWidgetItem(ch_name))
            for col in range(1, 5):
                self.readout_table.setItem(row, col, QTableWidgetItem("--"))

        self.total_scans_label.setText("Total Scans: 0")
        self.device_backlog_label.setText("Device Backlog: 0")
        self.ljm_backlog_label.setText("LJM Backlog: 0")

    def selected_channels(self) -> tuple[str, ...]:
        """Return checked LabJack T7 analog channel names in ascending order."""
        return tuple(
            ch_name
            for ch_name in LABJACK_T7_ANALOG_CHANNELS
            if self.channel_checks[ch_name].isChecked()
        )

    def build_config(self) -> DaqStreamConfig:
        """Build a validated :class:`DaqStreamConfig` from current UI controls."""
        channels = self.selected_channels()
        if not channels:
            raise ValueError("Select at least one analog channel (AIN0–AIN13).")
        input_range = self.range_combo.currentData()
        return DaqStreamConfig(
            channels=channels,
            scan_rate_hz=float(self.scan_rate_spin.value()),
            scans_per_read=int(self.scans_per_read_spin.value()),
            input_range_v=float(input_range) if input_range is not None else None,
        )

    def start_stream(self) -> None:
        """Validate settings and start the background DAQ acquisition worker."""
        if self._worker is not None and self._worker.isRunning():
            return
        self._set_error("")

        try:
            config = self.build_config()
        except (TypeError, ValueError) as exc:
            self._set_error(str(exc))
            return

        is_sim = bool(self.source_combo.currentData())
        log_path: Path | None = None
        if self.log_checkbox.isChecked():
            log_dir = self.log_dir_edit.text().strip()
            if not log_dir:
                self._set_error("Enter a log directory or uncheck 'Record raw CSV'.")
                return
            try:
                log_path = build_log_path(log_dir, "ground_daq", is_simulated=is_sim)
            except (TypeError, ValueError) as exc:
                self._set_error(f"Invalid log configuration: {exc}")
                return
            self.log_status_label.setText(f"Logging: {log_path.name} (0 rows)")
        else:
            self.log_status_label.setText("Logging: off")

        self._init_plot_for_channels(config.channels, config.scan_rate_hz)
        identifier = self.identifier_edit.text().strip() or "ANY"
        conn_type = str(self.connection_combo.currentData())

        worker = DaqAcquisitionWorker(
            config,
            simulate=is_sim,
            connection_type=conn_type,
            identifier=identifier,
            log_path=log_path,
            overwrite_log=False,
            parent=self,
        )
        worker.status_changed.connect(self._on_status_changed)
        worker.stream_started.connect(self._on_stream_started)
        worker.block_ready.connect(self.handle_daq_block)
        worker.log_stats_updated.connect(self._on_log_stats)
        worker.error_occurred.connect(self._set_error)
        worker.stopped.connect(self._on_worker_stopped)

        self._worker = worker
        self._set_running_state(True)
        worker.start()

    def stop_stream(self) -> None:
        """Request cooperative shutdown of the active DAQ acquisition worker."""
        if self._worker is not None:
            self._worker.stop()
            self.stop_btn.setEnabled(False)
            self.state_label.setText("State: Stopping...")

    def _on_status_changed(self, text: str) -> None:
        self.state_label.setText(f"State: {text}")
        self.status_message.emit(text)

    def _on_stream_started(self, actual_rate_hz: float) -> None:
        self.actual_rate_label.setText(f"Actual Rate: {actual_rate_hz:.1f} Hz")

    def _on_log_stats(self, rows: int, path: str) -> None:
        self.log_status_label.setText(f"Logging: {Path(path).name} ({rows} rows)")

    def _on_worker_stopped(self) -> None:
        worker = self._worker
        self._worker = None
        if worker is not None:
            worker.wait(1000)
            worker.deleteLater()
        self._set_running_state(False)

    def handle_daq_block(self, block: DaqStreamBlock) -> None:
        """Append a raw voltage block to the ring buffer and refresh plots/table."""
        if self._buffer is None or set(self._buffer.channels) != set(block.channel_names):
            self._init_plot_for_channels(block.channel_names, block.scan_rate_hz)

        assert self._buffer is not None
        if self._t0 is None:
            self._t0 = float(block.timestamps[0])

        self._buffer.append_block(block.timestamps, block.voltages)
        self._total_scans += block.scan_count

        if block.is_simulated:
            self.sim_banner.setVisible(True)

        for row, ch_name in enumerate(self._buffer.channels):
            ts, vals = self._buffer.get_series(ch_name)
            if ts.size == 0:
                continue
            curve = self._curves.get(ch_name)
            if curve is not None:
                curve.setData(ts - self._t0, vals)

            self.readout_table.item(row, 1).setText(f"{vals[-1]:.4f}")
            self.readout_table.item(row, 2).setText(f"{float(np.min(vals)):.4f}")
            self.readout_table.item(row, 3).setText(f"{float(np.max(vals)):.4f}")
            self.readout_table.item(row, 4).setText(f"{float(np.mean(vals)):.4f}")

        self.total_scans_label.setText(f"Total Scans: {self._total_scans}")
        self.device_backlog_label.setText(f"Device Backlog: {block.device_backlog}")
        self.ljm_backlog_label.setText(f"LJM Backlog: {block.ljm_backlog}")

    def clear_plot(self) -> None:
        """Clear plotted DAQ history and reset summary readouts."""
        if self._buffer is not None:
            self._buffer.clear()
        self._t0 = None
        self._total_scans = 0
        for curve in self._curves.values():
            curve.setData([], [])
        for row in range(self.readout_table.rowCount()):
            for col in range(1, 5):
                item = self.readout_table.item(row, col)
                if item is not None:
                    item.setText("--")
        self.total_scans_label.setText("Total Scans: 0")
        self.device_backlog_label.setText("Device Backlog: 0")
        self.ljm_backlog_label.setText("LJM Backlog: 0")
        if not self._running and not bool(self.source_combo.currentData()):
            self.sim_banner.setVisible(False)

    def shutdown(self) -> None:
        """Stop any running DAQ worker cleanly before window close."""
        if self._worker is not None:
            worker = self._worker
            worker.stop()
            worker.wait(3000)
            self._worker = None


class FlightTelemetryTab(QWidget):
    """Tab for flight avionics telemetry readouts, plots, serial monitor, and sim."""

    status_message = Signal(str)
    error_message = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        """Build flight telemetry cards, 2x2 plots, serial panel, and sim panel."""
        super().__init__(parent)
        self._buffer = RollingTimeSeriesBuffer(_TELEMETRY_FIELDS, max_points=600)
        self._t0: float | None = None
        self._serial_worker: SerialMonitorWorker | None = None
        self._sim_worker: SimulatedTelemetryWorker | None = None
        self._sim_running: bool = False

        self.field_value_labels: dict[str, QLabel] = {}
        self.field_unit_labels: dict[str, QLabel] = {}
        self._curves: dict[str, pg.PlotDataItem] = {}

        self._build_ui()
        self.refresh_ports()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)

        pdr_banner = QLabel(
            "Avionics PDR: STM32U3C5ZI → sub-GHz RF (TI LAUNCHXL-CC1352P-2, 1 packet/s). "
            "Serial packet framing and several measurement units remain unconfirmed; "
            "yaw, pitch, and roll are provisionally represented in radians."
        )
        pdr_banner.setWordWrap(True)
        pdr_banner.setStyleSheet(_INFO_BANNER_STYLE)
        root.addWidget(pdr_banner)

        self.sim_banner = QLabel(
            "SIMULATION MODE — Synthetic flight telemetry test data only "
            "(NOT decoded RF packets)"
        )
        self.sim_banner.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.sim_banner.setWordWrap(True)
        self.sim_banner.setStyleSheet(_SIM_BANNER_STYLE)
        self.sim_banner.setVisible(False)
        root.addWidget(self.sim_banner)

        self.error_label = QLabel("")
        self.error_label.setWordWrap(True)
        self.error_label.setStyleSheet(_ERROR_BANNER_STYLE)
        self.error_label.setVisible(False)
        root.addWidget(self.error_label)

        cards_layout = QHBoxLayout()
        for field_name in _TELEMETRY_FIELDS:
            meta = TELEMETRY_FIELD_METADATA[field_name]
            card = QFrame()
            card.setFrameShape(QFrame.Shape.StyledPanel)
            card.setToolTip(f"Source: {meta.source_path}\n{meta.notes}")
            card_layout = QVBoxLayout(card)
            card_layout.setContentsMargins(8, 6, 8, 6)

            title_lbl = QLabel(meta.label)
            title_lbl.setStyleSheet("font-weight: bold;")
            val_lbl = QLabel("--")
            val_lbl.setStyleSheet("font-size: 18px; font-weight: bold;")
            status_tag = "Confirmed" if meta.unit_confirmed else "Unconfirmed"
            unit_lbl = QLabel(f"{meta.unit} [{status_tag}]")
            unit_color = "#198754" if meta.unit_confirmed else "#b45309"
            unit_lbl.setStyleSheet(f"color: {unit_color}; font-size: 11px;")

            card_layout.addWidget(title_lbl)
            card_layout.addWidget(val_lbl)
            card_layout.addWidget(unit_lbl)
            cards_layout.addWidget(card)

            self.field_value_labels[field_name] = val_lbl
            self.field_unit_labels[field_name] = unit_lbl
        root.addLayout(cards_layout)

        plot_grid = QGridLayout()
        p_meta = TELEMETRY_FIELD_METADATA["pressure"]
        t_meta = TELEMETRY_FIELD_METADATA["temperature"]
        b_meta = TELEMETRY_FIELD_METADATA["battery_voltage"]

        self.pressure_plot = _configure_plot(
            pg.PlotWidget(),
            bottom_label="Elapsed Time (s)",
            left_label=f"Pressure ({p_meta.unit})",
            title="Pressure",
        )
        self.temperature_plot = _configure_plot(
            pg.PlotWidget(),
            bottom_label="Elapsed Time (s)",
            left_label=f"Temp ({t_meta.unit})",
            title="Temperature",
        )
        self.battery_plot = _configure_plot(
            pg.PlotWidget(),
            bottom_label="Elapsed Time (s)",
            left_label=f"Voltage ({b_meta.unit})",
            title="Battery Voltage",
        )
        self.attitude_plot = _configure_plot(
            pg.PlotWidget(),
            bottom_label="Elapsed Time (s)",
            left_label="Angle (rad prov.)",
            title="Attitude (Yaw / Pitch / Roll)",
            add_legend=True,
        )

        self._curves["pressure"] = self.pressure_plot.plot(
            [], [], pen=pg.mkPen(color="#4cc9f0", width=1.8)
        )
        self._curves["temperature"] = self.temperature_plot.plot(
            [], [], pen=pg.mkPen(color="#f77f00", width=1.8)
        )
        self._curves["battery_voltage"] = self.battery_plot.plot(
            [], [], pen=pg.mkPen(color="#80ed99", width=1.8)
        )
        self._curves["yaw"] = self.attitude_plot.plot(
            [], [], name="Yaw", pen=pg.mkPen(color="#4cc9f0", width=1.6)
        )
        self._curves["pitch"] = self.attitude_plot.plot(
            [], [], name="Pitch", pen=pg.mkPen(color="#f77f00", width=1.6)
        )
        self._curves["roll"] = self.attitude_plot.plot(
            [], [], name="Roll", pen=pg.mkPen(color="#f72585", width=1.6)
        )

        plot_grid.addWidget(self.pressure_plot, 0, 0)
        plot_grid.addWidget(self.temperature_plot, 0, 1)
        plot_grid.addWidget(self.battery_plot, 1, 0)
        plot_grid.addWidget(self.attitude_plot, 1, 1)
        root.addLayout(plot_grid, stretch=1)

        bottom_row = QHBoxLayout()

        serial_group = QGroupBox("Serial Receiver (Raw Flight Telemetry Link)")
        serial_layout = QVBoxLayout(serial_group)
        serial_form = QFormLayout()

        port_row = QHBoxLayout()
        self.port_combo = QComboBox()
        self.refresh_ports_btn = QPushButton("Refresh")
        self.refresh_ports_btn.clicked.connect(self.refresh_ports)
        port_row.addWidget(self.port_combo, stretch=1)
        port_row.addWidget(self.refresh_ports_btn)
        serial_form.addRow("Port:", port_row)

        self.baud_edit = QLineEdit()
        self.baud_edit.setPlaceholderText("Enter confirmed baud rate")
        serial_form.addRow("Baud Rate:", self.baud_edit)
        serial_layout.addLayout(serial_form)

        serial_btn_row = QHBoxLayout()
        self.serial_connect_btn = QPushButton("Connect")
        self.serial_connect_btn.clicked.connect(self.connect_serial)
        self.serial_disconnect_btn = QPushButton("Disconnect")
        self.serial_disconnect_btn.setEnabled(False)
        self.serial_disconnect_btn.clicked.connect(self.disconnect_serial)
        self.serial_status_label = QLabel("Disconnected")
        serial_btn_row.addWidget(self.serial_connect_btn)
        serial_btn_row.addWidget(self.serial_disconnect_btn)
        serial_btn_row.addWidget(self.serial_status_label, stretch=1)
        serial_layout.addLayout(serial_btn_row)

        decode_notice = QLabel(
            "Packet decoding disabled until RF framing/schema is confirmed."
        )
        decode_notice.setStyleSheet("color: #6c757d; font-size: 11px;")
        serial_layout.addWidget(decode_notice)

        self.raw_serial_view = QPlainTextEdit()
        self.raw_serial_view.setReadOnly(True)
        self.raw_serial_view.setMaximumBlockCount(200)
        self.raw_serial_view.setMaximumHeight(95)
        self.raw_serial_view.setPlaceholderText("Raw serial bytes (hex) appear here...")
        serial_layout.addWidget(self.raw_serial_view)
        bottom_row.addWidget(serial_group, stretch=3)

        sim_group = QGroupBox("Simulation Only (Offline UI & Logging Test)")
        sim_layout = QVBoxLayout(sim_group)
        sim_form = QFormLayout()
        self.sim_rate_spin = QDoubleSpinBox()
        self.sim_rate_spin.setRange(0.2, 20.0)
        self.sim_rate_spin.setDecimals(1)
        self.sim_rate_spin.setValue(1.0)
        self.sim_rate_spin.setSuffix(" Hz")
        sim_form.addRow("Rate:", self.sim_rate_spin)

        self.sim_log_checkbox = QCheckBox("Record simulated CSV")
        sim_form.addRow(self.sim_log_checkbox)

        sim_dir_row = QHBoxLayout()
        self.sim_log_dir_edit = QLineEdit(str(Path.cwd() / "logs"))
        self.sim_browse_btn = QPushButton("Browse...")
        self.sim_browse_btn.clicked.connect(self._browse_sim_log_dir)
        sim_dir_row.addWidget(self.sim_log_dir_edit, stretch=1)
        sim_dir_row.addWidget(self.sim_browse_btn)
        sim_form.addRow("Log Dir:", sim_dir_row)
        sim_layout.addLayout(sim_form)

        self.sim_log_status_label = QLabel("Logging: off")
        sim_layout.addWidget(self.sim_log_status_label)

        sim_btn_row = QHBoxLayout()
        self.sim_start_btn = QPushButton("Start Simulation")
        self.sim_start_btn.clicked.connect(self.start_simulation)
        self.sim_stop_btn = QPushButton("Stop Simulation")
        self.sim_stop_btn.setEnabled(False)
        self.sim_stop_btn.clicked.connect(self.stop_simulation)
        self.clear_plots_btn = QPushButton("Clear Plots")
        self.clear_plots_btn.clicked.connect(self.clear_plots)
        sim_btn_row.addWidget(self.sim_start_btn)
        sim_btn_row.addWidget(self.sim_stop_btn)
        sim_btn_row.addWidget(self.clear_plots_btn)
        sim_layout.addLayout(sim_btn_row)
        sim_layout.addStretch()
        bottom_row.addWidget(sim_group, stretch=2)

        root.addLayout(bottom_row)

    def _set_error(self, message: str) -> None:
        if message:
            self.error_label.setText(message)
            self.error_label.setVisible(True)
            self.error_message.emit(message)
        else:
            self.error_label.clear()
            self.error_label.setVisible(False)

    def refresh_ports(self) -> None:
        """Populate the serial port selector using OS-reported ports only."""
        self.port_combo.clear()
        ports = list_available_ports()
        if not ports:
            self.port_combo.addItem("No serial ports detected", "")
            return
        for info in ports:
            label = (
                f"{info.device} — {info.description}"
                if info.description
                else info.device
            )
            self.port_combo.addItem(label, info.device)

    def _browse_sim_log_dir(self) -> None:
        chosen = QFileDialog.getExistingDirectory(
            self, "Select Simulated Telemetry Log Directory", self.sim_log_dir_edit.text()
        )
        if chosen:
            self.sim_log_dir_edit.setText(chosen)

    def connect_serial(self) -> None:
        """Validate explicit port and baud rate and start raw serial monitoring."""
        if self._serial_worker is not None and self._serial_worker.isRunning():
            return
        self._set_error("")

        port = self.port_combo.currentData()
        if not isinstance(port, str) or not port.strip():
            self._set_error(
                "No serial port selected. Connect hardware and click Refresh."
            )
            return

        baud_text = self.baud_edit.text().strip()
        try:
            baudrate = int(baud_text)
        except ValueError:
            self._set_error(
                "Enter a confirmed positive integer baud rate before connecting."
            )
            return
        if baudrate <= 0:
            self._set_error(
                "Enter a confirmed positive integer baud rate before connecting."
            )
            return

        worker = SerialMonitorWorker(port, baudrate, parent=self)
        worker.connected.connect(
            lambda p, b: self.serial_status_label.setText(f"Connected: {p} @ {b}")
        )
        worker.bytes_received.connect(self._on_serial_bytes)
        worker.status_changed.connect(self.status_message.emit)
        worker.error_occurred.connect(self._set_error)
        worker.stopped.connect(self._on_serial_stopped)

        self._serial_worker = worker
        self.serial_connect_btn.setEnabled(False)
        self.serial_disconnect_btn.setEnabled(True)
        self.port_combo.setEnabled(False)
        self.refresh_ports_btn.setEnabled(False)
        self.baud_edit.setEnabled(False)
        worker.start()

    def disconnect_serial(self) -> None:
        """Request cooperative shutdown of the serial monitor worker."""
        if self._serial_worker is not None:
            self._serial_worker.stop()
            self.serial_disconnect_btn.setEnabled(False)

    def _on_serial_bytes(self, data: bytes) -> None:
        preview = data.hex(" ")
        self.raw_serial_view.appendPlainText(f"[{len(data)} B] {preview}")

    def _on_serial_stopped(self) -> None:
        worker = self._serial_worker
        self._serial_worker = None
        if worker is not None:
            worker.wait(1000)
            worker.deleteLater()
        self.serial_connect_btn.setEnabled(True)
        self.serial_disconnect_btn.setEnabled(False)
        self.port_combo.setEnabled(True)
        self.refresh_ports_btn.setEnabled(True)
        self.baud_edit.setEnabled(True)
        self.serial_status_label.setText("Disconnected")

    def start_simulation(self) -> None:
        """Start the isolated simulated telemetry worker for offline UI testing."""
        if self._sim_worker is not None and self._sim_worker.isRunning():
            return
        self._set_error("")

        log_path: Path | None = None
        if self.sim_log_checkbox.isChecked():
            log_dir = self.sim_log_dir_edit.text().strip()
            if not log_dir:
                self._set_error(
                    "Enter a log directory or uncheck 'Record simulated CSV'."
                )
                return
            try:
                log_path = build_log_path(
                    log_dir, "flight_telemetry", is_simulated=True
                )
            except (TypeError, ValueError) as exc:
                self._set_error(f"Invalid log configuration: {exc}")
                return
            self.sim_log_status_label.setText(f"Logging: {log_path.name} (0 rows)")
        else:
            self.sim_log_status_label.setText("Logging: off")

        worker = SimulatedTelemetryWorker(
            rate_hz=float(self.sim_rate_spin.value()),
            log_path=log_path,
            overwrite_log=False,
            parent=self,
        )
        worker.sample_ready.connect(self.handle_telemetry_sample)
        worker.log_stats_updated.connect(
            lambda rows, p: self.sim_log_status_label.setText(
                f"Logging: {Path(p).name} ({rows} rows)"
            )
        )
        worker.status_changed.connect(self.status_message.emit)
        worker.error_occurred.connect(self._set_error)
        worker.stopped.connect(self._on_sim_stopped)

        self._sim_worker = worker
        self._sim_running = True
        self.sim_banner.setVisible(True)
        self.sim_start_btn.setEnabled(False)
        self.sim_stop_btn.setEnabled(True)
        self.sim_rate_spin.setEnabled(False)
        self.sim_log_checkbox.setEnabled(False)
        self.sim_log_dir_edit.setEnabled(False)
        self.sim_browse_btn.setEnabled(False)
        worker.start()

    def stop_simulation(self) -> None:
        """Request cooperative shutdown of the simulated telemetry worker."""
        if self._sim_worker is not None:
            self._sim_worker.stop()
            self.sim_stop_btn.setEnabled(False)

    def _on_sim_stopped(self) -> None:
        worker = self._sim_worker
        self._sim_worker = None
        if worker is not None:
            worker.wait(1000)
            worker.deleteLater()
        self._sim_running = False
        self.sim_start_btn.setEnabled(True)
        self.sim_stop_btn.setEnabled(False)
        self.sim_rate_spin.setEnabled(True)
        self.sim_log_checkbox.setEnabled(True)
        self.sim_log_dir_edit.setEnabled(True)
        self.sim_browse_btn.setEnabled(True)

    def handle_telemetry_sample(self, sample: TelemetryData) -> None:
        """Update all six telemetry readouts and time-series plots from a sample."""
        self.sim_banner.setVisible(sample.is_simulated or self._sim_running)
        if self._t0 is None:
            self._t0 = sample.timestamp

        values = {name: float(getattr(sample, name)) for name in _TELEMETRY_FIELDS}
        self._buffer.append_point(sample.timestamp, values)

        for name in _TELEMETRY_FIELDS:
            self.field_value_labels[name].setText(f"{values[name]:.4f}")
            ts, ys = self._buffer.get_series(name)
            self._curves[name].setData(ts - self._t0, ys)

    def clear_plots(self) -> None:
        """Clear telemetry plots, ring buffer, and readout values."""
        self._buffer.clear()
        self._t0 = None
        for name in _TELEMETRY_FIELDS:
            self._curves[name].setData([], [])
            self.field_value_labels[name].setText("--")
        if not self._sim_running:
            self.sim_banner.setVisible(False)

    def shutdown(self) -> None:
        """Stop both serial and simulation workers cleanly before window close."""
        if self._serial_worker is not None:
            self._serial_worker.stop()
            self._serial_worker.wait(3000)
            self._serial_worker = None
        if self._sim_worker is not None:
            self._sim_worker.stop()
            self._sim_worker.wait(3000)
            self._sim_worker = None


class TelemetryWindow(QMainWindow):
    """Defines the main window for the TPG Ground Station application."""

    def __init__(self) -> None:
        """Initialize the main window with separate Ground DAQ and Flight tabs."""
        super().__init__()
        self.setWindowTitle("TPG Ground Station")
        self.resize(1280, 820)
        self.setMinimumSize(960, 640)

        self.tabs = QTabWidget()
        self.ground_daq_tab = GroundDaqTab(self)
        self.flight_telemetry_tab = FlightTelemetryTab(self)
        self.tabs.addTab(self.ground_daq_tab, "Ground DAQ (LabJack T7)")
        self.tabs.addTab(self.flight_telemetry_tab, "Flight Telemetry (Avionics)")
        self.setCentralWidget(self.tabs)

        status_bar = QStatusBar(self)
        self.setStatusBar(status_bar)
        status_bar.showMessage("Ready")

        self.ground_daq_tab.status_message.connect(status_bar.showMessage)
        self.ground_daq_tab.error_message.connect(
            lambda msg: status_bar.showMessage(f"Error: {msg}")
        )
        self.flight_telemetry_tab.status_message.connect(status_bar.showMessage)
        self.flight_telemetry_tab.error_message.connect(
            lambda msg: status_bar.showMessage(f"Error: {msg}")
        )

    def handle_telemetry_sample(self, sample: TelemetryData) -> None:
        """Forward a :class:`TelemetryData` sample to the Flight Telemetry tab."""
        self.flight_telemetry_tab.handle_telemetry_sample(sample)

    def closeEvent(self, event) -> None:
        """Ensure background acquisition threads shut down before exit."""
        self.ground_daq_tab.shutdown()
        self.flight_telemetry_tab.shutdown()
        super().closeEvent(event)


def main() -> None:
    """Initialize and launch the TPG Ground Station UI application."""
    app = QApplication(sys.argv)
    win = TelemetryWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
