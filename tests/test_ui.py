"""Offscreen PySide6 UI tests for TelemetryWindow, GroundDaqTab, and FlightTelemetryTab."""

from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from PySide6.QtWidgets import QApplication

from main import TelemetryWindow
from telemetry import TELEMETRY_FIELD_METADATA, TelemetryData


class TestTelemetryWindowUI(unittest.TestCase):
    app: QApplication

    @classmethod
    def setUpClass(cls) -> None:
        existing = QApplication.instance()
        cls.app = existing if existing is not None else QApplication([])

    def _pump_until(self, predicate, timeout_s: float = 4.0) -> bool:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            self.app.processEvents()
            if predicate():
                return True
            time.sleep(0.01)
        self.app.processEvents()
        return bool(predicate())

    def test_window_structure_and_dual_path_separation(self) -> None:
        win = TelemetryWindow()
        try:
            self.assertEqual(win.windowTitle(), "TPG Ground Station")
            self.assertEqual(win.tabs.count(), 2)
            self.assertEqual(win.tabs.tabText(0), "Ground DAQ (LabJack T7)")
            self.assertEqual(win.tabs.tabText(1), "Flight Telemetry (Avionics)")
        finally:
            win.close()

    def test_ground_daq_defaults_and_error_handling(self) -> None:
        win = TelemetryWindow()
        try:
            daq_tab = win.ground_daq_tab
            self.assertFalse(bool(daq_tab.source_combo.currentData()))
            self.assertIsNone(daq_tab.range_combo.currentData())
            range_values = [
                daq_tab.range_combo.itemData(i)
                for i in range(daq_tab.range_combo.count())
            ]
            self.assertEqual(range_values, [None, 10.0, 1.0, 0.1, 0.01])
            self.assertEqual(daq_tab.scan_rate_spin.value(), 1000.0)
            self.assertTrue(daq_tab.sim_banner.isHidden())

            # Zero channels selected
            for cb in daq_tab.channel_checks.values():
                cb.setChecked(False)
            daq_tab.start_stream()
            self.assertFalse(daq_tab.error_label.isHidden())
            self.assertIn("at least one analog channel", daq_tab.error_label.text())
            self.assertIsNone(daq_tab._worker)

            # Hardware mode when LJM is unavailable
            daq_tab.channel_checks["AIN0"].setChecked(True)
            with patch("daq.importlib.import_module", side_effect=OSError("no dll")):
                daq_tab.start_stream()
                self.assertTrue(
                    self._pump_until(lambda: daq_tab._worker is None, timeout_s=4.0)
                )
            self.assertFalse(daq_tab.error_label.isHidden())
            self.assertIn("not available", daq_tab.error_label.text())
        finally:
            win.close()

    def test_ground_daq_simulation_live_plot_and_csv_log(self) -> None:
        win = TelemetryWindow()
        try:
            daq_tab = win.ground_daq_tab
            with tempfile.TemporaryDirectory() as tmpdir:
                daq_tab.source_combo.setCurrentIndex(1)  # Simulation
                self.assertFalse(daq_tab.sim_banner.isHidden())
                daq_tab.log_checkbox.setChecked(True)
                daq_tab.log_dir_edit.setText(tmpdir)
                daq_tab.scans_per_read_spin.setValue(25)

                daq_tab.start_stream()
                self.assertTrue(
                    self._pump_until(lambda: daq_tab._total_scans >= 50, timeout_s=4.0)
                )
                self.assertNotEqual(daq_tab.readout_table.item(0, 1).text(), "--")
                x_data, y_data = daq_tab._curves["AIN0"].getData()
                self.assertGreaterEqual(len(x_data), 50)
                self.assertEqual(len(x_data), len(y_data))

                daq_tab.stop_stream()
                self.assertTrue(
                    self._pump_until(lambda: daq_tab._worker is None, timeout_s=4.0)
                )

                csv_files = list(Path(tmpdir).glob("*_SIMULATED_*.csv"))
                self.assertEqual(len(csv_files), 1)
                self.assertIn("# is_simulated: true", csv_files[0].read_text(encoding="utf-8"))
        finally:
            win.close()

    def test_flight_telemetry_metadata_serial_validation_and_sim_close(self) -> None:
        win = TelemetryWindow()
        try:
            ft_tab = win.flight_telemetry_tab
            for field_name, meta in TELEMETRY_FIELD_METADATA.items():
                unit_text = ft_tab.field_unit_labels[field_name].text()
                self.assertIn(meta.unit, unit_text)
                expected_tag = "Confirmed" if meta.unit_confirmed else "Unconfirmed"
                self.assertIn(expected_tag, unit_text)

            # Baud rate starts empty; missing port or baud shows error without crashing
            self.assertEqual(ft_tab.baud_edit.text(), "")
            ft_tab.port_combo.clear()
            ft_tab.port_combo.addItem("No serial ports detected", "")
            ft_tab.connect_serial()
            self.assertFalse(ft_tab.error_label.isHidden())
            self.assertIn("No serial port", ft_tab.error_label.text())

            ft_tab.port_combo.clear()
            ft_tab.port_combo.addItem("TESTPORT", "TESTPORT")
            ft_tab.connect_serial()
            self.assertIn("baud rate", ft_tab.error_label.text())

            # Direct hardware-tagged sample hides sim banner and updates readouts
            self.assertEqual(ft_tab.parachute_status_label.text(), "--")
            hw_sample = TelemetryData(
                pressure=101.25,
                temperature=24.5,
                battery_voltage=3.31,
                yaw=0.1,
                pitch=-0.05,
                roll=0.02,
                timestamp=1000.0,
                is_simulated=False,
                parachute_deployed=False,
            )
            win.handle_telemetry_sample(hw_sample)
            self.assertTrue(ft_tab.sim_banner.isHidden())
            self.assertEqual(ft_tab.field_value_labels["pressure"].text(), "101.2500")
            self.assertEqual(ft_tab.field_value_labels["battery_voltage"].text(), "3.3100")
            self.assertEqual(ft_tab.parachute_status_label.text(), "NOT DEPLOYED (LOW)")

            # Simulated sample shows sim banner and flips parachute indicator ON
            sim_sample = TelemetryData(
                100.0,
                25.0,
                3.29,
                0.2,
                0.0,
                -0.1,
                timestamp=1001.0,
                is_simulated=True,
                parachute_deployed=True,
            )
            ft_tab.handle_telemetry_sample(sim_sample)
            self.assertFalse(ft_tab.sim_banner.isHidden())
            self.assertEqual(ft_tab.parachute_status_label.text(), "DEPLOYED (HIGH)")

            # Start simulated telemetry + CSV logging, then close window while running
            with tempfile.TemporaryDirectory() as tmpdir:
                ft_tab.clear_plots()
                self.assertEqual(ft_tab.parachute_status_label.text(), "--")
                ft_tab.sim_rate_spin.setValue(10.0)
                ft_tab.sim_log_checkbox.setChecked(True)
                ft_tab.sim_log_dir_edit.setText(tmpdir)
                ft_tab.start_simulation()
                self.assertTrue(
                    self._pump_until(
                        lambda: ft_tab.field_value_labels["pressure"].text() != "--",
                        timeout_s=4.0,
                    )
                )
                self.assertFalse(ft_tab.sim_banner.isHidden())
                win.close()
                self.assertIsNone(ft_tab._sim_worker)
                csv_files = list(Path(tmpdir).glob("*_SIMULATED_*.csv"))
                self.assertEqual(len(csv_files), 1)
                self.assertIn("# is_simulated: true", csv_files[0].read_text(encoding="utf-8"))
        finally:
            win.close()


if __name__ == "__main__":
    unittest.main()
