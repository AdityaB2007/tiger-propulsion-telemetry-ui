"""Unit tests for telemetry/DAQ data models and SerialReceiver."""

import inspect
import math
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import serial

from receiver import (
    SerialPortInfo,
    SerialReceiver,
    SerialReceiverError,
    list_available_ports,
)
from telemetry import (
    DaqStreamBlock,
    DaqStreamConfig,
    LABJACK_T7_ANALOG_CHANNELS,
    LABJACK_T7_PROPOSED_SCAN_RATE_HZ,
    TELEMETRY_FIELD_METADATA,
    TelemetryData,
)


class TestTelemetryData(unittest.TestCase):
    """Tests for TelemetryData and TELEMETRY_FIELD_METADATA."""

    def test_positional_six_arg_compatibility(self) -> None:
        """Six positional arguments remain valid with safe defaults."""
        sample = TelemetryData(101.3, 25.0, 3.3, 0.1, -0.2, 0.05)
        self.assertEqual(sample.pressure, 101.3)
        self.assertEqual(sample.temperature, 25.0)
        self.assertEqual(sample.battery_voltage, 3.3)
        self.assertEqual(sample.yaw, 0.1)
        self.assertEqual(sample.pitch, -0.2)
        self.assertEqual(sample.roll, 0.05)
        self.assertTrue(math.isfinite(sample.timestamp))
        self.assertFalse(sample.is_simulated)

    def test_explicit_timestamp_and_simulation_flag(self) -> None:
        """Explicit timestamp and simulation isolation flag are preserved."""
        sample = TelemetryData(
            pressure=100.0,
            temperature=20.0,
            battery_voltage=3.25,
            yaw=0.0,
            pitch=0.0,
            roll=0.0,
            timestamp=1234.5,
            is_simulated=True,
        )
        self.assertEqual(sample.timestamp, 1234.5)
        self.assertTrue(sample.is_simulated)
        self.assertEqual(
            sample.to_dict(),
            {
                "pressure": 100.0,
                "temperature": 20.0,
                "battery_voltage": 3.25,
                "yaw": 0.0,
                "pitch": 0.0,
                "roll": 0.0,
                "timestamp": 1234.5,
                "is_simulated": True,
            },
        )

    def test_rejects_non_finite_and_bool_values(self) -> None:
        """NaN, inf, and bool values are explicitly rejected."""
        with self.assertRaises(ValueError):
            TelemetryData(float("nan"), 0.0, 3.3, 0.0, 0.0, 0.0)
        with self.assertRaises(ValueError):
            TelemetryData(0.0, float("inf"), 3.3, 0.0, 0.0, 0.0)
        with self.assertRaises(ValueError):
            TelemetryData(0.0, 0.0, 3.3, 0.0, 0.0, 0.0, timestamp=float("-inf"))
        with self.assertRaises(TypeError):
            TelemetryData(True, 0.0, 3.3, 0.0, 0.0, 0.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            TelemetryData(0.0, 0.0, 3.3, 0.0, 0.0, 0.0, is_simulated=1)  # type: ignore[arg-type]

    def test_metadata_documents_sources_and_provisional_units(self) -> None:
        """Metadata covers all six fields with documented confirmation status."""
        expected_fields = {
            "pressure",
            "temperature",
            "battery_voltage",
            "yaw",
            "pitch",
            "roll",
        }
        self.assertEqual(set(TELEMETRY_FIELD_METADATA.keys()), expected_fields)

        for axis in ("yaw", "pitch", "roll"):
            meta = TELEMETRY_FIELD_METADATA[axis]
            self.assertEqual(meta.unit, "rad (provisional)")
            self.assertFalse(meta.unit_confirmed)
            self.assertEqual(meta.source_path, "flight_avionics")

        self.assertFalse(TELEMETRY_FIELD_METADATA["pressure"].unit_confirmed)
        self.assertEqual(TELEMETRY_FIELD_METADATA["pressure"].source_path, "unconfirmed")
        self.assertFalse(TELEMETRY_FIELD_METADATA["temperature"].unit_confirmed)
        self.assertEqual(TELEMETRY_FIELD_METADATA["temperature"].source_path, "unconfirmed")

        batt = TELEMETRY_FIELD_METADATA["battery_voltage"]
        self.assertEqual(batt.unit, "V")
        self.assertTrue(batt.unit_confirmed)
        self.assertEqual(batt.source_path, "flight_avionics")


class TestGroundDaqModels(unittest.TestCase):
    """Tests for LabJack T7 DaqStreamConfig and DaqStreamBlock."""

    def test_pdr_constants(self) -> None:
        """PDR hardware constants expose AIN0..AIN13 and proposed 1 kHz rate."""
        self.assertEqual(len(LABJACK_T7_ANALOG_CHANNELS), 14)
        self.assertEqual(LABJACK_T7_ANALOG_CHANNELS[0], "AIN0")
        self.assertEqual(LABJACK_T7_ANALOG_CHANNELS[-1], "AIN13")
        self.assertEqual(LABJACK_T7_PROPOSED_SCAN_RATE_HZ, 1000.0)

    def test_valid_stream_config(self) -> None:
        """Valid T7 configuration normalizes channels and preserves explicit labels."""
        labels = {"AIN0": "Load Cell (unassigned)"}
        cfg = DaqStreamConfig(
            channels=("AIN0", "AIN1"),
            scan_rate_hz=1000.0,
            scans_per_read=50,
            input_range_v=10.0,
            channel_labels=labels,
        )
        labels["AIN0"] = "mutated"
        self.assertEqual(cfg.channels, ("AIN0", "AIN1"))
        self.assertEqual(cfg.channel_labels["AIN0"], "Load Cell (unassigned)")
        self.assertEqual(cfg.input_range_v, 10.0)

    def test_invalid_stream_config_rejected(self) -> None:
        """Invalid channels, duplicates, scan rate, block size, range, or labels raise."""
        with self.assertRaises(ValueError):
            DaqStreamConfig(channels=(), scan_rate_hz=1000.0, scans_per_read=10)
        with self.assertRaises(TypeError):
            DaqStreamConfig(channels="AIN0", scan_rate_hz=1000.0, scans_per_read=10)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            DaqStreamConfig(channels=("AIN0", "AIN0"), scan_rate_hz=1000.0, scans_per_read=10)
        with self.assertRaises(ValueError):
            DaqStreamConfig(channels=("AIN14",), scan_rate_hz=1000.0, scans_per_read=10)
        with self.assertRaises(ValueError):
            DaqStreamConfig(channels=("AIN0",), scan_rate_hz=0.0, scans_per_read=10)
        with self.assertRaises(ValueError):
            DaqStreamConfig(channels=("AIN0",), scan_rate_hz=float("nan"), scans_per_read=10)
        with self.assertRaises(ValueError):
            DaqStreamConfig(channels=("AIN0",), scan_rate_hz=1000.0, scans_per_read=0)
        with self.assertRaises(TypeError):
            DaqStreamConfig(channels=("AIN0",), scan_rate_hz=1000.0, scans_per_read=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            DaqStreamConfig(
                channels=("AIN0",), scan_rate_hz=1000.0, scans_per_read=10, input_range_v=-5.0
            )
        with self.assertRaises(ValueError):
            DaqStreamConfig(
                channels=("AIN0",),
                scan_rate_hz=1000.0,
                scans_per_read=10,
                channel_labels={"AIN1": "Not configured"},
            )

    def test_valid_stream_block_preserves_raw_voltages_and_sentinel(self) -> None:
        """Valid block coerces arrays to float64 and retains LabJack -9999.0 sentinel."""
        block = DaqStreamBlock(
            timestamps=[0.0, 0.001, 0.002],  # type: ignore[arg-type]
            voltages={"AIN0": [0.5, 1.0, -9999.0], "AIN1": [2.5, 2.5, 2.5]},  # type: ignore[dict-item]
            scan_rate_hz=1000.0,
        )
        self.assertEqual(block.timestamps.dtype, np.float64)
        self.assertEqual(block.voltages["AIN0"].dtype, np.float64)
        self.assertEqual(block.scan_count, 3)
        self.assertEqual(block.channel_names, ("AIN0", "AIN1"))
        self.assertEqual(block.voltages["AIN0"][2], -9999.0)
        self.assertEqual(block.unit, "V")
        self.assertEqual(block.time_base, "unix_epoch")
        self.assertFalse(block.is_simulated)

    def test_invalid_stream_block_rejected(self) -> None:
        """Mismatched lengths, non-1D arrays, NaN/inf, unknown channels, and bad backlogs raise."""
        with self.assertRaises(ValueError):
            DaqStreamBlock(
                timestamps=np.array([0.0, 0.001]),
                voltages={"AIN0": np.array([1.0])},
                scan_rate_hz=1000.0,
            )
        with self.assertRaises(ValueError):
            DaqStreamBlock(
                timestamps=np.array([[0.0, 0.001]]),
                voltages={"AIN0": np.array([1.0, 2.0])},
                scan_rate_hz=1000.0,
            )
        with self.assertRaises(ValueError):
            DaqStreamBlock(
                timestamps=np.array([0.0, 0.001]),
                voltages={"AIN0": np.array([1.0, float("nan")])},
                scan_rate_hz=1000.0,
            )
        with self.assertRaises(ValueError):
            DaqStreamBlock(
                timestamps=np.array([0.0, 0.001]),
                voltages={"AIN0": np.array([1.0, float("inf")])},
                scan_rate_hz=1000.0,
            )
        with self.assertRaises(ValueError):
            DaqStreamBlock(
                timestamps=np.array([0.0, 0.001]),
                voltages={"AIN14": np.array([1.0, 2.0])},
                scan_rate_hz=1000.0,
            )
        with self.assertRaises(ValueError):
            DaqStreamBlock(
                timestamps=np.array([0.0, 0.001]),
                voltages={"AIN0": np.array([1.0, 2.0])},
                scan_rate_hz=1000.0,
                device_backlog=-1,
            )
        with self.assertRaises(ValueError):
            DaqStreamBlock(
                timestamps=np.array([0.0, 0.001]),
                voltages={},
                scan_rate_hz=1000.0,
            )


class TestSerialReceiver(unittest.TestCase):
    """Tests for SerialReceiver and serial port discovery."""

    def test_methods_are_bound_on_class_regression(self) -> None:
        """Regression test: connect, read_data, and close must be methods on SerialReceiver."""
        for method_name in ("connect", "read_data", "close"):
            self.assertTrue(hasattr(SerialReceiver, method_name))
            self.assertTrue(inspect.isfunction(getattr(SerialReceiver, method_name)))

    def test_init_validation(self) -> None:
        """Invalid port, baudrate, or timeout values raise ValueError."""
        with self.assertRaises(ValueError):
            SerialReceiver("", 9600)
        with self.assertRaises(ValueError):
            SerialReceiver("   ", 9600)
        with self.assertRaises(ValueError):
            SerialReceiver("TESTPORT", 0)
        with self.assertRaises(ValueError):
            SerialReceiver("TESTPORT", -115200)
        with self.assertRaises(ValueError):
            SerialReceiver("TESTPORT", True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            SerialReceiver("TESTPORT", 9600, timeout=-0.1)
        with self.assertRaises(ValueError):
            SerialReceiver("TESTPORT", 9600, timeout=float("nan"))

    def test_connect_read_close_and_context_manager(self) -> None:
        """Happy-path lifecycle reads waiting bytes, falls back to 1 byte, and caps max_bytes."""
        fake_conn = MagicMock()
        fake_conn.is_open = True
        fake_conn.in_waiting = 5
        fake_conn.read.side_effect = [b"hello", b"ab", b"x"]

        with patch("receiver.serial.Serial", return_value=fake_conn) as serial_cls:
            with SerialReceiver("TESTPORT", 115200, timeout=0.5) as rx:
                serial_cls.assert_called_once_with(port="TESTPORT", baudrate=115200, timeout=0.5)
                self.assertTrue(rx.is_connected)

                with self.assertRaises(SerialReceiverError):
                    rx.connect()

                self.assertEqual(rx.read_data(), b"hello")
                fake_conn.read.assert_called_with(5)

                self.assertEqual(rx.read_data(max_bytes=2), b"ab")
                fake_conn.read.assert_called_with(2)

                fake_conn.in_waiting = 0
                self.assertEqual(rx.read_data(), b"x")
                fake_conn.read.assert_called_with(1)

                with self.assertRaises(ValueError):
                    rx.read_data(max_bytes=0)

            fake_conn.close.assert_called_once()
            self.assertFalse(rx.is_connected)
            self.assertIsNone(rx.connection)

    def test_read_when_disconnected_raises(self) -> None:
        """Reading before connecting raises SerialReceiverError."""
        rx = SerialReceiver("TESTPORT", 9600)
        with self.assertRaises(SerialReceiverError):
            rx.read_data()

    def test_serial_exceptions_are_wrapped_and_close_clears_handle(self) -> None:
        """serial.SerialException is wrapped into SerialReceiverError and clears handle."""
        rx = SerialReceiver("TESTPORT", 9600)
        with patch("receiver.serial.Serial", side_effect=serial.SerialException("no port")):
            with self.assertRaises(SerialReceiverError):
                rx.connect()
        self.assertIsNone(rx.connection)

        fake_conn = MagicMock()
        fake_conn.is_open = True
        fake_conn.in_waiting = 4
        fake_conn.read.side_effect = serial.SerialException("read failed")
        fake_conn.close.side_effect = serial.SerialException("close failed")

        with patch("receiver.serial.Serial", return_value=fake_conn):
            rx.connect()
            with self.assertRaises(SerialReceiverError):
                rx.read_data()
            with self.assertRaises(SerialReceiverError):
                rx.close()
        self.assertIsNone(rx.connection)
        self.assertFalse(rx.is_connected)

    def test_list_available_ports_sorted(self) -> None:
        """OS serial port discovery returns sorted SerialPortInfo records."""
        mock_ports = [
            SimpleNamespace(device="COM9", description="Port Nine", hwid="USB\\VID_2"),
            SimpleNamespace(device="COM3", description=None, hwid="USB\\VID_1"),
        ]
        with patch("receiver.list_ports.comports", return_value=mock_ports):
            result = list_available_ports()

        self.assertEqual(
            result,
            [
                SerialPortInfo(device="COM3", description="", hwid="USB\\VID_1"),
                SerialPortInfo(device="COM9", description="Port Nine", hwid="USB\\VID_2"),
            ],
        )


if __name__ == "__main__":
    unittest.main()
