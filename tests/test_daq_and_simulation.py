"""Unit tests for LabJack T7 stream adapter and isolated simulation sources."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from daq import (
    DaqAcquisitionError,
    LabJackDeviceInfo,
    LabJackT7Streamer,
    LabJackUnavailableError,
    is_ljm_available,
)
from logger import DataLoggerError, GroundDaqCsvLogger, TelemetryCsvLogger
from simulation import SimulatedDaqStreamer, SimulatedTelemetrySource
from telemetry import DaqStreamConfig


class _FakeLjm:
    """Minimal fake matching the LabJack LJM calls used by LabJackT7Streamer."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[object, ...]]] = []
        self.handle_to_return = 42
        self.actual_rate_to_return = 1000.0
        self.stream_reads: list[tuple[list[float], int, int]] = []
        self.fail_on: dict[str, Exception] = {}

    def _maybe_fail(self, name: str) -> None:
        if name in self.fail_on:
            raise self.fail_on[name]

    def openS(self, device_type: str, connection_type: str, identifier: str) -> int:
        self.calls.append(("openS", (device_type, connection_type, identifier)))
        self._maybe_fail("openS")
        return self.handle_to_return

    def getHandleInfo(self, handle: int) -> tuple[int, int, int, int, int, int]:
        self.calls.append(("getHandleInfo", (handle,)))
        self._maybe_fail("getHandleInfo")
        return (7, 1, 470012345, 0x0A000005, 502, 1040)

    def numberToIP(self, ip_int: int) -> str:
        self.calls.append(("numberToIP", (ip_int,)))
        return ".".join(str((ip_int >> shift) & 0xFF) for shift in (24, 16, 8, 0))

    def eWriteNames(
        self, handle: int, num_frames: int, names: list[str], values: list[float]
    ) -> None:
        self.calls.append(("eWriteNames", (handle, num_frames, list(names), list(values))))
        self._maybe_fail("eWriteNames")

    def namesToAddresses(
        self, num_frames: int, names: list[str]
    ) -> tuple[list[int], list[int]]:
        self.calls.append(("namesToAddresses", (num_frames, list(names))))
        self._maybe_fail("namesToAddresses")
        addresses = [int(name[3:]) * 2 for name in names]
        data_types = [3] * len(names)
        return addresses, data_types

    def eStreamStart(
        self,
        handle: int,
        scans_per_read: int,
        num_addresses: int,
        scan_list: list[int],
        scan_rate: float,
    ) -> float:
        self.calls.append(
            ("eStreamStart", (handle, scans_per_read, num_addresses, list(scan_list), scan_rate))
        )
        self._maybe_fail("eStreamStart")
        return self.actual_rate_to_return

    def eStreamRead(self, handle: int) -> tuple[list[float], int, int]:
        self.calls.append(("eStreamRead", (handle,)))
        self._maybe_fail("eStreamRead")
        return self.stream_reads.pop(0)

    def eStreamStop(self, handle: int) -> None:
        self.calls.append(("eStreamStop", (handle,)))
        self._maybe_fail("eStreamStop")

    def close(self, handle: int) -> None:
        self.calls.append(("close", (handle,)))
        self._maybe_fail("close")


class TestLabJackAvailability(unittest.TestCase):
    """Tests for lazy labjack.ljm availability detection."""

    def test_is_ljm_available_handles_missing_and_present(self) -> None:
        """Returns False on ImportError/OSError and True when importable."""
        with patch("daq.importlib.import_module", side_effect=ImportError("no module")):
            self.assertFalse(is_ljm_available())
        with patch("daq.importlib.import_module", side_effect=OSError("no dll")):
            self.assertFalse(is_ljm_available())
        with patch("daq.importlib.import_module", return_value=object()):
            self.assertTrue(is_ljm_available())

    def test_connect_raises_unavailable_when_ljm_missing(self) -> None:
        """connect() raises LabJackUnavailableError when LJM cannot load."""
        streamer = LabJackT7Streamer()
        with patch("daq.importlib.import_module", side_effect=OSError("LabJackM.dll missing")):
            with self.assertRaises(LabJackUnavailableError):
                streamer.connect()
        self.assertFalse(streamer.is_connected)


class TestLabJackT7Streamer(unittest.TestCase):
    """Tests for LabJackT7Streamer lifecycle, de-interleaving, and error handling."""

    def test_init_validation(self) -> None:
        """Invalid connection_type or identifier raises ValueError."""
        with self.assertRaises(ValueError):
            LabJackT7Streamer(connection_type="SERIAL")
        with self.assertRaises(ValueError):
            LabJackT7Streamer(connection_type=123)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            LabJackT7Streamer(identifier="   ")

    def test_connect_and_duplicate_connect(self) -> None:
        """connect() returns LabJackDeviceInfo with IP and rejects duplicate connect."""
        fake_ljm = _FakeLjm()
        daq = LabJackT7Streamer(connection_type="usb", identifier="470012345", ljm_module=fake_ljm)
        info = daq.connect()
        self.assertEqual(
            info,
            LabJackDeviceInfo(
                device_type=7,
                connection_type=1,
                serial_number=470012345,
                ip_address="10.0.0.5",
                port=502,
                max_bytes_per_mb=1040,
            ),
        )
        self.assertTrue(daq.is_connected)
        self.assertEqual(daq.device_info, info)
        self.assertEqual(fake_ljm.calls[0], ("openS", ("T7", "USB", "470012345")))

        with self.assertRaises(DaqAcquisitionError):
            daq.connect()

        daq.disconnect()
        self.assertFalse(daq.is_connected)
        self.assertIsNone(daq.device_info)

    def test_start_stream_writes_range_only_when_specified(self) -> None:
        """AIN#_RANGE registers are written iff input_range_v is provided."""
        cfg_no_range = DaqStreamConfig(
            channels=("AIN0", "AIN3"), scan_rate_hz=1000.0, scans_per_read=2
        )
        cfg_with_range = DaqStreamConfig(
            channels=("AIN0", "AIN3"),
            scan_rate_hz=1000.0,
            scans_per_read=2,
            input_range_v=5.0,
        )

        fake_ljm = _FakeLjm()
        with LabJackT7Streamer(ljm_module=fake_ljm) as daq:
            rate = daq.start_stream(cfg_no_range)
            self.assertEqual(rate, 1000.0)
            write_call = next(c for c in fake_ljm.calls if c[0] == "eWriteNames")
            self.assertEqual(
                write_call[1],
                (42, 2, ["STREAM_TRIGGER_INDEX", "STREAM_CLOCK_SOURCE"], [0, 0]),
            )
            daq.stop_stream()

            fake_ljm.calls.clear()
            daq.start_stream(cfg_with_range)
            write_call = next(c for c in fake_ljm.calls if c[0] == "eWriteNames")
            self.assertEqual(
                write_call[1],
                (
                    42,
                    4,
                    ["STREAM_TRIGGER_INDEX", "STREAM_CLOCK_SOURCE", "AIN0_RANGE", "AIN3_RANGE"],
                    [0, 0, 5.0, 5.0],
                ),
            )

    def test_read_block_deinterleaves_multiple_blocks_and_preserves_sentinel(self) -> None:
        """De-interleaves scans across blocks, keeps -9999.0 sentinel, and spaces timestamps."""
        fake_ljm = _FakeLjm()
        fake_ljm.actual_rate_to_return = 500.0
        fake_ljm.stream_reads = [
            ([0.1, 1.1, 0.2, 1.2, -9999.0, 1.3], 4, 2),
            ([0.4, 1.4, 0.5, 1.5, 0.6, 1.6], 0, 1),
        ]
        config = DaqStreamConfig(
            channels=("AIN0", "AIN2"), scan_rate_hz=500.0, scans_per_read=3
        )

        with LabJackT7Streamer(ljm_module=fake_ljm) as daq:
            actual_rate = daq.start_stream(config)
            self.assertEqual(actual_rate, 500.0)
            self.assertEqual(daq.actual_scan_rate_hz, 500.0)
            self.assertEqual(daq.config, config)

            b1 = daq.read_block()
            b2 = daq.read_block()

        np.testing.assert_array_equal(b1.voltages["AIN0"], np.array([0.1, 0.2, -9999.0]))
        np.testing.assert_array_equal(b1.voltages["AIN2"], np.array([1.1, 1.2, 1.3]))
        self.assertEqual(b1.device_backlog, 4)
        self.assertEqual(b1.ljm_backlog, 2)
        self.assertEqual(b1.unit, "V")
        self.assertFalse(b1.is_simulated)

        np.testing.assert_array_equal(b2.voltages["AIN0"], np.array([0.4, 0.5, 0.6]))
        np.testing.assert_array_equal(b2.voltages["AIN2"], np.array([1.4, 1.5, 1.6]))

        all_ts = np.concatenate([b1.timestamps, b2.timestamps])
        # Unix epoch (~1.8e9 s) has float64 ULP ~2.4e-7 s; allow 1 us tolerance.
        np.testing.assert_allclose(np.diff(all_ts), 1.0 / 500.0, atol=1e-6)

        call_names = [name for name, _ in fake_ljm.calls]
        self.assertIn("eStreamStop", call_names)
        self.assertIn("close", call_names)

    def test_state_guards_and_malformed_read(self) -> None:
        """Guards reject out-of-state calls and mismatched eStreamRead buffer lengths."""
        fake_ljm = _FakeLjm()
        config = DaqStreamConfig(
            channels=("AIN0", "AIN1"), scan_rate_hz=1000.0, scans_per_read=2
        )
        daq = LabJackT7Streamer(ljm_module=fake_ljm)

        with self.assertRaises(DaqAcquisitionError):
            daq.start_stream(config)
        with self.assertRaises(DaqAcquisitionError):
            daq.read_block()

        daq.connect()
        with self.assertRaises(TypeError):
            daq.start_stream("not a config")  # type: ignore[arg-type]
        with self.assertRaises(DaqAcquisitionError):
            daq.read_block()

        daq.start_stream(config)
        with self.assertRaises(DaqAcquisitionError):
            daq.start_stream(config)

        fake_ljm.stream_reads = [([0.1, 0.2, 0.3], 0, 0)]
        with self.assertRaises(DaqAcquisitionError):
            daq.read_block()

        daq.disconnect()

    def test_ljm_errors_wrapped_and_disconnect_still_closes_handle(self) -> None:
        """LJM failures wrap cleanly into DaqAcquisitionError with safe cleanup."""
        bad_open = _FakeLjm()
        bad_open.fail_on["openS"] = RuntimeError("device not found")
        daq_open = LabJackT7Streamer(ljm_module=bad_open)
        with self.assertRaises(DaqAcquisitionError):
            daq_open.connect()
        self.assertFalse(daq_open.is_connected)

        bad_info = _FakeLjm()
        bad_info.fail_on["getHandleInfo"] = RuntimeError("bad handle")
        daq_info = LabJackT7Streamer(ljm_module=bad_info)
        with self.assertRaises(DaqAcquisitionError):
            daq_info.connect()
        self.assertIn(("close", (42,)), bad_info.calls)
        self.assertFalse(daq_info.is_connected)

        bad_write = _FakeLjm()
        bad_write.fail_on["eWriteNames"] = RuntimeError("write failed")
        cfg = DaqStreamConfig(channels=("AIN0",), scan_rate_hz=1000.0, scans_per_read=2)
        daq_write = LabJackT7Streamer(ljm_module=bad_write)
        daq_write.connect()
        with self.assertRaises(DaqAcquisitionError):
            daq_write.start_stream(cfg)
        self.assertFalse(daq_write.is_streaming)
        daq_write.disconnect()

        bad_stop_and_read = _FakeLjm()
        daq = LabJackT7Streamer(ljm_module=bad_stop_and_read)
        daq.connect()
        daq.start_stream(cfg)
        bad_stop_and_read.fail_on["eStreamRead"] = RuntimeError("read failed")
        with self.assertRaises(DaqAcquisitionError):
            daq.read_block()

        bad_stop_and_read.fail_on["eStreamStop"] = RuntimeError("stop failed")
        with self.assertRaises(DaqAcquisitionError):
            daq.disconnect()
        self.assertIn(("close", (42,)), bad_stop_and_read.calls)
        self.assertFalse(daq.is_streaming)
        self.assertFalse(daq.is_connected)

        bad_close = _FakeLjm()
        daq_close = LabJackT7Streamer(ljm_module=bad_close)
        daq_close.connect()
        bad_close.fail_on["close"] = RuntimeError("close failed")
        with self.assertRaises(DaqAcquisitionError):
            daq_close.disconnect()
        self.assertFalse(daq_close.is_connected)


class TestSimulationSourcesAndIsolation(unittest.TestCase):
    """Tests for SimulatedDaqStreamer, SimulatedTelemetrySource, and log isolation."""

    def test_simulated_daq_streamer_deterministic_and_labeled(self) -> None:
        """SimulatedDaqStreamer emits deterministic, bounded, simulated blocks."""
        config = DaqStreamConfig(
            channels=("AIN0", "AIN1"), scan_rate_hz=1000.0, scans_per_read=25
        )
        sim_a = SimulatedDaqStreamer(config, seed=7)
        with self.assertRaises(RuntimeError):
            sim_a.read_block()

        with sim_a:
            block_a1 = sim_a.read_block()
            block_a2 = sim_a.read_block()
        self.assertFalse(sim_a.is_streaming)

        with SimulatedDaqStreamer(config, seed=7) as sim_b:
            block_b1 = sim_b.read_block()

        self.assertTrue(block_a1.is_simulated)
        self.assertTrue(block_a2.is_simulated)
        self.assertEqual(block_a1.scan_count, 25)
        self.assertEqual(block_a1.unit, "V")
        np.testing.assert_array_equal(block_a1.voltages["AIN0"], block_b1.voltages["AIN0"])
        all_ts = np.concatenate([block_a1.timestamps, block_a2.timestamps])
        # Unix epoch (~1.8e9 s) has float64 ULP ~2.4e-7 s; allow 1 us tolerance.
        np.testing.assert_allclose(np.diff(all_ts), 0.001, atol=1e-6)

    def test_simulated_telemetry_source_deterministic_and_labeled(self) -> None:
        """SimulatedTelemetrySource validates rate_hz, resets cleanly, and sets is_simulated."""
        with self.assertRaises(ValueError):
            SimulatedTelemetrySource(rate_hz=0.0)
        with self.assertRaises(ValueError):
            SimulatedTelemetrySource(rate_hz=float("nan"))
        with self.assertRaises(TypeError):
            SimulatedTelemetrySource(rate_hz=True)  # type: ignore[arg-type]

        src_a = SimulatedTelemetrySource(rate_hz=2.0, seed=11)
        src_b = SimulatedTelemetrySource(rate_hz=2.0, seed=11)
        s1 = src_a.next_sample()
        s2 = src_a.next_sample()
        sb1 = src_b.next_sample()

        self.assertTrue(s1.is_simulated)
        self.assertTrue(s2.is_simulated)
        self.assertAlmostEqual(s2.timestamp - s1.timestamp, 0.5)
        self.assertEqual(s1.pressure, sb1.pressure)
        self.assertEqual(s1.yaw, sb1.yaw)

        src_a.reset()
        s_reset = src_a.next_sample()
        self.assertTrue(s_reset.is_simulated)

    def test_simulated_outputs_isolated_by_csv_loggers(self) -> None:
        """Simulated data logs under is_simulated=True and is rejected by hardware loggers."""
        config = DaqStreamConfig(
            channels=("AIN0", "AIN1"), scan_rate_hz=1000.0, scans_per_read=10
        )
        with SimulatedDaqStreamer(config, seed=3) as sim_daq:
            sim_block = sim_daq.read_block()
        sim_sample = SimulatedTelemetrySource(rate_hz=1.0, seed=3).next_sample()

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            with GroundDaqCsvLogger(out_dir / "daq_sim.csv", config, is_simulated=True) as log:
                self.assertEqual(log.write_block(sim_block), 10)
            with GroundDaqCsvLogger(out_dir / "daq_hw.csv", config, is_simulated=False) as log:
                with self.assertRaises(DataLoggerError):
                    log.write_block(sim_block)

            with TelemetryCsvLogger(out_dir / "telem_sim.csv", is_simulated=True) as log:
                log.write_sample(sim_sample)
                self.assertEqual(log.rows_written, 1)
            with TelemetryCsvLogger(out_dir / "telem_hw.csv", is_simulated=False) as log:
                with self.assertRaises(DataLoggerError):
                    log.write_sample(sim_sample)


if __name__ == "__main__":
    unittest.main()
