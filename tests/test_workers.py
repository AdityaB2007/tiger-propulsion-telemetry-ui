"""Unit tests for RollingTimeSeriesBuffer and background Qt workers."""

import csv
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from PySide6.QtCore import QCoreApplication

from daq import LabJackT7Streamer
from receiver import SerialReceiver, SerialReceiverError
from telemetry import DaqStreamBlock, DaqStreamConfig, TelemetryData
from workers import (
    DaqAcquisitionWorker,
    RollingTimeSeriesBuffer,
    SerialMonitorWorker,
    SimulatedTelemetryWorker,
)


class _FakeLjm:
    """Minimal fake LabJack LJM module for worker integration tests."""

    def __init__(
        self,
        stream_reads: list[tuple[list[float], int, int]],
        fail_read: Exception | None = None,
    ) -> None:
        self.stream_reads = list(stream_reads)
        self.fail_read = fail_read
        self.closed = False

    def openS(self, device_type: str, connection_type: str, identifier: str) -> int:
        return 7

    def getHandleInfo(self, handle: int) -> tuple[int, int, int, int, int, int]:
        return (7, 1, 470000001, 0, 502, 1040)

    def numberToIP(self, ip_int: int) -> str:
        return "0.0.0.0"

    def eWriteNames(
        self, handle: int, num_frames: int, names: list[str], values: list[float]
    ) -> None:
        return None

    def namesToAddresses(
        self, num_frames: int, names: list[str]
    ) -> tuple[list[int], list[int]]:
        return [int(name[3:]) * 2 for name in names], [3] * len(names)

    def eStreamStart(
        self,
        handle: int,
        scans_per_read: int,
        num_addresses: int,
        scan_list: list[int],
        scan_rate: float,
    ) -> float:
        return float(scan_rate)

    def eStreamRead(self, handle: int) -> tuple[list[float], int, int]:
        if self.fail_read is not None:
            raise self.fail_read
        return self.stream_reads.pop(0)

    def eStreamStop(self, handle: int) -> None:
        return None

    def close(self, handle: int) -> None:
        self.closed = True


class _WorkerTestCase(unittest.TestCase):
    """Base test case ensuring a QCoreApplication exists for QThread tests."""

    app: QCoreApplication

    @classmethod
    def setUpClass(cls) -> None:
        existing = QCoreApplication.instance()
        cls.app = existing if existing is not None else QCoreApplication([])

    def _run_and_wait(self, worker) -> None:
        self.assertTrue(worker.wait(5000), "Worker thread did not stop within timeout.")
        self.app.processEvents()


class TestRollingTimeSeriesBuffer(unittest.TestCase):
    """Tests for RollingTimeSeriesBuffer."""

    def test_partial_exact_wrap_and_oversized_block(self) -> None:
        """Buffer maintains chronological ordering across wrap-around and overflow."""
        buf = RollingTimeSeriesBuffer(("AIN0", "AIN1"), max_points=5)
        self.assertEqual(buf.channels, ("AIN0", "AIN1"))
        self.assertEqual(buf.capacity, 5)
        self.assertEqual(buf.size, 0)

        t_empty, v_empty = buf.get_series("AIN0")
        self.assertEqual(t_empty.size, 0)
        self.assertEqual(v_empty.size, 0)

        buf.append_block(
            np.array([0.0, 1.0, 2.0]),
            {"AIN0": np.array([10.0, 11.0, 12.0]), "AIN1": np.array([20.0, 21.0, 22.0])},
        )
        self.assertEqual(buf.size, 3)
        ts, vals = buf.get_series("AIN0")
        np.testing.assert_array_equal(ts, [0.0, 1.0, 2.0])
        np.testing.assert_array_equal(vals, [10.0, 11.0, 12.0])

        buf.append_block(
            np.array([3.0, 4.0]),
            {"AIN0": np.array([13.0, 14.0]), "AIN1": np.array([23.0, 24.0])},
        )
        self.assertEqual(buf.size, 5)
        ts, vals = buf.get_series("AIN0")
        np.testing.assert_array_equal(ts, [0.0, 1.0, 2.0, 3.0, 4.0])
        np.testing.assert_array_equal(vals, [10.0, 11.0, 12.0, 13.0, 14.0])

        buf.append_block(
            np.array([5.0, 6.0]),
            {"AIN0": np.array([15.0, 16.0]), "AIN1": np.array([25.0, 26.0])},
        )
        ts, vals = buf.get_series("AIN1")
        np.testing.assert_array_equal(ts, [2.0, 3.0, 4.0, 5.0, 6.0])
        np.testing.assert_array_equal(vals, [22.0, 23.0, 24.0, 25.0, 26.0])

        buf.append_point(7.0, {"AIN0": 17.0, "AIN1": 27.0})
        ts, vals = buf.get_series("AIN0")
        np.testing.assert_array_equal(ts, [3.0, 4.0, 5.0, 6.0, 7.0])
        np.testing.assert_array_equal(vals, [13.0, 14.0, 15.0, 16.0, 17.0])

        buf.append_block(
            np.arange(10.0, 18.0),
            {"AIN0": np.arange(100.0, 108.0), "AIN1": np.arange(200.0, 208.0)},
        )
        ts, vals = buf.get_series("AIN0")
        np.testing.assert_array_equal(ts, [13.0, 14.0, 15.0, 16.0, 17.0])
        np.testing.assert_array_equal(vals, [103.0, 104.0, 105.0, 106.0, 107.0])

        buf.clear()
        self.assertEqual(buf.size, 0)

    def test_validation_errors(self) -> None:
        """Invalid constructor args, missing channels, and mismatched shapes raise."""
        with self.assertRaises(TypeError):
            RollingTimeSeriesBuffer("AIN0", max_points=5)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            RollingTimeSeriesBuffer((), max_points=5)
        with self.assertRaises(ValueError):
            RollingTimeSeriesBuffer(("AIN0", "AIN0"), max_points=5)
        with self.assertRaises(ValueError):
            RollingTimeSeriesBuffer(("AIN0",), max_points=0)
        with self.assertRaises(TypeError):
            RollingTimeSeriesBuffer(("AIN0",), max_points=True)  # type: ignore[arg-type]

        buf = RollingTimeSeriesBuffer(("AIN0", "AIN1"), max_points=4)
        with self.assertRaises(KeyError):
            buf.get_series("AIN9")
        with self.assertRaises(KeyError):
            buf.append_point(0.0, {"AIN0": 1.0})
        with self.assertRaises(ValueError):
            buf.append_block(
                np.array([0.0, 1.0]),
                {"AIN0": np.array([1.0]), "AIN1": np.array([2.0, 3.0])},
            )
        self.assertEqual(buf.size, 0)


class TestDaqAcquisitionWorker(_WorkerTestCase):
    """Tests for DaqAcquisitionWorker in simulated and hardware modes."""

    def test_simulated_mode_emits_blocks_and_writes_csv(self) -> None:
        """Simulated worker emits blocks with is_simulated=True and logs cleanly."""
        cfg = DaqStreamConfig(
            channels=("AIN0", "AIN1"), scan_rate_hz=1000.0, scans_per_read=10
        )
        lock = threading.Lock()
        blocks: list[DaqStreamBlock] = []
        rates: list[float] = []
        log_stats: list[tuple[int, str]] = []
        errors: list[str] = []
        stopped_flag: list[bool] = []

        with self.assertRaises(ValueError):
            DaqAcquisitionWorker(cfg, simulate=True, streamer=LabJackT7Streamer())

        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "sim_daq.csv"
            worker = DaqAcquisitionWorker(
                cfg,
                simulate=True,
                log_path=log_path,
                sim_seed=5,
                sim_pace_interval_s=0.0,
                max_blocks=3,
            )
            worker.stream_started.connect(lambda r: rates.append(r))
            worker.block_ready.connect(lambda b: _append_locked(lock, blocks, b))
            worker.log_stats_updated.connect(lambda n, p: log_stats.append((n, p)))
            worker.error_occurred.connect(lambda msg: errors.append(msg))
            worker.stopped.connect(lambda: stopped_flag.append(True))

            worker.start()
            self._run_and_wait(worker)

            self.assertEqual(errors, [])
            self.assertEqual(rates, [1000.0])
            self.assertEqual(len(blocks), 3)
            self.assertTrue(all(b.is_simulated for b in blocks))
            self.assertEqual(log_stats[-1], (30, str(log_path)))
            self.assertEqual(stopped_flag, [True])

            lines = [
                line
                for line in log_path.read_text(encoding="utf-8").splitlines()
                if not line.startswith("#")
            ]
            rows = list(csv.DictReader(lines))
            self.assertEqual(len(rows), 30)

    def test_hardware_mode_with_fake_ljm_and_log_collision(self) -> None:
        """Hardware worker logs real blocks, handles missing LJM, errors, and collisions."""
        cfg = DaqStreamConfig(
            channels=("AIN0", "AIN1"), scan_rate_hz=500.0, scans_per_read=2
        )
        fake_ljm = _FakeLjm(
            stream_reads=[
                ([0.1, 1.1, 0.2, 1.2], 0, 0),
                ([0.3, 1.3, 0.4, 1.4], 1, 0),
            ]
        )
        hw_blocks: list[DaqStreamBlock] = []
        hw_errors: list[str] = []

        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "hw_daq.csv"
            worker = DaqAcquisitionWorker(
                cfg,
                simulate=False,
                log_path=log_path,
                streamer=LabJackT7Streamer(ljm_module=fake_ljm),
                max_blocks=2,
            )
            worker.block_ready.connect(lambda b: hw_blocks.append(b))
            worker.error_occurred.connect(lambda msg: hw_errors.append(msg))
            worker.start()
            self._run_and_wait(worker)

            self.assertEqual(hw_errors, [])
            self.assertEqual(len(hw_blocks), 2)
            self.assertTrue(all(not b.is_simulated for b in hw_blocks))
            self.assertTrue(fake_ljm.closed)
            self.assertIn("# is_simulated: false", log_path.read_text(encoding="utf-8"))

            # Pre-existing log file collision with overwrite_log=False
            existing = Path(tmpdir) / "exists.csv"
            existing.write_text("keep", encoding="utf-8")
            coll_errors: list[str] = []
            coll_stopped: list[bool] = []
            coll_worker = DaqAcquisitionWorker(
                cfg, simulate=True, log_path=existing, overwrite_log=False
            )
            coll_worker.error_occurred.connect(lambda msg: coll_errors.append(msg))
            coll_worker.stopped.connect(lambda: coll_stopped.append(True))
            coll_worker.start()
            self._run_and_wait(coll_worker)
            self.assertEqual(len(coll_errors), 1)
            self.assertEqual(coll_stopped, [True])
            self.assertEqual(existing.read_text(encoding="utf-8"), "keep")

        # Missing LJM library error
        unavail_errors: list[str] = []
        unavail_stopped: list[bool] = []
        unavail_worker = DaqAcquisitionWorker(cfg, simulate=False)
        unavail_worker.error_occurred.connect(lambda msg: unavail_errors.append(msg))
        unavail_worker.stopped.connect(lambda: unavail_stopped.append(True))
        with patch("daq.importlib.import_module", side_effect=OSError("no dll")):
            unavail_worker.start()
            self._run_and_wait(unavail_worker)
        self.assertEqual(len(unavail_errors), 1)
        self.assertIn("not available", unavail_errors[0])
        self.assertEqual(unavail_stopped, [True])

        # Mid-stream error still disconnects handle and emits stopped
        fail_ljm = _FakeLjm(stream_reads=[], fail_read=RuntimeError("USB dropped"))
        fail_errors: list[str] = []
        fail_stopped: list[bool] = []
        fail_worker = DaqAcquisitionWorker(
            cfg,
            simulate=False,
            streamer=LabJackT7Streamer(ljm_module=fail_ljm),
        )
        fail_worker.error_occurred.connect(lambda msg: fail_errors.append(msg))
        fail_worker.stopped.connect(lambda: fail_stopped.append(True))
        fail_worker.start()
        self._run_and_wait(fail_worker)
        self.assertEqual(len(fail_errors), 1)
        self.assertIn("USB dropped", fail_errors[0])
        self.assertTrue(fail_ljm.closed)
        self.assertEqual(fail_stopped, [True])


class TestSerialMonitorWorker(_WorkerTestCase):
    """Tests for SerialMonitorWorker."""

    def test_streams_bytes_until_stopped_and_closes(self) -> None:
        """Worker connects, forwards raw bytes, stops cleanly, and closes receiver."""
        fake_rx = MagicMock(spec=SerialReceiver)
        fake_rx.port = "TESTPORT"
        fake_rx.baudrate = 115200
        received: list[bytes] = []
        connected_info: list[tuple[str, int]] = []
        stopped_flag: list[bool] = []

        worker = SerialMonitorWorker("TESTPORT", 115200, receiver=fake_rx)
        reads = 0

        def _fake_read(max_bytes=None) -> bytes:
            nonlocal reads
            reads += 1
            if reads == 1:
                return b"abc"
            worker.stop()
            return b"xyz"

        fake_rx.read_data.side_effect = _fake_read
        worker.connected.connect(lambda p, b: connected_info.append((p, b)))
        worker.bytes_received.connect(lambda data: received.append(data))
        worker.stopped.connect(lambda: stopped_flag.append(True))

        worker.start()
        self._run_and_wait(worker)

        self.assertEqual(connected_info, [("TESTPORT", 115200)])
        self.assertEqual(received, [b"abc", b"xyz"])
        self.assertEqual(stopped_flag, [True])
        fake_rx.connect.assert_called_once()
        fake_rx.close.assert_called_once()

    def test_serial_error_emits_error_and_closes(self) -> None:
        """SerialReceiverError emits error_occurred, closes cleanly, and emits stopped."""
        fake_rx = MagicMock(spec=SerialReceiver)
        fake_rx.port = "TESTPORT"
        fake_rx.baudrate = 9600
        fake_rx.read_data.side_effect = SerialReceiverError("cable unplugged")
        errors: list[str] = []
        stopped_flag: list[bool] = []

        worker = SerialMonitorWorker("TESTPORT", 9600, receiver=fake_rx)
        worker.error_occurred.connect(lambda msg: errors.append(msg))
        worker.stopped.connect(lambda: stopped_flag.append(True))
        worker.start()
        self._run_and_wait(worker)

        self.assertEqual(errors, ["cable unplugged"])
        self.assertEqual(stopped_flag, [True])
        fake_rx.close.assert_called_once()


class TestSimulatedTelemetryWorker(_WorkerTestCase):
    """Tests for SimulatedTelemetryWorker."""

    def test_emits_labeled_samples_and_logs_csv(self) -> None:
        """Worker emits simulated samples, writes CSV metadata, and stops cleanly."""
        samples: list[TelemetryData] = []
        log_stats: list[tuple[int, str]] = []
        errors: list[str] = []
        stopped_flag: list[bool] = []

        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "sim_telem.csv"
            worker = SimulatedTelemetryWorker(
                rate_hz=2.0,
                log_path=log_path,
                seed=9,
                pace_interval_s=0.0,
                max_samples=4,
            )
            worker.sample_ready.connect(lambda s: samples.append(s))
            worker.log_stats_updated.connect(lambda n, p: log_stats.append((n, p)))
            worker.error_occurred.connect(lambda msg: errors.append(msg))
            worker.stopped.connect(lambda: stopped_flag.append(True))

            worker.start()
            self._run_and_wait(worker)

            self.assertEqual(errors, [])
            self.assertEqual(len(samples), 4)
            self.assertTrue(all(s.is_simulated for s in samples))
            self.assertEqual(log_stats[-1], (4, str(log_path)))
            self.assertEqual(stopped_flag, [True])
            self.assertIn("# is_simulated: true", log_path.read_text(encoding="utf-8"))

    def test_stop_interrupts_long_pace_wait(self) -> None:
        """stop() wakes the worker immediately during a long pacing interval."""
        first_seen = threading.Event()
        worker = SimulatedTelemetryWorker(rate_hz=1.0, pace_interval_s=10.0)
        worker.sample_ready.connect(lambda _s: first_seen.set())

        t0 = time.monotonic()
        worker.start()
        try:
            deadline = t0 + 2.0
            while not first_seen.is_set() and time.monotonic() < deadline:
                self.app.processEvents()
                time.sleep(0.01)
            self.assertTrue(first_seen.is_set())
        finally:
            worker.stop()
            self._run_and_wait(worker)
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 2.0)


def _append_locked(lock: threading.Lock, target: list, item: object) -> None:
    """Append an emitted item under lock."""
    with lock:
        target.append(item)


if __name__ == "__main__":
    unittest.main()
