"""Unit tests for raw CSV loggers and log-path helpers."""

import csv
from datetime import datetime, timedelta, timezone
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock

import numpy as np

from logger import (
    DataLoggerError,
    GroundDaqCsvLogger,
    TelemetryCsvLogger,
    build_log_path,
)
from telemetry import DaqStreamBlock, DaqStreamConfig, TelemetryData


def _split_comments_and_csv(path: Path) -> tuple[list[str], list[dict[str, str]], list[str]]:
    """Read a metadata-prefixed CSV file into comments, rows, and raw data lines."""
    raw_text = path.read_text(encoding="utf-8")
    lines = raw_text.splitlines()
    comments = [line for line in lines if line.startswith("#")]
    data_lines = [line for line in lines if not line.startswith("#")]
    rows = list(csv.DictReader(data_lines))
    return comments, rows, data_lines


class TestBuildLogPath(unittest.TestCase):
    """Tests for build_log_path filename formatting and validation."""

    def test_hardware_and_simulated_paths(self) -> None:
        """Simulated runs include _SIMULATED tag; aware timestamps convert to UTC."""
        ts = datetime(2026, 12, 19, 14, 5, 6, tzinfo=timezone(timedelta(hours=-6)))
        hw = build_log_path("logs", "ground_daq", is_simulated=False, timestamp_utc=ts)
        sim = build_log_path("logs", "ground daq/test!", is_simulated=True, timestamp_utc=ts)

        self.assertEqual(hw, Path("logs") / "ground_daq_20261219_200506.csv")
        self.assertEqual(sim, Path("logs") / "ground_daq_test_SIMULATED_20261219_200506.csv")

    def test_naive_timestamp_treated_as_utc(self) -> None:
        """Naive datetime is formatted directly as UTC."""
        ts = datetime(2026, 12, 19, 8, 9, 10)
        path = build_log_path("logs", "flight", timestamp_utc=ts)
        self.assertEqual(path, Path("logs") / "flight_20261219_080910.csv")

    def test_invalid_inputs_rejected(self) -> None:
        """Empty/unusable prefixes, non-bool flags, and bad timestamps raise."""
        with self.assertRaises(ValueError):
            build_log_path("logs", "")
        with self.assertRaises(ValueError):
            build_log_path("logs", "   ")
        with self.assertRaises(ValueError):
            build_log_path("logs", "///!!!")
        with self.assertRaises(TypeError):
            build_log_path("logs", "daq", is_simulated=1)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            build_log_path("logs", "daq", timestamp_utc="2026-12-19")  # type: ignore[arg-type]


class TestGroundDaqCsvLogger(unittest.TestCase):
    """Tests for GroundDaqCsvLogger."""

    def setUp(self) -> None:
        """Create a temporary directory and sample LabJack T7 config."""
        self.tmpdir = tempfile.TemporaryDirectory()
        self.out_dir = Path(self.tmpdir.name)
        self.config = DaqStreamConfig(
            channels=("AIN0", "AIN2"),
            scan_rate_hz=1000.0,
            scans_per_read=50,
            input_range_v=10.0,
            channel_labels={"AIN0": "Channel A\nLabel", "AIN2": "Channel C"},
        )

    def tearDown(self) -> None:
        """Clean up temporary test directory."""
        self.tmpdir.cleanup()

    def test_writes_metadata_and_ordered_rows_with_round_trip(self) -> None:
        """Metadata header and column order are preserved even if block dict order differs."""
        log_path = self.out_dir / "nested" / "daq.csv"
        block = DaqStreamBlock(
            timestamps=np.array([10.0, 10.001, 10.002]),
            voltages={
                "AIN2": np.array([2.0, 2.5, -9999.0]),
                "AIN0": np.array([0.5, 1.0, 1.5]),
            },
            scan_rate_hz=1000.0,
            device_backlog=3,
            ljm_backlog=1,
            is_simulated=False,
        )

        with GroundDaqCsvLogger(log_path, self.config, is_simulated=False) as logger:
            self.assertTrue(logger.is_open)
            written = logger.write_block(block)
            self.assertEqual(written, 3)
            self.assertEqual(logger.rows_written, 3)
            self.assertEqual(logger.blocks_written, 1)

        self.assertFalse(logger.is_open)
        comments, rows, data_lines = _split_comments_and_csv(log_path)
        self.assertNotIn("", data_lines)
        self.assertIn("# schema: tpg_ground_daq_raw_v1", comments)
        self.assertIn("# data_path: ground_daq_labjack_t7", comments)
        self.assertIn("# is_simulated: false", comments)
        self.assertIn("# unit: V", comments)
        self.assertIn("# time_base: unix_epoch", comments)
        self.assertIn("# scan_rate_hz: 1000.0", comments)
        self.assertIn("# input_range_v: 10.0", comments)
        self.assertIn("# channels: AIN0, AIN2", comments)
        self.assertIn("# channel_labels: AIN0=Channel A Label, AIN2=Channel C", comments)

        self.assertEqual(
            data_lines[0], "timestamp,AIN0,AIN2,device_backlog,ljm_backlog,is_simulated"
        )
        self.assertEqual(len(rows), 3)
        self.assertEqual(float(rows[0]["AIN0"]), 0.5)
        self.assertEqual(float(rows[0]["AIN2"]), 2.0)
        self.assertEqual(float(rows[2]["AIN2"]), -9999.0)
        self.assertEqual(rows[0]["device_backlog"], "3")
        self.assertEqual(rows[0]["ljm_backlog"], "1")
        self.assertEqual(rows[0]["is_simulated"], "False")

    def test_multi_block_1khz_write(self) -> None:
        """Multi-block 1 kHz writing accumulates exact row and block counts."""
        log_path = self.out_dir / "burst.csv"
        ts1 = np.arange(1000, dtype=np.float64) * 0.001
        ts2 = ts1 + 1.0
        block1 = DaqStreamBlock(
            timestamps=ts1,
            voltages={"AIN0": np.zeros(1000), "AIN2": np.ones(1000)},
            scan_rate_hz=1000.0,
        )
        block2 = DaqStreamBlock(
            timestamps=ts2,
            voltages={"AIN0": np.full(1000, 2.0), "AIN2": np.full(1000, 3.0)},
            scan_rate_hz=1000.0,
        )

        with GroundDaqCsvLogger(log_path, self.config, flush_every_blocks=2) as logger:
            logger.write_block(block1)
            logger.write_block(block2)
            self.assertEqual(logger.blocks_written, 2)
            self.assertEqual(logger.rows_written, 2000)

        _, rows, data_lines = _split_comments_and_csv(log_path)
        self.assertNotIn("", data_lines)
        self.assertEqual(len(rows), 2000)
        self.assertEqual(float(rows[0]["timestamp"]), 0.0)
        self.assertEqual(float(rows[1999]["AIN0"]), 2.0)

    def test_overwrite_protection_and_opt_in(self) -> None:
        """Existing files are protected unless overwrite=True."""
        log_path = self.out_dir / "existing.csv"
        log_path.write_text("do not erase", encoding="utf-8")

        with self.assertRaises(DataLoggerError):
            GroundDaqCsvLogger(log_path, self.config).open()
        self.assertEqual(log_path.read_text(encoding="utf-8"), "do not erase")

        with GroundDaqCsvLogger(log_path, self.config, overwrite=True) as logger:
            self.assertTrue(logger.is_open)
        self.assertIn("# schema: tpg_ground_daq_raw_v1", log_path.read_text(encoding="utf-8"))

    def test_isolation_and_schema_mismatch_rejected(self) -> None:
        """Simulation mismatch, channel/unit/time_base mismatch, and bad states raise."""
        hw_block = DaqStreamBlock(
            timestamps=np.array([0.0]),
            voltages={"AIN0": np.array([1.0]), "AIN2": np.array([2.0])},
            scan_rate_hz=1000.0,
            is_simulated=False,
        )
        sim_block = DaqStreamBlock(
            timestamps=np.array([0.0]),
            voltages={"AIN0": np.array([1.0]), "AIN2": np.array([2.0])},
            scan_rate_hz=1000.0,
            is_simulated=True,
        )
        wrong_ch_block = DaqStreamBlock(
            timestamps=np.array([0.0]),
            voltages={"AIN0": np.array([1.0]), "AIN1": np.array([2.0])},
            scan_rate_hz=1000.0,
        )
        wrong_unit_block = DaqStreamBlock(
            timestamps=np.array([0.0]),
            voltages={"AIN0": np.array([1.0]), "AIN2": np.array([2.0])},
            scan_rate_hz=1000.0,
            unit="mV",
        )
        wrong_tb_block = DaqStreamBlock(
            timestamps=np.array([0.0]),
            voltages={"AIN0": np.array([1.0]), "AIN2": np.array([2.0])},
            scan_rate_hz=1000.0,
            time_base="monotonic",
        )

        logger = GroundDaqCsvLogger(self.out_dir / "hw.csv", self.config, is_simulated=False)
        with self.assertRaises(DataLoggerError):
            logger.write_block(hw_block)
        with self.assertRaises(DataLoggerError):
            logger.flush()

        with logger:
            with self.assertRaises(DataLoggerError):
                logger.open()
            with self.assertRaises(DataLoggerError):
                logger.write_block(sim_block)
            with self.assertRaises(DataLoggerError):
                logger.write_block(wrong_ch_block)
            with self.assertRaises(DataLoggerError):
                logger.write_block(wrong_unit_block)
            with self.assertRaises(DataLoggerError):
                logger.write_block(wrong_tb_block)
            with self.assertRaises(TypeError):
                logger.write_block("not a block")  # type: ignore[arg-type]

        with GroundDaqCsvLogger(
            self.out_dir / "sim.csv", self.config, is_simulated=True
        ) as sim_logger:
            with self.assertRaises(DataLoggerError):
                sim_logger.write_block(hw_block)

    def test_os_error_wrapped_and_close_clears_handle(self) -> None:
        """OSError during write_block/close raises DataLoggerError and clears handle."""
        logger = GroundDaqCsvLogger(self.out_dir / "err.csv", self.config)
        logger.open()
        fake_writer = MagicMock()
        fake_writer.writerows.side_effect = OSError("disk full")
        fake_file = MagicMock()
        fake_file.closed = False
        fake_file.flush.side_effect = OSError("flush failed")

        real_file = logger._file
        assert real_file is not None
        real_file.close()

        logger._writer = fake_writer
        logger._file = fake_file

        block = DaqStreamBlock(
            timestamps=np.array([0.0]),
            voltages={"AIN0": np.array([1.0]), "AIN2": np.array([2.0])},
            scan_rate_hz=1000.0,
        )
        with self.assertRaises(DataLoggerError):
            logger.write_block(block)
        self.assertEqual(logger.rows_written, 0)
        self.assertEqual(logger.blocks_written, 0)

        with self.assertRaises(DataLoggerError):
            logger.close()
        fake_file.close.assert_called_once()
        self.assertIsNone(logger._file)
        self.assertIsNone(logger._writer)
        self.assertFalse(logger.is_open)


class TestTelemetryCsvLogger(unittest.TestCase):
    """Tests for TelemetryCsvLogger."""

    def setUp(self) -> None:
        """Create a temporary directory for telemetry log files."""
        self.tmpdir = tempfile.TemporaryDirectory()
        self.out_dir = Path(self.tmpdir.name)

    def tearDown(self) -> None:
        """Clean up temporary test directory."""
        self.tmpdir.cleanup()

    def test_writes_field_metadata_and_round_trips_samples(self) -> None:
        """Telemetry logger records explicit field metadata and round-trips cleanly."""
        log_path = self.out_dir / "telem.csv"
        sample1 = TelemetryData(101.3, 25.5, 3.3, 0.1, -0.2, 0.05, timestamp=1000.0)
        sample2 = TelemetryData(100.8, 26.0, 3.28, 0.15, -0.18, 0.04, timestamp=1001.0)

        with TelemetryCsvLogger(log_path, is_simulated=False) as logger:
            logger.write_sample(sample1)
            logger.write_sample(sample2)
            self.assertEqual(logger.rows_written, 2)

        comments, rows, data_lines = _split_comments_and_csv(log_path)
        self.assertNotIn("", data_lines)
        self.assertIn("# schema: tpg_flight_telemetry_v1", comments)
        self.assertIn("# data_path: flight_telemetry", comments)
        self.assertIn("# is_simulated: false", comments)
        self.assertIn(
            "# field_metadata: pressure | unit=TBD | confirmed=false | source=unconfirmed",
            comments,
        )
        self.assertIn(
            "# field_metadata: temperature | unit=°C (provisional) | confirmed=false | source=unconfirmed",
            comments,
        )
        self.assertIn(
            "# field_metadata: battery_voltage | unit=V | confirmed=true | source=flight_avionics",
            comments,
        )
        self.assertIn(
            "# field_metadata: yaw | unit=rad (provisional) | confirmed=false | source=flight_avionics",
            comments,
        )
        self.assertEqual(
            data_lines[0],
            "timestamp,pressure,temperature,battery_voltage,yaw,pitch,roll,is_simulated",
        )
        self.assertEqual(len(rows), 2)
        self.assertEqual(float(rows[1]["battery_voltage"]), 3.28)
        self.assertEqual(rows[0]["is_simulated"], "False")

    def test_isolation_overwrite_and_closed_state_errors(self) -> None:
        """Enforces simulation isolation, overwrite protection, and state checks."""
        log_path = self.out_dir / "telem.csv"
        hw_sample = TelemetryData(1.0, 2.0, 3.3, 0.0, 0.0, 0.0, is_simulated=False)
        sim_sample = TelemetryData(1.0, 2.0, 3.3, 0.0, 0.0, 0.0, is_simulated=True)

        logger = TelemetryCsvLogger(log_path, is_simulated=False)
        with self.assertRaises(DataLoggerError):
            logger.write_sample(hw_sample)
        with self.assertRaises(DataLoggerError):
            logger.flush()

        with logger:
            with self.assertRaises(DataLoggerError):
                logger.open()
            with self.assertRaises(DataLoggerError):
                logger.write_sample(sim_sample)
            with self.assertRaises(TypeError):
                logger.write_sample("bad")  # type: ignore[arg-type]
            logger.write_sample(hw_sample)

        with self.assertRaises(DataLoggerError):
            TelemetryCsvLogger(log_path).open()

    def test_os_error_wrapped_and_close_clears_handle(self) -> None:
        """OSError during write_sample/close raises DataLoggerError and clears handle."""
        logger = TelemetryCsvLogger(self.out_dir / "err.csv")
        logger.open()
        real_file = logger._file
        assert real_file is not None
        real_file.close()

        fake_writer = MagicMock()
        fake_writer.writerow.side_effect = OSError("disk full")
        fake_file = MagicMock()
        fake_file.closed = False
        fake_file.flush.side_effect = OSError("flush failed")
        logger._writer = fake_writer
        logger._file = fake_file

        sample = TelemetryData(1.0, 2.0, 3.3, 0.0, 0.0, 0.0)
        with self.assertRaises(DataLoggerError):
            logger.write_sample(sample)
        self.assertEqual(logger.rows_written, 0)

        with self.assertRaises(DataLoggerError):
            logger.close()
        fake_file.close.assert_called_once()
        self.assertIsNone(logger._file)
        self.assertIsNone(logger._writer)
        self.assertFalse(logger.is_open)


if __name__ == "__main__":
    unittest.main()
