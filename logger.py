"""CSV loggers for the TPG ground DAQ and flight telemetry paths.

Both loggers write metadata comment lines at the top of each file, refuse to
overwrite existing files by default, and block mixing simulated and hardware
data in the same log.
"""

import csv
from datetime import datetime, timezone
from pathlib import Path
import re
from typing import TextIO

from telemetry import (
    DaqStreamBlock,
    DaqStreamConfig,
    TELEMETRY_FIELD_METADATA,
    TelemetryData,
)

_TELEMETRY_FIELDS: tuple[str, ...] = (
    "pressure",
    "temperature",
    "battery_voltage",
    "yaw",
    "pitch",
    "roll",
)

_GROUND_DAQ_SCHEMA = "tpg_ground_daq_raw_v1"
_FLIGHT_TELEMETRY_SCHEMA = "tpg_flight_telemetry_v1"


class DataLoggerError(RuntimeError):
    """Raised when CSV logging fails or violates schema/isolation rules."""


def _sanitize_header_text(value: str) -> str:
    """Keep header comment values on a single line."""
    return re.sub(r"[\r\n]+", " ", value)


def _validate_positive_int(name: str, value: int) -> int:
    """Check that value is an int (not a bool) >= 1."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}.")
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}.")
    return value


def _format_utc_iso(ts: datetime | None = None) -> str:
    """Format a UTC timestamp as YYYY-MM-DDTHH:MM:SSZ."""
    now = datetime.now(timezone.utc) if ts is None else ts.astimezone(timezone.utc)
    return now.strftime("%Y-%m-%dT%H:%M:%SZ")


def build_log_path(
    output_dir: str | Path,
    prefix: str,
    *,
    is_simulated: bool = False,
    timestamp_utc: datetime | None = None,
) -> Path:
    """Return <output_dir>/<prefix>[_SIMULATED]_YYYYMMDD_HHMMSS.csv."""
    if not isinstance(prefix, str) or not prefix.strip():
        raise ValueError("Log filename prefix must be a non-empty string.")
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", prefix.strip()).strip("_")
    if not cleaned:
        raise ValueError("Log filename prefix must contain alphanumeric characters.")
    if not isinstance(is_simulated, bool):
        raise TypeError(f"is_simulated must be a bool, got {type(is_simulated).__name__}.")

    if timestamp_utc is None:
        ts = datetime.now(timezone.utc)
    elif not isinstance(timestamp_utc, datetime):
        raise TypeError(
            f"timestamp_utc must be a datetime or None, got {type(timestamp_utc).__name__}."
        )
    elif timestamp_utc.tzinfo is not None:
        ts = timestamp_utc.astimezone(timezone.utc)
    else:
        ts = timestamp_utc.replace(tzinfo=timezone.utc)

    tag = "_SIMULATED" if is_simulated else ""
    return Path(output_dir) / f"{cleaned}{tag}_{ts.strftime('%Y%m%d_%H%M%S')}.csv"


class _BaseCsvLogger:
    """Shared file lifecycle and header writing for both CSV loggers."""

    _label: str = "CSV"

    def __init__(
        self,
        path: str | Path,
        *,
        is_simulated: bool = False,
        overwrite: bool = False,
    ) -> None:
        if not isinstance(is_simulated, bool):
            raise TypeError(f"is_simulated must be a bool, got {type(is_simulated).__name__}.")
        if not isinstance(overwrite, bool):
            raise TypeError(f"overwrite must be a bool, got {type(overwrite).__name__}.")

        self.path: Path = Path(path)
        self.is_simulated: bool = is_simulated
        self.overwrite: bool = overwrite
        self._file: TextIO | None = None
        self._writer: csv.writer | None = None
        self._rows_written: int = 0

    @property
    def is_open(self) -> bool:
        """Return True if the CSV file is currently open."""
        return self._file is not None and not self._file.closed

    @property
    def rows_written(self) -> int:
        """Total data rows written in this session."""
        return self._rows_written

    def _open_csv(self, metadata_lines: list[str], columns: list[str]) -> None:
        if self.is_open:
            raise DataLoggerError(f"{self._label} logger is already open for '{self.path}'.")

        mode = "w" if self.overwrite else "x"
        fh: TextIO | None = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fh = self.path.open(mode=mode, encoding="utf-8", newline="")
            fh.writelines(metadata_lines)
            writer = csv.writer(fh, lineterminator="\n")
            writer.writerow(columns)
            fh.flush()
        except OSError as exc:
            if fh is not None:
                try:
                    fh.close()
                except OSError:
                    pass
            self._file = None
            self._writer = None
            raise DataLoggerError(
                f"Failed to open {self._label.lower()} log '{self.path}': {exc}"
            ) from exc

        self._file = fh
        self._writer = writer
        self._rows_written = 0

    def _require_open(self) -> tuple[TextIO, csv.writer]:
        if not self.is_open or self._file is None or self._writer is None:
            raise DataLoggerError(f"{self._label} logger is not open.")
        return self._file, self._writer

    def flush(self) -> None:
        """Flush buffered CSV output to disk."""
        fh, _ = self._require_open()
        try:
            fh.flush()
        except OSError as exc:
            raise DataLoggerError(
                f"Failed flushing {self._label.lower()} log '{self.path}': {exc}"
            ) from exc

    def close(self) -> None:
        """Flush and close the file, clearing the stored handle even on error."""
        fh = self._file
        self._file = None
        self._writer = None
        if fh is None:
            return
        try:
            try:
                if not fh.closed:
                    fh.flush()
            finally:
                fh.close()
        except OSError as exc:
            raise DataLoggerError(
                f"Failed closing {self._label.lower()} log '{self.path}': {exc}"
            ) from exc

    def open(self) -> None:
        """Open the CSV file and write metadata and column headers."""
        raise NotImplementedError

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class GroundDaqCsvLogger(_BaseCsvLogger):
    """Writes raw LabJack T7 stream-mode voltage blocks to CSV."""

    _label = "Ground DAQ"

    def __init__(
        self,
        path: str | Path,
        config: DaqStreamConfig,
        *,
        is_simulated: bool = False,
        time_base: str = "unix_epoch",
        unit: str = "V",
        overwrite: bool = False,
        flush_every_blocks: int = 1,
    ) -> None:
        super().__init__(path, is_simulated=is_simulated, overwrite=overwrite)
        if not isinstance(config, DaqStreamConfig):
            raise TypeError(f"config must be a DaqStreamConfig, got {type(config).__name__}.")
        if not isinstance(time_base, str) or not time_base.strip():
            raise ValueError("time_base must be a non-empty string.")
        if not isinstance(unit, str) or not unit.strip():
            raise ValueError("unit must be a non-empty string.")

        self.config: DaqStreamConfig = config
        self.time_base: str = time_base.strip()
        self.unit: str = unit.strip()
        self.flush_every_blocks: int = _validate_positive_int(
            "flush_every_blocks", flush_every_blocks
        )
        self._blocks_written: int = 0

    @property
    def blocks_written(self) -> int:
        """Total stream blocks written in this session."""
        return self._blocks_written

    def open(self) -> None:
        """Create the ground DAQ CSV file and write its metadata header."""
        labels_text = (
            ", ".join(
                f"{ch}={_sanitize_header_text(self.config.channel_labels[ch])}"
                for ch in self.config.channels
                if ch in self.config.channel_labels
            )
            or "none"
        )
        range_text = (
            str(self.config.input_range_v)
            if self.config.input_range_v is not None
            else "unconfigured"
        )
        metadata = [
            f"# schema: {_GROUND_DAQ_SCHEMA}\n",
            "# data_path: ground_daq_labjack_t7\n",
            f"# created_utc: {_format_utc_iso()}\n",
            f"# is_simulated: {'true' if self.is_simulated else 'false'}\n",
            f"# unit: {_sanitize_header_text(self.unit)}\n",
            f"# time_base: {_sanitize_header_text(self.time_base)}\n",
            f"# scan_rate_hz: {self.config.scan_rate_hz}\n",
            f"# input_range_v: {range_text}\n",
            f"# channels: {', '.join(self.config.channels)}\n",
            f"# channel_labels: {labels_text}\n",
        ]
        columns = ["timestamp", *self.config.channels, "device_backlog", "ljm_backlog", "is_simulated"]
        self._open_csv(metadata, columns)
        self._blocks_written = 0

    def write_block(self, block: DaqStreamBlock) -> int:
        """Append all scans from a DaqStreamBlock, ordered by config.channels."""
        fh, writer = self._require_open()
        if not isinstance(block, DaqStreamBlock):
            raise TypeError(f"block must be a DaqStreamBlock, got {type(block).__name__}.")
        if block.is_simulated != self.is_simulated:
            raise DataLoggerError(
                "Cannot mix simulated and hardware data in the same ground DAQ log "
                f"(logger is_simulated={self.is_simulated}, block is_simulated={block.is_simulated})."
            )
        if set(block.voltages.keys()) != set(self.config.channels):
            raise DataLoggerError(
                f"Block channels {sorted(block.voltages.keys())} do not match "
                f"configured channels {sorted(self.config.channels)}."
            )
        if block.unit != self.unit:
            raise DataLoggerError(
                f"Block unit {block.unit!r} does not match logger unit {self.unit!r}."
            )
        if block.time_base != self.time_base:
            raise DataLoggerError(
                f"Block time_base {block.time_base!r} does not match "
                f"logger time_base {self.time_base!r}."
            )

        columns = [
            block.timestamps.tolist(),
            *(block.voltages[ch].tolist() for ch in self.config.channels),
        ]
        rows = (
            (*scan_values, block.device_backlog, block.ljm_backlog, block.is_simulated)
            for scan_values in zip(*columns, strict=True)
        )
        try:
            writer.writerows(rows)
            if (self._blocks_written + 1) % self.flush_every_blocks == 0:
                fh.flush()
        except OSError as exc:
            raise DataLoggerError(
                f"Failed writing ground DAQ block to '{self.path}': {exc}"
            ) from exc

        self._blocks_written += 1
        self._rows_written += block.scan_count
        return block.scan_count


class TelemetryCsvLogger(_BaseCsvLogger):
    """Writes TelemetryData samples and field metadata comments to CSV."""

    _label = "Telemetry"

    def __init__(
        self,
        path: str | Path,
        *,
        is_simulated: bool = False,
        overwrite: bool = False,
        flush_every_samples: int = 1,
    ) -> None:
        super().__init__(path, is_simulated=is_simulated, overwrite=overwrite)
        self.flush_every_samples: int = _validate_positive_int(
            "flush_every_samples", flush_every_samples
        )

    def open(self) -> None:
        """Create the flight telemetry CSV file and write its metadata header."""
        metadata = [
            f"# schema: {_FLIGHT_TELEMETRY_SCHEMA}\n",
            "# data_path: flight_telemetry\n",
            f"# created_utc: {_format_utc_iso()}\n",
            f"# is_simulated: {'true' if self.is_simulated else 'false'}\n",
        ]
        for field_name in (*_TELEMETRY_FIELDS, "parachute_deployed"):
            meta = TELEMETRY_FIELD_METADATA[field_name]
            confirmed = "true" if meta.unit_confirmed else "false"
            metadata.append(
                f"# field_metadata: {field_name} | "
                f"unit={_sanitize_header_text(meta.unit)} | "
                f"confirmed={confirmed} | "
                f"source={_sanitize_header_text(meta.source_path)}\n"
            )
        self._open_csv(
            metadata,
            ["timestamp", *_TELEMETRY_FIELDS, "parachute_deployed", "is_simulated"],
        )

    def write_sample(self, sample: TelemetryData) -> None:
        """Append one TelemetryData sample to the CSV file."""
        fh, writer = self._require_open()
        if not isinstance(sample, TelemetryData):
            raise TypeError(f"sample must be a TelemetryData, got {type(sample).__name__}.")
        if sample.is_simulated != self.is_simulated:
            raise DataLoggerError(
                "Cannot mix simulated and hardware data in the same telemetry log "
                f"(logger is_simulated={self.is_simulated}, sample is_simulated={sample.is_simulated})."
            )

        row = [
            sample.timestamp,
            sample.pressure,
            sample.temperature,
            sample.battery_voltage,
            sample.yaw,
            sample.pitch,
            sample.roll,
            sample.parachute_deployed,
            sample.is_simulated,
        ]
        try:
            writer.writerow(row)
            if (self._rows_written + 1) % self.flush_every_samples == 0:
                fh.flush()
        except OSError as exc:
            raise DataLoggerError(
                f"Failed writing telemetry sample to '{self.path}': {exc}"
            ) from exc

        self._rows_written += 1
