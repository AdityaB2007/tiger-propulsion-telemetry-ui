"""Raw CSV data loggers for TPG ground DAQ and flight telemetry paths.

Implements ground-computer raw data recording required by the DAQ System PDR
(PDF pp. 2-3, requirement #6). Ground DAQ (LabJack T7 stream mode) and flight
telemetry records use separate loggers and explicit metadata headers so the
two acquisition paths cannot be confused.

Simulated data is strictly isolated from hardware data: filenames generated
by :func:`build_log_path` carry a ``_SIMULATED`` tag, headers record
``is_simulated``, and loggers reject records whose ``is_simulated`` flag does
not match the logger's configured mode.
"""

import csv
from datetime import datetime, timezone
from pathlib import Path
import re
from types import TracebackType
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
    """Collapse CR/LF sequences so comment header lines remain single-line."""
    return re.sub(r"[\r\n]+", " ", value)


def _validate_positive_int(name: str, value: int) -> int:
    """Validate that a value is an integer (excluding booleans) >= 1."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}.")
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}.")
    return value


def _format_utc_iso(ts: datetime | None = None) -> str:
    """Format a UTC timestamp as an ISO-8601 string with trailing ``Z``."""
    now = datetime.now(timezone.utc) if ts is None else ts.astimezone(timezone.utc)
    return now.strftime("%Y-%m-%dT%H:%M:%SZ")


def build_log_path(
    output_dir: str | Path,
    prefix: str,
    *,
    is_simulated: bool = False,
    timestamp_utc: datetime | None = None,
) -> Path:
    """Build a timestamped CSV log path that explicitly labels simulated runs.

    Args:
        output_dir: Directory where the log file should be placed.
        prefix: Logical filename prefix (for example, ``"ground_daq"`` or
            ``"flight_telemetry"``). Characters outside ``[A-Za-z0-9_-]`` are
            replaced with underscores.
        is_simulated: Whether the log records simulated data. When ``True``,
            ``_SIMULATED`` is inserted into the filename.
        timestamp_utc: Optional timestamp for deterministic naming. Naive
            datetimes are interpreted as UTC; aware datetimes are converted to
            UTC.

    Returns:
        Full path ``<output_dir>/<prefix>[_SIMULATED]_YYYYMMDD_HHMMSS.csv``.

    Raises:
        TypeError: If ``is_simulated`` is not a bool or ``timestamp_utc`` is not
            a ``datetime`` or ``None``.
        ValueError: If ``prefix`` is empty or contains no usable characters.
    """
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

    mode_tag = "_SIMULATED" if is_simulated else ""
    filename = f"{cleaned}{mode_tag}_{ts.strftime('%Y%m%d_%H%M%S')}.csv"
    return Path(output_dir) / filename


class GroundDaqCsvLogger:
    """Writes raw LabJack T7 stream-mode voltage blocks to a CSV file."""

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
        """Initialize a raw ground DAQ CSV logger.

        Args:
            path: Destination CSV file path.
            config: Explicit :class:`DaqStreamConfig` defining column order and
                acquisition metadata.
            is_simulated: Expected ``is_simulated`` flag for all written blocks.
            time_base: Expected timestamp base string for all written blocks.
            unit: Expected raw sample unit string for all written blocks.
            overwrite: If ``False`` (default), fail rather than overwrite an
                existing file.
            flush_every_blocks: Flush to disk every N written blocks.

        Raises:
            TypeError: If arguments have invalid types.
            ValueError: If ``time_base``, ``unit``, or ``flush_every_blocks``
                is invalid.
        """
        if not isinstance(config, DaqStreamConfig):
            raise TypeError(
                f"config must be a DaqStreamConfig, got {type(config).__name__}."
            )
        if not isinstance(is_simulated, bool):
            raise TypeError(f"is_simulated must be a bool, got {type(is_simulated).__name__}.")
        if not isinstance(overwrite, bool):
            raise TypeError(f"overwrite must be a bool, got {type(overwrite).__name__}.")
        if not isinstance(time_base, str) or not time_base.strip():
            raise ValueError("time_base must be a non-empty string.")
        if not isinstance(unit, str) or not unit.strip():
            raise ValueError("unit must be a non-empty string.")

        self.path: Path = Path(path)
        self.config: DaqStreamConfig = config
        self.is_simulated: bool = is_simulated
        self.time_base: str = time_base.strip()
        self.unit: str = unit.strip()
        self.overwrite: bool = overwrite
        self.flush_every_blocks: int = _validate_positive_int(
            "flush_every_blocks", flush_every_blocks
        )
        self._file: TextIO | None = None
        self._writer: csv.writer | None = None
        self._rows_written: int = 0
        self._blocks_written: int = 0

    @property
    def is_open(self) -> bool:
        """Return whether the underlying CSV file is currently open."""
        return self._file is not None and not self._file.closed

    @property
    def rows_written(self) -> int:
        """Return the total number of scan rows written in this session."""
        return self._rows_written

    @property
    def blocks_written(self) -> int:
        """Return the total number of stream blocks written in this session."""
        return self._blocks_written

    def open(self) -> None:
        """Create the CSV file and write metadata comment and column headers.

        Raises:
            DataLoggerError: If the logger is already open, the file already
                exists with ``overwrite=False``, or opening/writing fails.
        """
        if self.is_open:
            raise DataLoggerError(f"Ground DAQ logger is already open for '{self.path}'.")

        mode = "w" if self.overwrite else "x"
        fh: TextIO | None = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fh = self.path.open(mode=mode, encoding="utf-8", newline="")
            labels_text = (
                ", ".join(
                    f"{ch}={_sanitize_header_text(self.config.channel_labels[ch])}"
                    for ch in self.config.channels
                    if ch in self.config.channel_labels
                )
                or "none"
            )
            input_range_text = (
                str(self.config.input_range_v)
                if self.config.input_range_v is not None
                else "unconfigured"
            )
            metadata_lines = [
                f"# schema: {_GROUND_DAQ_SCHEMA}\n",
                "# data_path: ground_daq_labjack_t7\n",
                f"# created_utc: {_format_utc_iso()}\n",
                f"# is_simulated: {'true' if self.is_simulated else 'false'}\n",
                f"# unit: {_sanitize_header_text(self.unit)}\n",
                f"# time_base: {_sanitize_header_text(self.time_base)}\n",
                f"# scan_rate_hz: {self.config.scan_rate_hz}\n",
                f"# input_range_v: {input_range_text}\n",
                f"# channels: {', '.join(self.config.channels)}\n",
                f"# channel_labels: {labels_text}\n",
            ]
            fh.writelines(metadata_lines)

            writer = csv.writer(fh, lineterminator="\n")
            writer.writerow(
                ["timestamp", *self.config.channels, "device_backlog", "ljm_backlog", "is_simulated"]
            )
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
                f"Failed to open ground DAQ log '{self.path}': {exc}"
            ) from exc

        self._file = fh
        self._writer = writer
        self._rows_written = 0
        self._blocks_written = 0

    def write_block(self, block: DaqStreamBlock) -> int:
        """Append all scans from a :class:`DaqStreamBlock` to the CSV file.

        Columns are always ordered to match ``self.config.channels``.

        Returns:
            Number of scan rows written.

        Raises:
            TypeError: If ``block`` is not a :class:`DaqStreamBlock`.
            DataLoggerError: If the logger is closed, metadata mismatches, or
                writing fails.
        """
        if not self.is_open or self._file is None or self._writer is None:
            raise DataLoggerError("Ground DAQ logger is not open.")
        if not isinstance(block, DaqStreamBlock):
            raise TypeError(
                f"block must be a DaqStreamBlock, got {type(block).__name__}."
            )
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
            self._writer.writerows(rows)
            next_blocks = self._blocks_written + 1
            if next_blocks % self.flush_every_blocks == 0:
                self._file.flush()
        except OSError as exc:
            raise DataLoggerError(
                f"Failed writing ground DAQ block to '{self.path}': {exc}"
            ) from exc

        self._blocks_written += 1
        self._rows_written += block.scan_count
        return block.scan_count

    def flush(self) -> None:
        """Flush buffered CSV output to disk."""
        if not self.is_open or self._file is None:
            raise DataLoggerError("Ground DAQ logger is not open.")
        try:
            self._file.flush()
        except OSError as exc:
            raise DataLoggerError(
                f"Failed flushing ground DAQ log '{self.path}': {exc}"
            ) from exc

    def close(self) -> None:
        """Flush and close the CSV file, always clearing the stored handle."""
        fh = self._file
        self._file = None
        self._writer = None
        if fh is not None:
            try:
                try:
                    if not fh.closed:
                        fh.flush()
                finally:
                    fh.close()
            except OSError as exc:
                raise DataLoggerError(
                    f"Failed closing ground DAQ log '{self.path}': {exc}"
                ) from exc

    def __enter__(self) -> "GroundDaqCsvLogger":
        """Open the CSV file and return this logger."""
        self.open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Flush and close the CSV file when exiting a context manager."""
        self.close()


class TelemetryCsvLogger:
    """Writes :class:`TelemetryData` samples with explicit field metadata to CSV."""

    def __init__(
        self,
        path: str | Path,
        *,
        is_simulated: bool = False,
        overwrite: bool = False,
        flush_every_samples: int = 1,
    ) -> None:
        """Initialize a flight telemetry CSV logger.

        Args:
            path: Destination CSV file path.
            is_simulated: Expected ``is_simulated`` flag for all written samples.
            overwrite: If ``False`` (default), fail rather than overwrite an
                existing file.
            flush_every_samples: Flush to disk every N written samples.

        Raises:
            TypeError: If arguments have invalid types.
            ValueError: If ``flush_every_samples`` is invalid.
        """
        if not isinstance(is_simulated, bool):
            raise TypeError(f"is_simulated must be a bool, got {type(is_simulated).__name__}.")
        if not isinstance(overwrite, bool):
            raise TypeError(f"overwrite must be a bool, got {type(overwrite).__name__}.")

        self.path: Path = Path(path)
        self.is_simulated: bool = is_simulated
        self.overwrite: bool = overwrite
        self.flush_every_samples: int = _validate_positive_int(
            "flush_every_samples", flush_every_samples
        )
        self._file: TextIO | None = None
        self._writer: csv.writer | None = None
        self._rows_written: int = 0

    @property
    def is_open(self) -> bool:
        """Return whether the underlying CSV file is currently open."""
        return self._file is not None and not self._file.closed

    @property
    def rows_written(self) -> int:
        """Return the total number of telemetry samples written in this session."""
        return self._rows_written

    def open(self) -> None:
        """Create the CSV file and write metadata comment and column headers.

        Raises:
            DataLoggerError: If the logger is already open, the file already
                exists with ``overwrite=False``, or opening/writing fails.
        """
        if self.is_open:
            raise DataLoggerError(f"Telemetry logger is already open for '{self.path}'.")

        mode = "w" if self.overwrite else "x"
        fh: TextIO | None = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fh = self.path.open(mode=mode, encoding="utf-8", newline="")
            metadata_lines = [
                f"# schema: {_FLIGHT_TELEMETRY_SCHEMA}\n",
                "# data_path: flight_telemetry\n",
                f"# created_utc: {_format_utc_iso()}\n",
                f"# is_simulated: {'true' if self.is_simulated else 'false'}\n",
            ]
            for field_name in _TELEMETRY_FIELDS:
                meta = TELEMETRY_FIELD_METADATA[field_name]
                confirmed = "true" if meta.unit_confirmed else "false"
                metadata_lines.append(
                    f"# field_metadata: {field_name} | "
                    f"unit={_sanitize_header_text(meta.unit)} | "
                    f"confirmed={confirmed} | "
                    f"source={_sanitize_header_text(meta.source_path)}\n"
                )
            fh.writelines(metadata_lines)

            writer = csv.writer(fh, lineterminator="\n")
            writer.writerow(["timestamp", *_TELEMETRY_FIELDS, "is_simulated"])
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
                f"Failed to open telemetry log '{self.path}': {exc}"
            ) from exc

        self._file = fh
        self._writer = writer
        self._rows_written = 0

    def write_sample(self, sample: TelemetryData) -> None:
        """Append a single :class:`TelemetryData` sample to the CSV file.

        Raises:
            TypeError: If ``sample`` is not a :class:`TelemetryData` instance.
            DataLoggerError: If the logger is closed, ``is_simulated``
                mismatches, or writing fails.
        """
        if not self.is_open or self._file is None or self._writer is None:
            raise DataLoggerError("Telemetry logger is not open.")
        if not isinstance(sample, TelemetryData):
            raise TypeError(
                f"sample must be a TelemetryData, got {type(sample).__name__}."
            )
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
            sample.is_simulated,
        ]
        try:
            self._writer.writerow(row)
            next_rows = self._rows_written + 1
            if next_rows % self.flush_every_samples == 0:
                self._file.flush()
        except OSError as exc:
            raise DataLoggerError(
                f"Failed writing telemetry sample to '{self.path}': {exc}"
            ) from exc

        self._rows_written += 1

    def flush(self) -> None:
        """Flush buffered CSV output to disk."""
        if not self.is_open or self._file is None:
            raise DataLoggerError("Telemetry logger is not open.")
        try:
            self._file.flush()
        except OSError as exc:
            raise DataLoggerError(
                f"Failed flushing telemetry log '{self.path}': {exc}"
            ) from exc

    def close(self) -> None:
        """Flush and close the CSV file, always clearing the stored handle."""
        fh = self._file
        self._file = None
        self._writer = None
        if fh is not None:
            try:
                try:
                    if not fh.closed:
                        fh.flush()
                finally:
                    fh.close()
            except OSError as exc:
                raise DataLoggerError(
                    f"Failed closing telemetry log '{self.path}': {exc}"
                ) from exc

    def __enter__(self) -> "TelemetryCsvLogger":
        """Open the CSV file and return this logger."""
        self.open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Flush and close the CSV file when exiting a context manager."""
        self.close()
