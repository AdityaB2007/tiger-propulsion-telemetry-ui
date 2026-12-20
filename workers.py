"""Background QThread workers and a fixed-size ring buffer for live plots.

Blocking LabJack T7 reads, serial reads, and CSV writes stay off the UI thread.
Simulated sources stay separate and always mark their outputs as simulated.
"""

from collections.abc import Mapping, Sequence
import math
from pathlib import Path
import threading

import numpy as np
from PySide6.QtCore import QObject, QThread, Signal

from daq import DaqAcquisitionError, LabJackT7Streamer, LabJackUnavailableError
from logger import DataLoggerError, GroundDaqCsvLogger, TelemetryCsvLogger
from receiver import SerialReceiver, SerialReceiverError
from simulation import SimulatedDaqStreamer, SimulatedTelemetrySource
from telemetry import DaqStreamConfig


def _validate_optional_positive_int(name: str, value: int | None) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer or None, got {type(value).__name__}.")
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}.")
    return value


def _validate_non_negative_float(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}.")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}.")
    return result


def _close_logger(
    logger: GroundDaqCsvLogger | TelemetryCsvLogger | None,
    error_signal: Signal,
) -> None:
    if logger is None:
        return
    try:
        logger.close()
    except DataLoggerError as exc:
        error_signal.emit(str(exc))


class RollingTimeSeriesBuffer:
    """Fixed-capacity float64 ring buffer for multi-channel live plots."""

    def __init__(self, channels: Sequence[str], max_points: int) -> None:
        if isinstance(channels, (str, bytes)):
            raise TypeError("channels must be a sequence of channel names, not a string.")
        channel_tuple = tuple(channels)
        if not channel_tuple:
            raise ValueError("channels must contain at least one channel name.")
        if len(set(channel_tuple)) != len(channel_tuple):
            raise ValueError("channels must not contain duplicate names.")
        for ch in channel_tuple:
            if not isinstance(ch, str) or not ch:
                raise ValueError("Each channel name must be a non-empty string.")
        if isinstance(max_points, bool) or not isinstance(max_points, int):
            raise TypeError(f"max_points must be an integer, got {type(max_points).__name__}.")
        if max_points < 1:
            raise ValueError(f"max_points must be >= 1, got {max_points}.")

        self._channels = channel_tuple
        self._capacity = max_points
        self._timestamps = np.empty(max_points, dtype=np.float64)
        self._data = {ch: np.empty(max_points, dtype=np.float64) for ch in channel_tuple}
        self._write_pos = 0
        self._count = 0

    @property
    def channels(self) -> tuple[str, ...]:
        return self._channels

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def size(self) -> int:
        return self._count

    def append_block(
        self, timestamps: np.ndarray, channel_values: Mapping[str, np.ndarray]
    ) -> None:
        """Append a block across all channels; keeps the newest samples on overflow."""
        ts = np.asarray(timestamps, dtype=np.float64)
        if ts.ndim != 1:
            raise ValueError(f"timestamps must be 1D, got shape {ts.shape}.")
        n = int(ts.size)
        if n == 0:
            return

        arrays: dict[str, np.ndarray] = {}
        for ch in self._channels:
            if ch not in channel_values:
                raise KeyError(f"Missing channel {ch!r} in channel_values.")
            arr = np.asarray(channel_values[ch], dtype=np.float64)
            if arr.ndim != 1 or arr.size != n:
                raise ValueError(
                    f"channel_values[{ch!r}] must be 1D with length {n}, got shape {arr.shape}."
                )
            arrays[ch] = arr

        if n >= self._capacity:
            start = n - self._capacity
            self._timestamps[:] = ts[start:]
            for ch in self._channels:
                self._data[ch][:] = arrays[ch][start:]
            self._write_pos = 0
            self._count = self._capacity
            return

        end = self._write_pos + n
        if end <= self._capacity:
            self._timestamps[self._write_pos:end] = ts
            for ch in self._channels:
                self._data[ch][self._write_pos:end] = arrays[ch]
        else:
            first = self._capacity - self._write_pos
            rem = n - first
            self._timestamps[self._write_pos:] = ts[:first]
            self._timestamps[:rem] = ts[first:]
            for ch in self._channels:
                self._data[ch][self._write_pos:] = arrays[ch][:first]
                self._data[ch][:rem] = arrays[ch][first:]

        self._write_pos = end % self._capacity
        self._count = min(self._capacity, self._count + n)

    def append_point(self, timestamp: float, channel_values: Mapping[str, float]) -> None:
        """Append one timestamp and scalar value per channel."""
        ts_val = float(timestamp)
        scalars: dict[str, float] = {}
        for ch in self._channels:
            if ch not in channel_values:
                raise KeyError(f"Missing channel {ch!r} in channel_values.")
            scalars[ch] = float(channel_values[ch])

        pos = self._write_pos
        self._timestamps[pos] = ts_val
        for ch in self._channels:
            self._data[ch][pos] = scalars[ch]
        self._write_pos = (pos + 1) % self._capacity
        self._count = min(self._capacity, self._count + 1)

    def get_series(self, channel: str) -> tuple[np.ndarray, np.ndarray]:
        """Return chronological (timestamps, values) copies for channel."""
        if channel not in self._data:
            raise KeyError(f"Unknown channel {channel!r}.")
        if self._count == 0:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
        if self._count < self._capacity:
            return (
                self._timestamps[: self._count].copy(),
                self._data[channel][: self._count].copy(),
            )
        if self._write_pos == 0:
            return self._timestamps.copy(), self._data[channel].copy()
        split = self._write_pos
        return (
            np.concatenate((self._timestamps[split:], self._timestamps[:split])),
            np.concatenate((self._data[channel][split:], self._data[channel][:split])),
        )

    def clear(self) -> None:
        self._write_pos = 0
        self._count = 0


class DaqAcquisitionWorker(QThread):
    """Runs LabJack T7 stream reads (or SimulatedDaqStreamer) off the UI thread."""

    status_changed = Signal(str)
    stream_started = Signal(float)
    block_ready = Signal(object)
    log_stats_updated = Signal(int, str)
    error_occurred = Signal(str)
    stopped = Signal()

    def __init__(
        self,
        config: DaqStreamConfig,
        *,
        simulate: bool = False,
        connection_type: str = "ANY",
        identifier: str = "ANY",
        log_path: str | Path | None = None,
        overwrite_log: bool = False,
        streamer: LabJackT7Streamer | None = None,
        sim_seed: int | None = None,
        sim_pace_interval_s: float | None = None,
        max_blocks: int | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        if not isinstance(config, DaqStreamConfig):
            raise TypeError(f"config must be a DaqStreamConfig, got {type(config).__name__}.")
        if not isinstance(simulate, bool):
            raise TypeError(f"simulate must be a bool, got {type(simulate).__name__}.")
        if not isinstance(overwrite_log, bool):
            raise TypeError(f"overwrite_log must be a bool, got {type(overwrite_log).__name__}.")
        if simulate and streamer is not None:
            raise ValueError("Cannot provide a LabJackT7Streamer when simulate=True.")

        self.config = config
        self.simulate = simulate
        self.connection_type = connection_type
        self.identifier = identifier
        self.log_path = Path(log_path) if log_path is not None else None
        self.overwrite_log = overwrite_log
        self._injected_streamer = streamer
        self._sim_seed = sim_seed
        self._sim_pace_interval_s = (
            config.scans_per_read / config.scan_rate_hz
            if sim_pace_interval_s is None
            else _validate_non_negative_float("sim_pace_interval_s", sim_pace_interval_s)
        )
        self._max_blocks = _validate_optional_positive_int("max_blocks", max_blocks)
        self._stop_event = threading.Event()

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        self._stop_event.clear()
        logger: GroundDaqCsvLogger | None = None
        sim_streamer: SimulatedDaqStreamer | None = None
        hw_streamer: LabJackT7Streamer | None = None

        try:
            if self.log_path is not None:
                logger = GroundDaqCsvLogger(
                    self.log_path,
                    self.config,
                    is_simulated=self.simulate,
                    overwrite=self.overwrite_log,
                )
                try:
                    logger.open()
                except DataLoggerError as exc:
                    logger = None
                    self.error_occurred.emit(str(exc))
                    return

            if self._stop_event.is_set():
                return

            if self.simulate:
                sim_streamer = SimulatedDaqStreamer(self.config, seed=self._sim_seed)
                actual_rate = sim_streamer.start_stream()
                self.stream_started.emit(actual_rate)
                self.status_changed.emit(f"DAQ streaming (SIMULATED) at {actual_rate:.1f} Hz")
            else:
                hw_streamer = self._injected_streamer or LabJackT7Streamer(
                    connection_type=self.connection_type,
                    identifier=self.identifier,
                )
                self.status_changed.emit("Connecting to LabJack T7...")
                hw_streamer.connect()
                actual_rate = hw_streamer.start_stream(self.config)
                self.stream_started.emit(actual_rate)
                self.status_changed.emit(f"LabJack T7 streaming at {actual_rate:.1f} Hz")

            blocks_emitted = 0
            while not self._stop_event.is_set():
                if self._max_blocks is not None and blocks_emitted >= self._max_blocks:
                    break

                if sim_streamer is not None:
                    block = sim_streamer.read_block()
                else:
                    assert hw_streamer is not None
                    block = hw_streamer.read_block()

                if logger is not None:
                    try:
                        logger.write_block(block)
                        self.log_stats_updated.emit(logger.rows_written, str(logger.path))
                    except DataLoggerError as exc:
                        self.error_occurred.emit(f"DAQ logging stopped: {exc}")
                        _close_logger(logger, self.error_occurred)
                        logger = None

                self.block_ready.emit(block)
                blocks_emitted += 1

                if (
                    self.simulate
                    and self._sim_pace_interval_s > 0
                    and not self._stop_event.is_set()
                    and (self._max_blocks is None or blocks_emitted < self._max_blocks)
                ):
                    self._stop_event.wait(self._sim_pace_interval_s)
        except (LabJackUnavailableError, DaqAcquisitionError, RuntimeError) as exc:
            self.error_occurred.emit(str(exc))
        finally:
            if sim_streamer is not None:
                sim_streamer.stop_stream()
            if hw_streamer is not None:
                try:
                    hw_streamer.disconnect()
                except DaqAcquisitionError as exc:
                    self.error_occurred.emit(str(exc))
            _close_logger(logger, self.error_occurred)
            self.status_changed.emit("DAQ stopped")
            self.stopped.emit()


class SerialMonitorWorker(QThread):
    """Reads raw bytes from SerialReceiver on a background thread."""

    connected = Signal(str, int)
    bytes_received = Signal(bytes)
    status_changed = Signal(str)
    error_occurred = Signal(str)
    stopped = Signal()

    def __init__(
        self,
        port: str,
        baudrate: int,
        *,
        timeout: float = 0.2,
        max_bytes: int | None = None,
        receiver: SerialReceiver | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._max_bytes = _validate_optional_positive_int("max_bytes", max_bytes)
        self._receiver = receiver or SerialReceiver(port=port, baudrate=baudrate, timeout=timeout)
        self._stop_event = threading.Event()

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        self._stop_event.clear()
        try:
            self._receiver.connect()
            self.connected.emit(self._receiver.port, self._receiver.baudrate)
            self.status_changed.emit(
                f"Serial connected: {self._receiver.port} @ {self._receiver.baudrate} baud"
            )
            while not self._stop_event.is_set():
                data = self._receiver.read_data(max_bytes=self._max_bytes)
                if data:
                    self.bytes_received.emit(data)
        except SerialReceiverError as exc:
            self.error_occurred.emit(str(exc))
        finally:
            try:
                self._receiver.close()
            except SerialReceiverError as exc:
                self.error_occurred.emit(str(exc))
            self.status_changed.emit("Serial disconnected")
            self.stopped.emit()


class SimulatedTelemetryWorker(QThread):
    """Emits fake TelemetryData samples (always is_simulated=True) for UI testing."""

    sample_ready = Signal(object)
    log_stats_updated = Signal(int, str)
    status_changed = Signal(str)
    error_occurred = Signal(str)
    stopped = Signal()

    def __init__(
        self,
        *,
        rate_hz: float = 1.0,
        log_path: str | Path | None = None,
        overwrite_log: bool = False,
        seed: int | None = None,
        pace_interval_s: float | None = None,
        max_samples: int | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        if not isinstance(overwrite_log, bool):
            raise TypeError(f"overwrite_log must be a bool, got {type(overwrite_log).__name__}.")
        self._source = SimulatedTelemetrySource(rate_hz=rate_hz, seed=seed)
        self.log_path = Path(log_path) if log_path is not None else None
        self.overwrite_log = overwrite_log
        self._pace_interval_s = (
            1.0 / self._source.rate_hz
            if pace_interval_s is None
            else _validate_non_negative_float("pace_interval_s", pace_interval_s)
        )
        self._max_samples = _validate_optional_positive_int("max_samples", max_samples)
        self._stop_event = threading.Event()

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        self._stop_event.clear()
        logger: TelemetryCsvLogger | None = None
        try:
            if self.log_path is not None:
                logger = TelemetryCsvLogger(
                    self.log_path,
                    is_simulated=True,
                    overwrite=self.overwrite_log,
                )
                try:
                    logger.open()
                except DataLoggerError as exc:
                    logger = None
                    self.error_occurred.emit(str(exc))
                    return

            if self._stop_event.is_set():
                return

            self.status_changed.emit(
                f"Telemetry running (SIMULATED) at {self._source.rate_hz:.1f} Hz"
            )
            samples_emitted = 0
            while not self._stop_event.is_set():
                if self._max_samples is not None and samples_emitted >= self._max_samples:
                    break

                sample = self._source.next_sample()
                if logger is not None:
                    try:
                        logger.write_sample(sample)
                        self.log_stats_updated.emit(logger.rows_written, str(logger.path))
                    except DataLoggerError as exc:
                        self.error_occurred.emit(f"Telemetry logging stopped: {exc}")
                        _close_logger(logger, self.error_occurred)
                        logger = None

                self.sample_ready.emit(sample)
                samples_emitted += 1

                if (
                    self._pace_interval_s > 0
                    and not self._stop_event.is_set()
                    and (self._max_samples is None or samples_emitted < self._max_samples)
                ):
                    self._stop_event.wait(self._pace_interval_s)
        finally:
            _close_logger(logger, self.error_occurred)
            self.status_changed.emit("Simulated telemetry stopped")
            self.stopped.emit()
