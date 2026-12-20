"""LabJack T7 stream acquisition adapter using LabJack LJM.

Follows the ground DAQ PDR (pp. 2-4): 14 analog inputs (AIN0-AIN13), 16-bit
ADC, stream mode via LJM, proposed 1 kHz rate (standard outputs are limited
while streaming). Imports labjack.ljm lazily so the app runs without drivers.
"""

from dataclasses import dataclass
import importlib
import math
import time
from typing import Any

import numpy as np

from telemetry import DaqStreamBlock, DaqStreamConfig

VALID_CONNECTION_TYPES: tuple[str, ...] = ("ANY", "USB", "ETHERNET", "WIFI")


class DaqAcquisitionError(RuntimeError):
    """Raised when LabJack T7 operations fail or run out of state."""


class LabJackUnavailableError(DaqAcquisitionError):
    """Raised when labjack.ljm or the native LJM library cannot be loaded."""


@dataclass(frozen=True)
class LabJackDeviceInfo:
    """Handle metadata returned by ljm.getHandleInfo."""

    device_type: int
    connection_type: int
    serial_number: int
    ip_address: str
    port: int
    max_bytes_per_mb: int


def is_ljm_available() -> bool:
    """Return True if labjack.ljm and its native library can be imported."""
    try:
        importlib.import_module("labjack.ljm")
    except (ImportError, OSError):
        return False
    return True


def _load_ljm() -> Any:
    try:
        return importlib.import_module("labjack.ljm")
    except (ImportError, OSError) as exc:
        raise LabJackUnavailableError(
            "LabJack LJM library is not available. Install the LabJack LJM driver "
            "package and the Python 'labjack-ljm' package to connect to a T7."
        ) from exc


class LabJackT7Streamer:
    """Manages LabJack T7 stream-mode acquisition through LJM."""

    def __init__(
        self,
        *,
        connection_type: str = "ANY",
        identifier: str = "ANY",
        ljm_module: Any | None = None,
    ) -> None:
        if not isinstance(connection_type, str):
            raise ValueError("connection_type must be a string.")
        conn_norm = connection_type.strip().upper()
        if conn_norm not in VALID_CONNECTION_TYPES:
            raise ValueError(
                f"Invalid connection_type {connection_type!r}; expected one of "
                f"{VALID_CONNECTION_TYPES}."
            )
        if not isinstance(identifier, str) or not identifier.strip():
            raise ValueError("identifier must be a non-empty string.")

        self.connection_type: str = conn_norm
        self.identifier: str = identifier.strip()
        self._ljm_override: Any | None = ljm_module
        self._ljm: Any | None = None
        self._handle: int | None = None
        self._device_info: LabJackDeviceInfo | None = None
        self._config: DaqStreamConfig | None = None
        self._actual_scan_rate_hz: float | None = None
        self._is_streaming: bool = False
        self._stream_start_time: float = 0.0
        self._scans_read: int = 0

    @property
    def is_connected(self) -> bool:
        return self._handle is not None and self._ljm is not None

    @property
    def is_streaming(self) -> bool:
        return self._is_streaming

    @property
    def device_info(self) -> LabJackDeviceInfo | None:
        return self._device_info

    @property
    def config(self) -> DaqStreamConfig | None:
        return self._config

    @property
    def actual_scan_rate_hz(self) -> float | None:
        return self._actual_scan_rate_hz

    def _reset_stream_state(self) -> None:
        self._is_streaming = False
        self._config = None
        self._actual_scan_rate_hz = None
        self._scans_read = 0

    def connect(self) -> LabJackDeviceInfo:
        """Open a LabJack T7 handle and return device info."""
        if self.is_connected:
            raise DaqAcquisitionError("LabJack T7 streamer is already connected.")

        ljm = self._ljm_override if self._ljm_override is not None else _load_ljm()
        handle: int | None = None
        try:
            handle = ljm.openS("T7", self.connection_type, self.identifier)
            dev_type, conn_type, serial_num, ip_int, port, max_bytes = (
                ljm.getHandleInfo(handle)
            )
            ip_address = (
                str(ljm.numberToIP(ip_int))
                if hasattr(ljm, "numberToIP")
                else str(ip_int)
            )
            info = LabJackDeviceInfo(
                device_type=int(dev_type),
                connection_type=int(conn_type),
                serial_number=int(serial_num),
                ip_address=ip_address,
                port=int(port),
                max_bytes_per_mb=int(max_bytes),
            )
        except LabJackUnavailableError:
            raise
        except Exception as exc:
            if handle is not None:
                try:
                    ljm.close(handle)
                except Exception:
                    pass
            self._ljm = None
            self._handle = None
            self._device_info = None
            raise DaqAcquisitionError(f"Failed to connect to LabJack T7: {exc}") from exc

        self._ljm = ljm
        self._handle = handle
        self._device_info = info
        return info

    def start_stream(self, config: DaqStreamConfig) -> float:
        """Configure stream registers (range only if specified) and start streaming."""
        if not isinstance(config, DaqStreamConfig):
            raise TypeError(f"config must be a DaqStreamConfig, got {type(config).__name__}.")
        if not self.is_connected or self._ljm is None or self._handle is None:
            raise DaqAcquisitionError("Cannot start stream: LabJack T7 is not connected.")
        if self._is_streaming:
            raise DaqAcquisitionError("LabJack T7 stream is already running.")

        names = ["STREAM_TRIGGER_INDEX", "STREAM_CLOCK_SOURCE"]
        values: list[float] = [0, 0]
        if config.input_range_v is not None:
            for ch in config.channels:
                names.append(f"{ch}_RANGE")
                values.append(config.input_range_v)

        try:
            self._ljm.eWriteNames(self._handle, len(names), names, values)
            scan_list, _ = self._ljm.namesToAddresses(
                len(config.channels), list(config.channels)
            )
            actual_rate = float(
                self._ljm.eStreamStart(
                    self._handle,
                    config.scans_per_read,
                    len(scan_list),
                    scan_list,
                    config.scan_rate_hz,
                )
            )
            if not math.isfinite(actual_rate) or actual_rate <= 0:
                raise DaqAcquisitionError(
                    f"LJM returned an invalid actual scan rate: {actual_rate!r}."
                )
        except DaqAcquisitionError:
            self._reset_stream_state()
            raise
        except Exception as exc:
            self._reset_stream_state()
            raise DaqAcquisitionError(f"Failed to start LabJack T7 stream: {exc}") from exc

        self._config = config
        self._actual_scan_rate_hz = actual_rate
        self._stream_start_time = time.time()
        self._scans_read = 0
        self._is_streaming = True
        return actual_rate

    def read_block(self) -> DaqStreamBlock:
        """Read and de-interleave one block of raw voltage scans (V)."""
        if (
            not self.is_connected
            or not self._is_streaming
            or self._ljm is None
            or self._handle is None
            or self._config is None
            or self._actual_scan_rate_hz is None
        ):
            raise DaqAcquisitionError("Cannot read block: LabJack T7 stream is not running.")

        config = self._config
        num_channels = len(config.channels)
        expected_len = config.scans_per_read * num_channels

        try:
            raw_data, device_backlog, ljm_backlog = self._ljm.eStreamRead(self._handle)
            flat = np.asarray(raw_data, dtype=np.float64)
            if flat.ndim != 1 or flat.size != expected_len:
                raise DaqAcquisitionError(
                    f"Unexpected eStreamRead sample count: got {flat.size}, "
                    f"expected {expected_len} ({config.scans_per_read} scans x "
                    f"{num_channels} channels)."
                )
            matrix = flat.reshape(config.scans_per_read, num_channels)
            voltages = {
                ch: matrix[:, idx].copy()
                for idx, ch in enumerate(config.channels)
            }
            timestamps = (
                self._stream_start_time
                + (self._scans_read + np.arange(config.scans_per_read, dtype=np.float64))
                / self._actual_scan_rate_hz
            )
            block = DaqStreamBlock(
                timestamps=timestamps,
                voltages=voltages,
                scan_rate_hz=self._actual_scan_rate_hz,
                device_backlog=int(device_backlog),
                ljm_backlog=int(ljm_backlog),
                time_base="unix_epoch",
                unit="V",
                is_simulated=False,
            )
        except DaqAcquisitionError:
            raise
        except Exception as exc:
            raise DaqAcquisitionError(
                f"Failed reading block from LabJack T7 stream: {exc}"
            ) from exc

        self._scans_read += config.scans_per_read
        return block

    def stop_stream(self) -> None:
        """Stop stream mode if active and clear stream state."""
        was_streaming = self._is_streaming
        ljm = self._ljm
        handle = self._handle
        self._reset_stream_state()

        if was_streaming and ljm is not None and handle is not None:
            try:
                ljm.eStreamStop(handle)
            except Exception as exc:
                raise DaqAcquisitionError(f"Failed to stop LabJack T7 stream: {exc}") from exc

    def disconnect(self) -> None:
        """Stop any active stream and close the T7 handle."""
        stop_error: DaqAcquisitionError | None = None
        if self._is_streaming:
            try:
                self.stop_stream()
            except DaqAcquisitionError as exc:
                stop_error = exc

        handle = self._handle
        ljm = self._ljm
        self._handle = None
        self._ljm = None
        self._device_info = None

        close_error: DaqAcquisitionError | None = None
        if handle is not None and ljm is not None:
            try:
                ljm.close(handle)
            except Exception as exc:
                close_error = DaqAcquisitionError(f"Failed to close LabJack T7 handle: {exc}")

        if stop_error is not None:
            raise stop_error
        if close_error is not None:
            raise close_error

    def __enter__(self) -> "LabJackT7Streamer":
        self.connect()
        return self

    def __exit__(self, *_: object) -> None:
        self.disconnect()
