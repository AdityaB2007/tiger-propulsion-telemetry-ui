"""Raw serial transport for a documented serial/UART telemetry receiver.

This module is strictly for serial-based telemetry reception (for example, a
ground-side sub-GHz RF receiver such as the PDR's ``TI LAUNCHXL-CC1352P-2``
once the COM port, baud rate, framing, and packet schema are confirmed).

It is NOT the LabJack T7 ground DAQ interface, which uses the LabJack LJM
library in stream mode. No COM port, baud rate, or packet parser is hardcoded
here.
"""

from dataclasses import dataclass
import math
from types import TracebackType

import serial
from serial.tools import list_ports


class SerialReceiverError(RuntimeError):
    """Raised when serial receiver operations fail or are invoked in an invalid state."""


@dataclass(frozen=True)
class SerialPortInfo:
    """Metadata describing an OS-reported serial port."""

    device: str
    description: str
    hwid: str


def list_available_ports() -> list[SerialPortInfo]:
    """Return available OS serial ports sorted by device name.

    Allows operators or UI selectors to choose an actual port reported by the
    operating system without hardcoding COM port names.
    """
    ports = [
        SerialPortInfo(
            device=str(port.device),
            description=str(port.description or ""),
            hwid=str(port.hwid or ""),
        )
        for port in list_ports.comports()
    ]
    ports.sort(key=lambda info: info.device)
    return ports


class SerialReceiver:
    """Manages a raw serial connection to a telemetry receiver.

    Callers must explicitly supply both ``port`` and ``baudrate``; no hardware
    defaults are assumed. Raw bytes are returned without assuming an
    unconfirmed packet format or framing protocol.
    """

    def __init__(self, port: str, baudrate: int, timeout: float | None = 1.0) -> None:
        """Initialize receiver connection settings.

        Args:
            port: Explicit OS serial device identifier (for example, a port
                returned by :func:`list_available_ports`).
            baudrate: Explicit positive integer baud rate in bits per second.
            timeout: Read timeout in seconds (``>= 0``), or ``None`` for
                blocking reads.

        Raises:
            ValueError: If ``port``, ``baudrate``, or ``timeout`` is invalid.
        """
        if not isinstance(port, str) or not port.strip():
            raise ValueError("Serial port must be a non-empty string.")
        if not isinstance(baudrate, int) or isinstance(baudrate, bool) or baudrate <= 0:
            raise ValueError("Serial baudrate must be a positive integer.")
        if timeout is not None:
            if (
                not isinstance(timeout, (int, float))
                or isinstance(timeout, bool)
                or not math.isfinite(timeout)
                or timeout < 0
            ):
                raise ValueError("Serial timeout must be a finite non-negative number or None.")

        self.port: str = port.strip()
        self.baudrate: int = baudrate
        self.timeout: float | None = float(timeout) if timeout is not None else None
        self.connection: serial.Serial | None = None

    @property
    def is_connected(self) -> bool:
        """Return whether the underlying serial connection is currently open."""
        return bool(self.connection is not None and self.connection.is_open)

    def connect(self) -> None:
        """Open the serial connection to the receiver.

        Raises:
            SerialReceiverError: If already connected or if opening the port fails.
        """
        if self.is_connected:
            raise SerialReceiverError(f"Serial receiver is already connected to '{self.port}'.")

        try:
            self.connection = serial.Serial(
                port=self.port,
                baudrate=self.baudrate,
                timeout=self.timeout,
            )
        except (serial.SerialException, OSError, ValueError) as exc:
            self.connection = None
            raise SerialReceiverError(
                f"Failed to open serial port '{self.port}' at {self.baudrate} baud: {exc}"
            ) from exc

    def read_data(self, max_bytes: int | None = None) -> bytes:
        """Read available raw bytes from the receiver.

        Reads all immediately waiting bytes (or 1 byte when none are waiting,
        subject to ``timeout``), optionally capped at ``max_bytes``.

        Args:
            max_bytes: Optional positive upper bound on the number of bytes to read.

        Returns:
            Raw bytes read from the serial port (may be empty on timeout).

        Raises:
            ValueError: If ``max_bytes`` is provided and is not a positive integer.
            SerialReceiverError: If the receiver is not connected or reading fails.
        """
        if max_bytes is not None:
            if not isinstance(max_bytes, int) or isinstance(max_bytes, bool) or max_bytes <= 0:
                raise ValueError("max_bytes must be a positive integer or None.")

        if not self.is_connected or self.connection is None:
            raise SerialReceiverError("Serial receiver is not connected.")

        try:
            waiting = self.connection.in_waiting
            size = waiting if waiting > 0 else 1
            if max_bytes is not None:
                size = min(size, max_bytes)
            return bytes(self.connection.read(size))
        except (serial.SerialException, OSError) as exc:
            raise SerialReceiverError(
                f"Failed reading from serial port '{self.port}': {exc}"
            ) from exc

    def close(self) -> None:
        """Close the serial connection if it is open and release the handle.

        Raises:
            SerialReceiverError: If closing the underlying port raises an OS or
                serial error.
        """
        conn = self.connection
        self.connection = None
        if conn is not None and conn.is_open:
            try:
                conn.close()
            except (serial.SerialException, OSError) as exc:
                raise SerialReceiverError(
                    f"Failed closing serial port '{self.port}': {exc}"
                ) from exc

    def __enter__(self) -> "SerialReceiver":
        """Open the serial connection and return this receiver."""
        self.connect()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Close the serial connection when exiting a context manager."""
        self.close()
