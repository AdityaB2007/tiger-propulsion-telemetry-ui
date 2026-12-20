"""Raw serial transport for the flight telemetry receiver.

Handles raw byte reads over a serial/UART port (for example, a ground-side
TI LAUNCHXL-CC1352P-2 once port, baud rate, and framing are confirmed).
This is separate from the LabJack T7 ground DAQ path, which uses LJM.
"""

from dataclasses import dataclass
import math

import serial
from serial.tools import list_ports


class SerialReceiverError(RuntimeError):
    """Raised when opening, reading, or closing the serial port fails."""


@dataclass(frozen=True)
class SerialPortInfo:
    """Basic info for a serial port reported by the OS."""

    device: str
    description: str
    hwid: str


def list_available_ports() -> list[SerialPortInfo]:
    """Return available OS serial ports sorted by device name."""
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
    """Manages a raw serial connection; port and baudrate must be explicit."""

    def __init__(self, port: str, baudrate: int, timeout: float | None = 1.0) -> None:
        """Store and validate serial connection settings."""
        if not isinstance(port, str) or not port.strip():
            raise ValueError("Serial port must be a non-empty string.")
        if not isinstance(baudrate, int) or isinstance(baudrate, bool) or baudrate <= 0:
            raise ValueError("Serial baudrate must be a positive integer.")
        if timeout is not None and (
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
        """Return True if the serial port is currently open."""
        return bool(self.connection is not None and self.connection.is_open)

    def connect(self) -> None:
        """Open the serial connection."""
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
        """Read waiting bytes (or 1 byte if idle), optionally capped at max_bytes."""
        if max_bytes is not None and (
            not isinstance(max_bytes, int) or isinstance(max_bytes, bool) or max_bytes <= 0
        ):
            raise ValueError("max_bytes must be a positive integer or None.")

        if not self.is_connected or self.connection is None:
            raise SerialReceiverError("Serial receiver is not connected.")

        try:
            size = self.connection.in_waiting or 1
            if max_bytes is not None:
                size = min(size, max_bytes)
            return bytes(self.connection.read(size))
        except (serial.SerialException, OSError) as exc:
            raise SerialReceiverError(
                f"Failed reading from serial port '{self.port}': {exc}"
            ) from exc

    def close(self) -> None:
        """Close the serial port if open and clear the handle."""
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
        """Open the connection and return self."""
        self.connect()
        return self

    def __exit__(self, *_: object) -> None:
        """Close the connection on context exit."""
        self.close()
