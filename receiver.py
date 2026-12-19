import serial

class SerialReceiver:
    """Manages serial connection to the telemetry receiver."""
    def __init__(self, port: str, baudrate: int, timeout: float = 1.0):
        """Initialize receiver connection's settings."""
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self.connection = None

def connect(self):
    """Open serial connection to the receiver."""
    self.connection = serial.Serial(
        port=self.port,
        baudrate=self.baudrate,
        timeout=self.timeout
    )

def read_data(self) -> bytes:
    """Read available raw bytes from the receiver."""
    if self.connection is None or not self.connection.is_open:
        raise RuntimeError("Error: Serial receiver is not connected.")
    return self.connection.read(
        self.connection.in_waiting or 1
    )

def close(self):
    """Close serial connection if it is open."""
    if self.connection is not None and self.connection.is_open:
        self.connection.close()