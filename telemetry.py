from dataclasses import dataclass

@dataclass
class TelemetryData:
    """Stores set of telemetry measurements."""
    pressure: float
    temperature: float
    battery_voltage: float