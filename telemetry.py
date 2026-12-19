from dataclasses import dataclass

@dataclass
class TelemetryData:
    """Stores set of telemetry measurements."""
    pressure: float
    temperature: float
    battery_voltage: float
    yaw: float
    pitch: float
    roll: float

"""Note: We need to confirm whether yaw/pitch/roll are transmitted in degrees or radians before plotting axes. Currently, the data model stores values without modifying them."""