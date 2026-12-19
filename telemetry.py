from dataclasses import dataclass

@dataclass
class TelemetryData:
    """
    Stores set of telemetry measurements.
    
    Yaw, pitch, and roll are provisionally represented in radians.
    Confirm the transmitted units with Animesh before system integration.
    """

    pressure: float
    temperature: float
    battery_voltage: float
    yaw: float
    pitch: float
    roll: float