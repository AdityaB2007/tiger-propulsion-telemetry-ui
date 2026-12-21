"""Data models and metadata for TPG flight telemetry and ground DAQ.

These are two separate paths in the PDR:
1. Flight telemetry: STM32U3C5ZI -> TI LAUNCHXL-CC1352P-2 RF -> serial/UART.
2. Ground DAQ: test-stand sensors -> LabJack T7 stream mode via LJM.
"""

from dataclasses import dataclass, field
import math
import time
from typing import Mapping

import numpy as np

# From the DAQ PDR (p. 4): 14 analog inputs, proposed 1 kHz stream rate.
LABJACK_T7_ANALOG_CHANNELS: tuple[str, ...] = tuple(f"AIN{i}" for i in range(14))
LABJACK_T7_PROPOSED_SCAN_RATE_HZ: float = 1000.0

_ATTITUDE_NOTE = (
    "Provisionally in radians per DAQ lead (Animesh); confirm transmitted units "
    "before integration. From onboard IMU (LSM6DSV320XTR), not LabJack T7."
)

_TELEMETRY_NUMERIC_FIELDS: tuple[str, ...] = (
    "pressure",
    "temperature",
    "battery_voltage",
    "yaw",
    "pitch",
    "roll",
    "timestamp",
)


def _validate_finite_float(name: str, value: float) -> float:
    """Check that value is a real, finite number (not a bool) and return float."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return result


def _validate_int(name: str, value: int, *, minimum: int) -> int:
    """Check that value is an int (not a bool) >= minimum."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}.")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}.")
    return value


def _validate_channel_name(channel: str) -> str:
    """Check that channel is in AIN0..AIN13."""
    if not isinstance(channel, str) or channel not in LABJACK_T7_ANALOG_CHANNELS:
        raise ValueError(
            f"Channel {channel!r} is invalid; expected "
            f"{LABJACK_T7_ANALOG_CHANNELS[0]}..{LABJACK_T7_ANALOG_CHANNELS[-1]}."
        )
    return channel


def _as_1d_float64(name: str, values: object) -> np.ndarray:
    """Convert values to a finite 1D float64 array."""
    try:
        arr = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be convertible to float64 array: {exc}") from exc
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1D array, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values.")
    return arr


@dataclass(frozen=True)
class MeasurementMetadata:
    """Unit, confirmation status, and source-path info for one telemetry field."""

    field_name: str
    label: str
    unit: str
    unit_confirmed: bool
    source_path: str
    notes: str


TELEMETRY_FIELD_METADATA: dict[str, MeasurementMetadata] = {
    "pressure": MeasurementMetadata(
        field_name="pressure",
        label="Pressure",
        unit="TBD",
        unit_confirmed=False,
        source_path="unconfirmed",
        notes=(
            "PDR lists BMP581 barometric pressure (300-1250 hPa) on flight avionics "
            "and gauge pressure transducers (0-1000 psi) on ground DAQ. Confirm source and unit."
        ),
    ),
    "temperature": MeasurementMetadata(
        field_name="temperature",
        label="Temperature",
        unit="°C (provisional)",
        unit_confirmed=False,
        source_path="unconfirmed",
        notes=(
            "Ground DAQ PDR uses Type K thermocouples (-200 to 1250 °C); "
            "flight telemetry temperature source and unit are unconfirmed."
        ),
    ),
    "battery_voltage": MeasurementMetadata(
        field_name="battery_voltage",
        label="Battery Voltage",
        unit="V",
        unit_confirmed=True,
        source_path="flight_avionics",
        notes=(
            "Avionics PDR specifies two isolated LiFePO4 batteries with 3.3 V "
            "regulated standard operation. Not a LabJack T7 channel."
        ),
    ),
    "yaw": MeasurementMetadata("yaw", "Yaw", "rad (provisional)", False, "flight_avionics", _ATTITUDE_NOTE),
    "pitch": MeasurementMetadata("pitch", "Pitch", "rad (provisional)", False, "flight_avionics", _ATTITUDE_NOTE),
    "roll": MeasurementMetadata("roll", "Roll", "rad (provisional)", False, "flight_avionics", _ATTITUDE_NOTE),
    "parachute_deployed": MeasurementMetadata(
        field_name="parachute_deployed",
        label="Parachute",
        unit="HIGH/LOW",
        unit_confirmed=True,
        source_path="flight_avionics",
        notes="Digital HIGH/LOW deployment flag sent by the STM32U3C5ZI flight computer.",
    ),
}


@dataclass
class TelemetryData:
    """One set of expected ground-station telemetry measurements.

    Yaw, pitch, and roll are provisionally represented in radians.
    Confirm the transmitted units with Animesh before system integration.

    Not all six fields come from the LabJack T7; see TELEMETRY_FIELD_METADATA.
    """

    pressure: float
    temperature: float
    battery_voltage: float
    yaw: float
    pitch: float
    roll: float
    timestamp: float = field(default_factory=time.time)
    is_simulated: bool = False
    parachute_deployed: bool = False

    def __post_init__(self) -> None:
        """Validate numeric fields and the simulation flag."""
        for name in _TELEMETRY_NUMERIC_FIELDS:
            setattr(self, name, _validate_finite_float(name, getattr(self, name)))
        if not isinstance(self.is_simulated, bool):
            raise TypeError(
                f"is_simulated must be a bool, got {type(self.is_simulated).__name__}."
            )
        if not isinstance(self.parachute_deployed, bool):
            raise TypeError(
                f"parachute_deployed must be a bool, got {type(self.parachute_deployed).__name__}."
            )

    def to_dict(self) -> dict[str, float | bool]:
        """Return all fields as a plain dict."""
        return {
            "pressure": self.pressure,
            "temperature": self.temperature,
            "battery_voltage": self.battery_voltage,
            "yaw": self.yaw,
            "pitch": self.pitch,
            "roll": self.roll,
            "timestamp": self.timestamp,
            "is_simulated": self.is_simulated,
            "parachute_deployed": self.parachute_deployed,
        }


@dataclass(frozen=True)
class DaqStreamConfig:
    """Stream settings for a LabJack T7 acquisition run (no default AIN mapping)."""

    channels: tuple[str, ...]
    scan_rate_hz: float
    scans_per_read: int
    input_range_v: float | None = None
    channel_labels: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate channels, scan rate, block size, range, and optional labels."""
        if isinstance(self.channels, (str, bytes)):
            raise TypeError("channels must be a sequence of channel names, not a string.")
        try:
            channel_tuple = tuple(self.channels)
        except TypeError as exc:
            raise TypeError("channels must be an iterable of channel names.") from exc

        if not channel_tuple:
            raise ValueError("channels must contain at least one LabJack T7 analog channel.")

        seen: set[str] = set()
        for ch in channel_tuple:
            _validate_channel_name(ch)
            if ch in seen:
                raise ValueError(f"Duplicate channel {ch!r} in DaqStreamConfig.")
            seen.add(ch)
        object.__setattr__(self, "channels", channel_tuple)

        scan_rate = _validate_finite_float("scan_rate_hz", self.scan_rate_hz)
        if scan_rate <= 0:
            raise ValueError(f"scan_rate_hz must be > 0, got {scan_rate}.")
        object.__setattr__(self, "scan_rate_hz", scan_rate)

        object.__setattr__(
            self, "scans_per_read", _validate_int("scans_per_read", self.scans_per_read, minimum=1)
        )

        if self.input_range_v is not None:
            input_range = _validate_finite_float("input_range_v", self.input_range_v)
            if input_range <= 0:
                raise ValueError(f"input_range_v must be > 0 when specified, got {input_range}.")
            object.__setattr__(self, "input_range_v", input_range)

        if not isinstance(self.channel_labels, Mapping):
            raise TypeError("channel_labels must be a mapping of channel name to label.")
        copied_labels: dict[str, str] = {}
        for ch, label in self.channel_labels.items():
            if ch not in seen:
                raise ValueError(f"channel_labels key {ch!r} is not in configured channels.")
            if not isinstance(label, str) or not label.strip():
                raise ValueError(f"Label for channel {ch!r} must be a non-empty string.")
            copied_labels[ch] = label.strip()
        object.__setattr__(self, "channel_labels", copied_labels)


@dataclass
class DaqStreamBlock:
    """One block of raw uncalibrated voltages (V) from LabJack T7 stream mode."""

    timestamps: np.ndarray
    voltages: dict[str, np.ndarray]
    scan_rate_hz: float
    device_backlog: int = 0
    ljm_backlog: int = 0
    time_base: str = "unix_epoch"
    unit: str = "V"
    is_simulated: bool = False

    def __post_init__(self) -> None:
        """Normalize arrays to 1D float64 and check lengths and metadata."""
        ts = _as_1d_float64("timestamps", self.timestamps)
        if ts.size < 1:
            raise ValueError("timestamps must contain at least one scan.")
        self.timestamps = ts

        if not isinstance(self.voltages, Mapping) or not self.voltages:
            raise ValueError("voltages must be a non-empty mapping of channel to 1D array.")

        normalized: dict[str, np.ndarray] = {}
        for channel, raw_values in self.voltages.items():
            _validate_channel_name(channel)
            arr = _as_1d_float64(f"voltages[{channel!r}]", raw_values)
            if arr.shape != ts.shape:
                raise ValueError(
                    f"voltages[{channel!r}] length ({arr.size}) does not match "
                    f"timestamps length ({ts.size})."
                )
            normalized[channel] = arr
        self.voltages = normalized

        scan_rate = _validate_finite_float("scan_rate_hz", self.scan_rate_hz)
        if scan_rate <= 0:
            raise ValueError(f"scan_rate_hz must be > 0, got {scan_rate}.")
        self.scan_rate_hz = scan_rate

        self.device_backlog = _validate_int("device_backlog", self.device_backlog, minimum=0)
        self.ljm_backlog = _validate_int("ljm_backlog", self.ljm_backlog, minimum=0)

        if not isinstance(self.time_base, str) or not self.time_base.strip():
            raise ValueError("time_base must be a non-empty string.")
        if not isinstance(self.unit, str) or not self.unit.strip():
            raise ValueError("unit must be a non-empty string.")
        if not isinstance(self.is_simulated, bool):
            raise TypeError(
                f"is_simulated must be a bool, got {type(self.is_simulated).__name__}."
            )

    @property
    def scan_count(self) -> int:
        """Number of scans in this block."""
        return int(self.timestamps.size)

    @property
    def channel_names(self) -> tuple[str, ...]:
        """Ordered channel names in this block."""
        return tuple(self.voltages.keys())
