"""Measurement models and metadata for TPG telemetry and ground DAQ paths.

The TPG PDR documents two distinct acquisition paths that must remain separate:
1. Flight telemetry path (onboard STM32U3C5ZI avionics -> sub-GHz RF link via
   TI LAUNCHXL-CC1352P-2 -> ground station serial/UART interface).
2. Ground DAQ path (load cells, pressure transducers, and thermocouples ->
   LabJack T7 in stream mode via LabJack LJM -> ground computer).

No sensor channel assignments, calibration coefficients, or unconfirmed units
are assumed here.
"""

from dataclasses import dataclass, field
import math
import time
from typing import Mapping

import numpy as np

# Ground DAQ hardware constants explicitly documented in the DAQ PDR (page 4).
LABJACK_T7_ANALOG_CHANNELS: tuple[str, ...] = tuple(f"AIN{i}" for i in range(14))
LABJACK_T7_PROPOSED_SCAN_RATE_HZ: float = 1000.0


def _validate_finite_float(name: str, value: float) -> float:
    """Validate that a value is a real, finite number (excluding booleans)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return result


def _validate_int(name: str, value: int, *, minimum: int) -> int:
    """Validate that a value is an integer (excluding booleans) >= minimum."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}.")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}.")
    return value


def _validate_channel_name(channel: str) -> str:
    """Validate that a channel name is a documented LabJack T7 analog input."""
    if not isinstance(channel, str) or channel not in LABJACK_T7_ANALOG_CHANNELS:
        raise ValueError(
            f"Channel {channel!r} is invalid; expected one of {LABJACK_T7_ANALOG_CHANNELS[0]}"
            f"..{LABJACK_T7_ANALOG_CHANNELS[-1]}."
        )
    return channel


@dataclass(frozen=True)
class MeasurementMetadata:
    """Explicit unit, confirmation status, and source-path metadata for a field."""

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
            "PDR documents BMP581 barometric pressure (300-1250 hPa) on flight "
            "avionics and gauge pressure transducers (0-1000 psi) on ground DAQ. "
            "Confirm transmitted source and unit."
        ),
    ),
    "temperature": MeasurementMetadata(
        field_name="temperature",
        label="Temperature",
        unit="°C (provisional)",
        unit_confirmed=False,
        source_path="unconfirmed",
        notes=(
            "Ground DAQ PDR specifies Type K thermocouples (-200 to 1250 °C); "
            "flight telemetry temperature source and transmitted unit are unconfirmed."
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
            "regulated standard operation. Not a LabJack T7 ground DAQ sensor."
        ),
    ),
    "yaw": MeasurementMetadata(
        field_name="yaw",
        label="Yaw",
        unit="rad (provisional)",
        unit_confirmed=False,
        source_path="flight_avionics",
        notes=(
            "Provisionally represented in radians per DAQ lead (Animesh); confirm "
            "transmitted units before system integration. Originates from onboard "
            "IMU (LSM6DSV320XTR), not LabJack T7."
        ),
    ),
    "pitch": MeasurementMetadata(
        field_name="pitch",
        label="Pitch",
        unit="rad (provisional)",
        unit_confirmed=False,
        source_path="flight_avionics",
        notes=(
            "Provisionally represented in radians per DAQ lead (Animesh); confirm "
            "transmitted units before system integration. Originates from onboard "
            "IMU (LSM6DSV320XTR), not LabJack T7."
        ),
    ),
    "roll": MeasurementMetadata(
        field_name="roll",
        label="Roll",
        unit="rad (provisional)",
        unit_confirmed=False,
        source_path="flight_avionics",
        notes=(
            "Provisionally represented in radians per DAQ lead (Animesh); confirm "
            "transmitted units before system integration. Originates from onboard "
            "IMU (LSM6DSV320XTR), not LabJack T7."
        ),
    ),
}


@dataclass
class TelemetryData:
    """Stores a single set of expected ground-station telemetry measurements.

    Yaw, pitch, and roll are provisionally represented in radians.
    Confirm the transmitted units with Animesh before system integration.

    Note: These six fields do not all originate from the LabJack T7 ground DAQ.
    See :data:`TELEMETRY_FIELD_METADATA` for each field's confirmation status
    and source path.
    """

    pressure: float
    temperature: float
    battery_voltage: float
    yaw: float
    pitch: float
    roll: float
    timestamp: float = field(default_factory=time.time)
    is_simulated: bool = False

    def __post_init__(self) -> None:
        """Validate and normalize numeric fields and simulation flag."""
        self.pressure = _validate_finite_float("pressure", self.pressure)
        self.temperature = _validate_finite_float("temperature", self.temperature)
        self.battery_voltage = _validate_finite_float("battery_voltage", self.battery_voltage)
        self.yaw = _validate_finite_float("yaw", self.yaw)
        self.pitch = _validate_finite_float("pitch", self.pitch)
        self.roll = _validate_finite_float("roll", self.roll)
        self.timestamp = _validate_finite_float("timestamp", self.timestamp)
        if not isinstance(self.is_simulated, bool):
            raise TypeError(
                f"is_simulated must be a bool, got {type(self.is_simulated).__name__}."
            )

    def to_dict(self) -> dict[str, float | bool]:
        """Return an explicit dictionary representation of all fields."""
        return {
            "pressure": self.pressure,
            "temperature": self.temperature,
            "battery_voltage": self.battery_voltage,
            "yaw": self.yaw,
            "pitch": self.pitch,
            "roll": self.roll,
            "timestamp": self.timestamp,
            "is_simulated": self.is_simulated,
        }


@dataclass(frozen=True)
class DaqStreamConfig:
    """Configuration for a LabJack T7 ground DAQ stream acquisition session.

    Channel assignments and input ranges must be explicitly supplied rather than
    assumed, because the PDR does not finalize AIN-to-sensor mappings.
    """

    channels: tuple[str, ...]
    scan_rate_hz: float
    scans_per_read: int
    input_range_v: float | None = None
    channel_labels: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate channel list, scan rate, block size, range, and labels."""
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

        scans_per_read = _validate_int("scans_per_read", self.scans_per_read, minimum=1)
        object.__setattr__(self, "scans_per_read", scans_per_read)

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
                raise ValueError(
                    f"channel_labels key {ch!r} is not present in configured channels."
                )
            if not isinstance(label, str) or not label.strip():
                raise ValueError(f"Label for channel {ch!r} must be a non-empty string.")
            copied_labels[ch] = label.strip()
        object.__setattr__(self, "channel_labels", copied_labels)


@dataclass
class DaqStreamBlock:
    """One block of raw voltage samples from LabJack T7 stream mode.

    Stores raw uncalibrated voltages (``V``) as required by the DAQ PDR (pages
    2-4) for live plotting and raw-data logging. This model is intentionally
    separate from :class:`TelemetryData`.
    """

    timestamps: np.ndarray
    voltages: dict[str, np.ndarray]
    scan_rate_hz: float
    device_backlog: int = 0
    ljm_backlog: int = 0
    time_base: str = "unix_epoch"
    unit: str = "V"
    is_simulated: bool = False

    def __post_init__(self) -> None:
        """Coerce arrays to 1D float64 and validate shapes, values, and metadata."""
        try:
            ts = np.asarray(self.timestamps, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"timestamps must be convertible to float64 array: {exc}") from exc

        if ts.ndim != 1:
            raise ValueError(f"timestamps must be a 1D array, got shape {ts.shape}.")
        if ts.size < 1:
            raise ValueError("timestamps must contain at least one scan.")
        if not np.all(np.isfinite(ts)):
            raise ValueError("timestamps must contain only finite values.")
        self.timestamps = ts

        if not isinstance(self.voltages, Mapping) or not self.voltages:
            raise ValueError("voltages must be a non-empty mapping of channel to 1D array.")

        normalized_voltages: dict[str, np.ndarray] = {}
        for channel, raw_values in self.voltages.items():
            _validate_channel_name(channel)
            try:
                arr = np.asarray(raw_values, dtype=np.float64)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"voltages[{channel!r}] must be convertible to float64 array: {exc}"
                ) from exc
            if arr.ndim != 1:
                raise ValueError(
                    f"voltages[{channel!r}] must be a 1D array, got shape {arr.shape}."
                )
            if arr.shape != ts.shape:
                raise ValueError(
                    f"voltages[{channel!r}] length ({arr.size}) does not match "
                    f"timestamps length ({ts.size})."
                )
            if not np.all(np.isfinite(arr)):
                raise ValueError(
                    f"voltages[{channel!r}] must contain only finite values."
                )
            normalized_voltages[channel] = arr
        self.voltages = normalized_voltages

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
        """Return the number of scans in this block."""
        return int(self.timestamps.size)

    @property
    def channel_names(self) -> tuple[str, ...]:
        """Return the ordered tuple of channel names in this block."""
        return tuple(self.voltages.keys())
