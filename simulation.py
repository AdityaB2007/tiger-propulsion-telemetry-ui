"""Isolated synthetic data generators for offline UI and logging tests.

All outputs produced by this module are synthetic test signals and are
unconditionally labeled with ``is_simulated=True``. They do NOT represent
actual sensor measurements, calibration curves, or decoded flight telemetry
packets.
"""

import math
import time
from types import TracebackType

import numpy as np

from telemetry import DaqStreamBlock, DaqStreamConfig, TelemetryData


class SimulatedDaqStreamer:
    """Generates synthetic raw-voltage blocks matching LabJack T7 stream shape.

    Mirrors :class:`daq.LabJackT7Streamer`'s stream lifecycle solely for
    offline testing of plotting and CSV logging. Every emitted block sets
    ``is_simulated=True``.
    """

    def __init__(self, config: DaqStreamConfig, *, seed: int | None = None) -> None:
        """Initialize the simulated DAQ stream source.

        Args:
            config: Explicit :class:`DaqStreamConfig` defining channels, scan
                rate, and block size.
            seed: Optional RNG seed for reproducible test signals.

        Raises:
            TypeError: If ``config`` is not a :class:`DaqStreamConfig`.
        """
        if not isinstance(config, DaqStreamConfig):
            raise TypeError(
                f"config must be a DaqStreamConfig, got {type(config).__name__}."
            )
        self.config: DaqStreamConfig = config
        self._rng: np.random.Generator = np.random.default_rng(seed)
        self._is_streaming: bool = False
        self._stream_start_time: float = 0.0
        self._scans_read: int = 0

    @property
    def is_streaming(self) -> bool:
        """Return whether the simulated stream is currently running."""
        return self._is_streaming

    def start_stream(self) -> float:
        """Start synthetic block generation and return the configured scan rate."""
        self._is_streaming = True
        self._stream_start_time = time.time()
        self._scans_read = 0
        return self.config.scan_rate_hz

    def read_block(self) -> DaqStreamBlock:
        """Return one block of clearly labeled synthetic voltage samples (``V``).

        Raises:
            RuntimeError: If called before :meth:`start_stream`.
        """
        if not self._is_streaming:
            raise RuntimeError("Simulated DAQ streamer is not running.")

        n_scans = self.config.scans_per_read
        sample_indices = self._scans_read + np.arange(n_scans, dtype=np.float64)
        elapsed = sample_indices / self.config.scan_rate_hz
        timestamps = self._stream_start_time + elapsed

        voltages: dict[str, np.ndarray] = {}
        for idx, channel in enumerate(self.config.channels):
            freq_hz = 0.5 + 0.25 * idx
            phase = 0.6 * idx
            wave = 2.5 + 1.8 * np.sin(2.0 * math.pi * freq_hz * elapsed + phase)
            noise = self._rng.normal(0.0, 0.01, size=n_scans)
            voltages[channel] = np.clip(wave + noise, 0.5, 4.5)

        self._scans_read += n_scans
        return DaqStreamBlock(
            timestamps=timestamps,
            voltages=voltages,
            scan_rate_hz=self.config.scan_rate_hz,
            device_backlog=0,
            ljm_backlog=0,
            time_base="unix_epoch",
            unit="V",
            is_simulated=True,
        )

    def stop_stream(self) -> None:
        """Stop synthetic block generation."""
        self._is_streaming = False

    def __enter__(self) -> "SimulatedDaqStreamer":
        """Start the simulated stream and return this streamer."""
        self.start_stream()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Stop the simulated stream on context exit."""
        self.stop_stream()


class SimulatedTelemetrySource:
    """Generates synthetic :class:`TelemetryData` samples for offline testing.

    Defaults to ``rate_hz=1.0`` to mirror the PDR's 1 packet/second telemetry
    cadence (PDF p. 27). Every emitted sample sets ``is_simulated=True``.
    """

    def __init__(self, *, rate_hz: float = 1.0, seed: int | None = None) -> None:
        """Initialize the simulated telemetry sample generator.

        Args:
            rate_hz: Synthetic sample cadence in Hz (must be finite and > 0).
            seed: Optional RNG seed for reproducible test signals.

        Raises:
            TypeError: If ``rate_hz`` is not a real number.
            ValueError: If ``rate_hz`` is not finite and > 0.
        """
        if isinstance(rate_hz, bool) or not isinstance(rate_hz, (int, float)):
            raise TypeError(f"rate_hz must be a real number, got {type(rate_hz).__name__}.")
        rate = float(rate_hz)
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError(f"rate_hz must be finite and > 0, got {rate_hz!r}.")

        self.rate_hz: float = rate
        self._rng: np.random.Generator = np.random.default_rng(seed)
        self._sample_index: int = 0
        self._start_time: float | None = None

    def reset(self) -> None:
        """Reset sample counter and synthetic start timestamp."""
        self._sample_index = 0
        self._start_time = None

    def next_sample(self) -> TelemetryData:
        """Generate the next synthetic :class:`TelemetryData` sample."""
        if self._start_time is None:
            self._start_time = time.time()

        t_rel = self._sample_index / self.rate_hz
        timestamp = self._start_time + t_rel

        sample = TelemetryData(
            pressure=101.0 + 5.0 * math.sin(0.2 * t_rel) + float(self._rng.normal(0.0, 0.1)),
            temperature=25.0 + 2.0 * math.sin(0.05 * t_rel) + float(self._rng.normal(0.0, 0.05)),
            battery_voltage=3.3 + float(self._rng.normal(0.0, 0.01)),
            yaw=0.25 * math.sin(0.3 * t_rel),
            pitch=0.15 * math.cos(0.25 * t_rel),
            roll=0.1 * math.sin(0.4 * t_rel),
            timestamp=timestamp,
            is_simulated=True,
        )
        self._sample_index += 1
        return sample
