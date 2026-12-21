"""Synthetic data generators for offline UI and logging tests.

Everything produced here is fake test data and always sets is_simulated=True.
"""

import math
import time

import numpy as np

from telemetry import DaqStreamBlock, DaqStreamConfig, TelemetryData


class SimulatedDaqStreamer:
    """Generates fake raw-voltage blocks shaped like LabJack T7 stream reads."""

    def __init__(self, config: DaqStreamConfig, *, seed: int | None = None) -> None:
        if not isinstance(config, DaqStreamConfig):
            raise TypeError(f"config must be a DaqStreamConfig, got {type(config).__name__}.")
        self.config: DaqStreamConfig = config
        self._rng = np.random.default_rng(seed)
        self._is_streaming = False
        self._stream_start_time = 0.0
        self._scans_read = 0

    @property
    def is_streaming(self) -> bool:
        return self._is_streaming

    def start_stream(self) -> float:
        self._is_streaming = True
        self._stream_start_time = time.time()
        self._scans_read = 0
        return self.config.scan_rate_hz

    def read_block(self) -> DaqStreamBlock:
        if not self._is_streaming:
            raise RuntimeError("Simulated DAQ streamer is not running.")

        n = self.config.scans_per_read
        elapsed = (self._scans_read + np.arange(n, dtype=np.float64)) / self.config.scan_rate_hz
        voltages: dict[str, np.ndarray] = {}
        for idx, ch in enumerate(self.config.channels):
            wave = 2.5 + 1.8 * np.sin(2.0 * math.pi * (0.5 + 0.25 * idx) * elapsed + 0.6 * idx)
            voltages[ch] = np.clip(wave + self._rng.normal(0.0, 0.01, size=n), 0.5, 4.5)

        self._scans_read += n
        return DaqStreamBlock(
            timestamps=self._stream_start_time + elapsed,
            voltages=voltages,
            scan_rate_hz=self.config.scan_rate_hz,
            is_simulated=True,
        )

    def stop_stream(self) -> None:
        self._is_streaming = False

    def __enter__(self) -> "SimulatedDaqStreamer":
        self.start_stream()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop_stream()


class SimulatedTelemetrySource:
    """Generates fake TelemetryData samples (1 Hz default, matching PDR p. 27)."""

    def __init__(self, *, rate_hz: float = 1.0, seed: int | None = None) -> None:
        if isinstance(rate_hz, bool) or not isinstance(rate_hz, (int, float)):
            raise TypeError(f"rate_hz must be a real number, got {type(rate_hz).__name__}.")
        rate = float(rate_hz)
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError(f"rate_hz must be finite and > 0, got {rate_hz!r}.")

        self.rate_hz: float = rate
        self._rng = np.random.default_rng(seed)
        self._sample_index = 0
        self._start_time: float | None = None

    def reset(self) -> None:
        self._sample_index = 0
        self._start_time = None

    def next_sample(self) -> TelemetryData:
        if self._start_time is None:
            self._start_time = time.time()

        t = self._sample_index / self.rate_hz
        sample = TelemetryData(
            pressure=101.0 + 5.0 * math.sin(0.2 * t) + float(self._rng.normal(0.0, 0.1)),
            temperature=25.0 + 2.0 * math.sin(0.05 * t) + float(self._rng.normal(0.0, 0.05)),
            battery_voltage=3.3 + float(self._rng.normal(0.0, 0.01)),
            yaw=0.25 * math.sin(0.3 * t),
            pitch=0.15 * math.cos(0.25 * t),
            roll=0.1 * math.sin(0.4 * t),
            timestamp=self._start_time + t,
            is_simulated=True,
            parachute_deployed=(t >= 5.0),
        )
        self._sample_index += 1
        return sample
