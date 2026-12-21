# TPG Ground Station Telemetry UI

Ground station app for the LSU Tiger Propulsion Group (TPG). Built with PySide6, pyqtgraph, NumPy, and pyserial. It plots live data and writes raw CSV logs while keeping hardware I/O and disk writes on background threads so the window stays responsive.

> Status: still in development. The UI, background workers, CSV loggers, LabJack T7 LJM stream adapter, raw serial monitor, and test simulators are working and covered by tests. Final sensor wiring, calibrations, and the RF packet format are waiting on confirmation from the DAQ and Controls leads (listed at the bottom).

## Pre-PDR Architecture

The Fall 2026 Pre-PDR has two separate data paths, so the app puts them on separate tabs with separate models, workers, and CSV schemas so they don't get mixed together.

### Ground DAQ (Static-Fire Testing, LabJack T7)

Sensors include load cells (`2 mV/V` raw bridge output, axial compression thrust), gauge pressure transducers (`0-1000 psi`, nominal chamber `300-500 psi`), Type K thermocouples (`-200 °C` to `1250 °C`), and flow sensors (listed in requirements, model TBD).

They go into a LabJack T7 with 14 analog inputs (`AIN0`-`AIN13`) and a 16-bit ADC running in stream mode through LabJack's LJM library at a proposed 1 kHz scan rate. Per the PDR (p. 4), the T7 can't do normal output operations while in stream mode at 1 kHz, and the Controls system data path is still marked TBD.

Input range defaults to `Unconfigured (Hardware Default)` until the final setting is confirmed (`±10/±5/±1 V` in the requirements table vs `0-5/0-10 V` on the selection slide). The tab plots raw voltages (`V`) with peak auto-downsampling, shows Latest/Min/Max/Mean stats and backlog counts, and optionally writes raw uncalibrated voltages to CSV.

### Flight Telemetry (In-Flight Avionics, RF Link)

The flight computer is a custom `STM32U3C5ZI` PCB powered by two isolated `LiFePO4` batteries (`3.3 V` regulated). Sensors are a `BMP581` barometer (`300-1250 hPa`, `480 Hz`), `LSM6DSV320XTR` 6-axis IMU (primary), `ADXL357BBEZ-RL7` 3-axis accelerometer (backup), and `MAX-M10S-00B` GPS.

Data comes down over a `TI LAUNCHXL-CC1352P-2` sub-GHz RF link (`50,000 ft` range target, 1 packet/s). On the Flight Telemetry tab you pick a real OS serial port, type in the confirmed baud rate, and watch raw bytes in hex. Packet decoding stays disabled until the framing and schema are finalized.

### Telemetry Fields

| Field | Unit | Status | Source Path |
|---|---|---|---|
| `pressure` | `TBD` | Unconfirmed | Unconfirmed (`BMP581` barometer vs ground gauge transducer) |
| `temperature` | `°C (provisional)` | Unconfirmed | Unconfirmed (ground Type K thermocouple vs flight source) |
| `battery_voltage` | `V` | Confirmed | Flight avionics (`LiFePO4`, `3.3 V` regulated; not LabJack T7) |
| `yaw` | `rad (provisional)` | Unconfirmed | Flight avionics IMU (`LSM6DSV320XTR`; not LabJack T7) |
| `pitch` | `rad (provisional)` | Unconfirmed | Flight avionics IMU (`LSM6DSV320XTR`; not LabJack T7) |
| `roll` | `rad (provisional)` | Unconfirmed | Flight avionics IMU (`LSM6DSV320XTR`; not LabJack T7) |

Yaw, pitch, and roll are provisionally in radians per DAQ lead (Animesh). Double-check the transmitted units before integration.

### Rules the Code Follows

- Nothing is hardcoded for unconfirmed hardware: no default COM port, baud rate, packet parser, `AIN` sensor mapping, input range, or calibration formula.
- Missing drivers, serial disconnects, invalid settings, and file errors show an error banner instead of crashing the app.
- Fake data only lives in `simulation.py`, always sets `is_simulated=True`, turns on the yellow `SIMULATION MODE` banner, adds `_SIMULATED` to log filenames, and gets rejected by hardware CSV loggers.

## Files

- `main.py`: `TelemetryWindow` with separate `Ground DAQ (LabJack T7)` and `Flight Telemetry (Avionics)` tabs.
- `telemetry.py`: `TelemetryData`, `TELEMETRY_FIELD_METADATA`, `DaqStreamConfig`, and `DaqStreamBlock`.
- `daq.py`: LabJack T7 LJM stream reader (`LabJackT7Streamer`), lazy-importing `labjack.ljm` so the app runs without drivers.
- `receiver.py`: raw serial wrapper (`SerialReceiver`) and OS port listing (`list_available_ports`).
- `logger.py`: `GroundDaqCsvLogger` and `TelemetryCsvLogger` with metadata headers, no-overwrite default, and simulation isolation.
- `simulation.py`: `SimulatedDaqStreamer` and `SimulatedTelemetrySource` for offline testing only.
- `workers.py`: `RollingTimeSeriesBuffer` and background `QThread` workers.
- `tests/`: `unittest` suite (models, serial, CSV loggers, mocked LJM, workers, offscreen UI).
- `requirements.txt`: `PySide6`, `pyqtgraph`, `numpy`, `pyserial`.

## Setup and Running

Requires Python 3.11+ (tested on 3.13.5). You don't need a LabJack or drivers just to open the app or use simulation mode.

Windows PowerShell:

```powershell
git clone https://github.com/AdityaB2007/tiger-propulsion-telemetry-ui.git
cd tiger-propulsion-telemetry-ui
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

On macOS/Linux, activate the venv with `source .venv/bin/activate`. On Windows without activating, you can run `.\.venv\Scripts\python.exe main.py`.

To connect a physical LabJack T7, install LabJack's LJM software package (driver/DLL), then run `pip install labjack-ljm` inside `.venv` and restart the app. The Ground DAQ banner will switch from `LabJack LJM: Not installed` to `LabJack LJM: Installed`.

## Testing Without Hardware

Both tabs have an isolated simulation mode:

- Ground DAQ tab: set Source to `Simulation (Test Only)` (turns on the yellow banner), pick channels (`AIN0`-`AIN13`), scan rate (default `1000.0 Hz`), and window size, optionally check `Record raw CSV` (defaults to `.\logs`), then click `Start Stream` / `Stop Stream`.
- Flight Telemetry tab: in the `Simulation Only` box, set the rate (default `1.0 Hz`), optionally check `Record simulated CSV`, then click `Start Simulation` / `Stop Simulation`.

Closing the window automatically stops active threads and flushes open CSV logs.

## Raw CSV Logs

Each run creates a new timestamped CSV with `overwrite=False` so existing files aren't overwritten:

- Ground DAQ: `ground_daq_YYYYMMDD_HHMMSS.csv` (or `ground_daq_SIMULATED_YYYYMMDD_HHMMSS.csv`) with columns `timestamp, AIN..., device_backlog, ljm_backlog, is_simulated`.
- Flight Telemetry: `flight_telemetry_YYYYMMDD_HHMMSS.csv` (or `flight_telemetry_SIMULATED_YYYYMMDD_HHMMSS.csv`) with columns `timestamp, pressure, temperature, battery_voltage, yaw, pitch, roll, is_simulated`.

Top lines start with `# ` and record the schema, data path, UTC time, `is_simulated`, units, confirmation flags, scan rate, and channel info. Hardware loggers reject simulated data and vice versa. In pandas (not required by the app itself), load a file with:

```python
import pandas as pd

df = pd.read_csv("logs/ground_daq_SIMULATED_20261219_200506.csv", comment="#")
```

## Tests

Uses Python's built-in `unittest` (49 tests, all mocked/offscreen):

```powershell
# Windows PowerShell
$env:QT_QPA_PLATFORM = "offscreen"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

```bash
# macOS / Linux
QT_QPA_PLATFORM=offscreen python -m unittest discover -s tests -v
```

## Open Hardware Items (Still TBD)

- LabJack T7 `AIN0`-`AIN13` channel-to-sensor wiring.
- Final T7 input voltage range (`±10/±5/±1 V` vs `0-5/0-10 V`).
- Final stream scan rate and Controls system data path (PDR p. 2).
- Load cell model, capacity, excitation, amplifier, and calibration (waiting on Structures CAD).
- Pressure transducer models, count, output type (`0.5-4.5 V` vs `4-20 mA` with `250 Ω` shunt), and calibration.
- Thermocouple count, external conditioning, and cold-junction compensation (T7 extended features don't run in stream mode).
- Flow sensor model and interface.
- Flight RF receiver (`TI LAUNCHXL-CC1352P-2`) COM port, baud rate, framing, checksum, and packet schema.
- Confirmed transmitted units and sources for `pressure`, `temperature`, and `yaw`/`pitch`/`roll` (provisionally radians).
- COTS backup flight computer model and backup telemetry link.
