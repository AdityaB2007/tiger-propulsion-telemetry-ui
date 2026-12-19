# TPG Ground Station Telemetry UI

Desktop ground-station application for the **Tiger Propulsion Group (TPG)** at Louisiana State University (LSU), built with **PySide6**, **pyqtgraph**, **NumPy**, and **pyserial**.

It displays live measurements, plots time-series data, and saves raw CSV logs while keeping the app responsive by running hardware acquisition and logging on background threads.

> **Status:** Active development. The core UI, background workers, raw CSV loggers, LabJack T7 LJM stream adapter, raw serial monitor, and isolated test simulators are implemented and tested. Final hardware wiring, calibration curves, and the flight telemetry packet format are waiting on confirmation from the DAQ and Avionics leads (see [Open Hardware Items](#open-hardware-items-not-yet-finalized)).

---

## How It Follows the TPG Pre-PDR Architecture

The Fall 2026 Pre-PDR defines **two separate data paths**. This application keeps them strictly separate on different tabs, with separate data models, background workers, and CSV log schemas so they are never mixed up.

### 1. Ground DAQ Path (Static-Fire Testing — LabJack T7)

- **Sensors:** load cells (`2 mV/V` raw bridge output, axial compression thrust), gauge pressure transducers (`0–1000 psi`, nominal chamber `300–500 psi`), Type K thermocouples (`-200 °C` to `1250 °C`), and flow sensors (listed in requirements; model TBD).
- **Hardware:** **LabJack T7** with **14 analog inputs (`AIN0`–`AIN13`)** and a **16-bit ADC**, operated in **stream mode** via LabJack's **LJM** library.
- **Proposed scan rate:** **1 kHz** (1000 scans/s).
  - *PDR limitation:* while running in stream mode at 1 kHz, the T7 cannot perform simultaneous standard output operations. The dashed link to the Controls system is marked `Data path TBD` in the PDR.
- **Input range:** left as **Unconfigured (Hardware Default)** in the UI until the final choice is confirmed (`±10 V, ±5 V, ±1 V` in the requirements table vs `0–5 V, 0–10 V` on the selection slide).
- **What the app does:** reads raw voltages (`V`), plots them live with peak auto-downsampling, shows `Latest / Min / Max / Mean` stats and backlog counters, and optionally logs raw uncalibrated voltages to CSV.

### 2. Flight Telemetry Path (In-Flight Avionics — RF Link)

- **Flight computer:** custom **STM32U3C5ZI** PCB powered by isolated **LiFePO4** batteries (`3.3 V` regulated standard operation).
- **Onboard sensors:** **BMP581** barometric pressure (`300–1250 hPa`, `480 Hz`), **LSM6DSV320XTR** 6-axis IMU (primary), **ADXL357BBEZ-RL7** 3-axis accelerometer (backup), and **MAX-M10S-00B** GPS.
- **RF link:** **TI LAUNCHXL-CC1352P-2** sub-GHz transceiver (`50,000 ft` range target, **1 packet/second**).
- **What the app does:** lets the operator pick a real OS serial port, enter the confirmed baud rate, inspect incoming raw bytes in hex, and plot the six expected telemetry fields below. Packet decoding is intentionally disabled until the RF framing and packet schema are confirmed.

### Expected Telemetry Measurements (`Flight Telemetry` Tab)

| Field | Unit | Status | Source Path |
|---|---|---|---|
| `pressure` | `TBD` | Unconfirmed | Unconfirmed (flight `BMP581` barometer vs ground gauge transducer) |
| `temperature` | `°C (provisional)` | Unconfirmed | Unconfirmed (ground Type K thermocouple vs flight source) |
| `battery_voltage` | `V` | **Confirmed** | Flight avionics (`LiFePO4`, `3.3 V` regulated; not a LabJack T7 channel) |
| `yaw` | `rad (provisional)` | Unconfirmed | Flight avionics onboard IMU (`LSM6DSV320XTR`; not a LabJack T7 channel) |
| `pitch` | `rad (provisional)` | Unconfirmed | Flight avionics onboard IMU (`LSM6DSV320XTR`; not a LabJack T7 channel) |
| `roll` | `rad (provisional)` | Unconfirmed | Flight avionics onboard IMU (`LSM6DSV320XTR`; not a LabJack T7 channel) |

> **Note on rotational units:** Yaw, pitch, and roll are **provisionally in radians**, as instructed by the DAQ lead (Animesh). Confirm the transmitted units before system integration.

### Engineering Rules Enforced in Code

- **No invented hardware settings:** there is no hardcoded COM port, baud rate, packet parser, sensor-to-channel mapping, default input range, or calibration formula.
- **Clear error handling:** missing LabJack drivers, unplugged cables, invalid settings, and disk errors show an error banner in the UI instead of crashing the app.
- **Isolated simulation data:** synthetic test data only comes from `simulation.py`, always sets `is_simulated=True`, turns on an amber `SIMULATION MODE` banner, writes `_SIMULATED` into log filenames, and is rejected by hardware CSV loggers.

---

## Project Structure

| File | Purpose |
|---|---|
| `main.py` | Main window (`TelemetryWindow`) with two separate tabs: `Ground DAQ (LabJack T7)` and `Flight Telemetry (Avionics)`. |
| `telemetry.py` | Data models and metadata: `TelemetryData`, `TELEMETRY_FIELD_METADATA`, `DaqStreamConfig`, and `DaqStreamBlock`. |
| `daq.py` | LabJack T7 LJM stream adapter (`LabJackT7Streamer`). Loads `labjack.ljm` lazily so the app runs even without drivers installed. |
| `receiver.py` | Raw serial port transport (`SerialReceiver`) and OS port discovery (`list_available_ports`). |
| `logger.py` | Separate raw CSV loggers (`GroundDaqCsvLogger` and `TelemetryCsvLogger`) with metadata headers, overwrite protection, and simulation isolation. |
| `simulation.py` | Isolated synthetic generators (`SimulatedDaqStreamer` and `SimulatedTelemetrySource`) for offline testing only. |
| `workers.py` | `RollingTimeSeriesBuffer` (fixed-size NumPy ring buffer) and background `QThread` workers so acquisition never freezes the UI. |
| `tests/` | Automated `unittest` suite covering models, serial handling, CSV loggers, LabJack adapter (mocked), workers, and offscreen UI tests. |
| `requirements.txt` | Core Python dependencies (`PySide6`, `pyqtgraph`, `numpy`, `pyserial`). |

---

## How to Set Up and Run the App

### Prerequisites

- **Python 3.11+** (developed and tested on Python `3.13.5`).
- No LabJack hardware or drivers are required just to launch the app or test with simulation.

### 1. Clone and create a virtual environment (Windows PowerShell)

```powershell
git clone https://github.com/AdityaB2007/tiger-propulsion-telemetry-ui.git
cd tiger-propulsion-telemetry-ui
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

*(On macOS/Linux, activate the virtual environment with `source .venv/bin/activate` instead of `.\.venv\Scripts\Activate.ps1`.)*

### 2. Launch the Ground Station UI

```powershell
python main.py
```

*(Or without activating the venv on Windows: `.\.venv\Scripts\python.exe main.py`.)*

### 3. Optional: Enable Physical LabJack T7 Hardware

The app starts normally without LabJack drivers installed, and the banner at the top of the **Ground DAQ** tab will show `LabJack LJM: Not installed (hardware mode unavailable)` until they are added.

To connect to a real LabJack T7:

1. Install the official **LabJack LJM** software package (driver/native library) from LabJack's website.
2. With `.venv` activated, install the Python wrapper:
   ```powershell
   pip install labjack-ljm
   ```
3. Relaunch `python main.py`. The banner should now read `LabJack LJM: Installed`.

---

## Testing Without Hardware (Simulation Mode)

Both tabs include an isolated simulation option for checking plots and CSV logging without connecting hardware:

- **Ground DAQ (LabJack T7) tab**
  1. Change **Source** from `LabJack T7 (Hardware / LJM)` to `Simulation (Test Only)` — an amber `SIMULATION MODE` banner appears.
  2. Pick channels (`AIN0`–`AIN13`), scan rate (default `1000.0 Hz`), and window size.
  3. Optionally check **Record raw CSV** and choose an output folder (defaults to `.\logs`).
  4. Click **Start Stream** to watch live plots, stats, and row counts, then **Stop Stream** when done.

- **Flight Telemetry (Avionics) tab**
  1. In the **Simulation Only (Offline UI & Logging Test)** box, choose a sample rate (default `1.0 Hz`, matching the PDR's 1 packet/s rate).
  2. Optionally check **Record simulated CSV** and choose an output folder.
  3. Click **Start Simulation** to populate all six telemetry cards and the 2×2 plot grid, then **Stop Simulation** when done.

*(Closing the window stops any active background threads and flushes open CSV logs automatically.)*

---

## Raw CSV Logs

When recording is enabled, each run writes a new timestamped CSV file with `overwrite=False` (it refuses to overwrite existing files):

- **Ground DAQ logs:** `ground_daq_YYYYMMDD_HHMMSS.csv` (or `ground_daq_SIMULATED_YYYYMMDD_HHMMSS.csv`)
  - Columns: `timestamp, AIN..., device_backlog, ljm_backlog, is_simulated`
- **Flight Telemetry logs:** `flight_telemetry_YYYYMMDD_HHMMSS.csv` (or `flight_telemetry_SIMULATED_YYYYMMDD_HHMMSS.csv`)
  - Columns: `timestamp, pressure, temperature, battery_voltage, yaw, pitch, roll, is_simulated`

Every file starts with `# ` comment lines recording the schema, data path, UTC creation time, `is_simulated` flag, units, confirmation status, scan rate, and channel info. Hardware loggers reject simulated data and vice versa.

To load a log in Python while skipping metadata comment lines:

```python
import pandas as pd

df = pd.read_csv("logs/ground_daq_SIMULATED_20261219_200506.csv", comment="#")
```

---

## Running the Automated Tests

The test suite uses Python's built-in `unittest` module (no extra packages needed).

**Windows PowerShell:**

```powershell
$env:QT_QPA_PLATFORM = "offscreen"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

**macOS / Linux:**

```bash
QT_QPA_PLATFORM=offscreen python -m unittest discover -s tests -v
```

All tests run offscreen with mocked hardware interfaces (49 tests currently passing).

---

## Open Hardware Items (Not Yet Finalized)

These items are intentionally left unconfigured until confirmed by the DAQ and Avionics leads:

- [ ] LabJack T7 `AIN0`–`AIN13` channel-to-sensor wiring assignments.
- [ ] Final LabJack T7 analog input voltage range (`±10/±5/±1 V` vs `0–5/0–10 V`).
- [ ] Final stream scan rate and the **Controls system** data path (PDR p. 2, marked TBD).
- [ ] Load cell model, rated capacity, excitation voltage, amplifier, and calibration (pending Structures CAD).
- [ ] Pressure transducer model(s), channel count, output type (`0.5–4.5 V` vs `4–20 mA` with `250 Ω` shunt), and calibration.
- [ ] Thermocouple count, external conditioning, and cold-junction compensation (T7 extended features do not run during stream mode).
- [ ] Flow sensor model and interface specifications.
- [ ] Flight telemetry ground receiver COM port, baud rate, framing, checksum, and packet schema for the `TI LAUNCHXL-CC1352P-2`.
- [ ] Confirmed transmitted units and sources for `pressure`, `temperature`, and `yaw`/`pitch`/`roll` (provisionally radians).
- [ ] COTS backup flight computer model and backup telemetry link.
