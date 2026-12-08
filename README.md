# DPP3 Inline

Lightweight acquisition and analysis program for KETEK DPP3-based X-ray detectors (VIAMP, AXAS 3.0,
VICO-DV/AV 3.0). It talks to the DPP3 directly over Ethernet using KETEK's low-level protocol. It does
not need VICOLib or VICOScope.

* All DPP3 controls from VICOScope: run start/stop/resume, the four stop conditions, pulse-processing
  filters, thresholds, baseline, gain/offset, MCA format, dynamic reset, parameter-set save/load,
  event scope, board temperature, MCU status, Ethernet settings, raw parameter access and MCU pass-through.
* Repeated short measurements (0.1 s default) with no dead gaps between frames.
* Fast fitting: tabulated lines with a detector resolution model and polynomial background, solved
  as weighted linear least squares (≈ 60 µs per fit). An optional free single-peak fit takes ≈ 0.6 ms.
* Calibration functions (linear, quadratic, power, table) built from reference samples, with a
  target ± tolerance check (OK / HIGH / LOW) and a trend plot.
* CSV results log, .mca spectrum files (PyMca-compatible), and a headless mode for unattended line use.
* A built-in DPP3 simulator that speaks the same protocol, for testing without hardware.

## Install

Python 3.10 or newer.

```
pip install -r requirements.txt
python -m dpp3inline            # GUI
```

On Windows you can double-click `run_dpp3inline.bat`.

## Connecting to the detector

1. The DPP3 listens on **port 3141** over TCP or UDP (DPP3 parameter 97 selects which). The IP
   address is whatever was set with VICOScope or VICOUpdate. If you don't know it, connect once with
   VICOScope and read it there.
2. Enter the IP address, port 3141 and the protocol, then press **Connect**. The device info line shows
   the firmware, MAC address, board temperature and MCU flags (PWR/RDY/ARDY).
3. Tick **Use built-in simulator** to try everything without hardware.

Only one program can control the DPP3 at a time. Close VICOScope first.

## Acquisition modes

| Mode | What it does | When to use |
|---|---|---|
| Repeat: continuous | One run is started and never stopped. Each frame reads the cumulative MCA and statistics, then subtracts the previous read. The run restarts automatically before any bin can overflow. | In-line monitoring. No dead gaps; frame length jitters by about 1 ms. |
| Repeat: preset run per frame | Each frame is its own run with a real-time stop condition. | When every frame must be exactly the set length. Costs about 3–4 % dead gap at 0.1 s. |
| Single run | Works like VICOScope: one run with a stop condition (none, live time, real time, input counts or output counts), with resume. The display updates while it runs. | Reference measurements, setup work. |

Each frame is fitted on its own. The **rolling window** (last N frames, summed spectra) is fitted
too, and that is the value shown in large type and used for the OK/HIGH/LOW status. Summing spectra
before fitting is better than averaging per-frame fits when counts are low.

How precise is 0.1 s? With about 20 kcps input and about 9000 cps in Si Kα, one frame gives roughly
±3.5 % (1σ) on the Si rate. A 10-frame window (1 s) gives roughly ±1.1 %. The fit reports its own
uncertainty for every value. Choose the window length from the precision you need.

## Analysis setup (Analysis tab)

1. **Energy calibration.** Start from the DPP gain and offset (5461 ≈ 5 eV/bin), then refine it.
   * *Two-point*: fits the peaks nearest E1 and E2 (default Al Kα and Si Kα) in the cumulative spectrum.
   * *Auto-tune*: fits a small global line shift and the noise FWHM on a well-counted spectrum
     (≥ 20 000 counts). At 100 ns peaking time the resolution is dominated by noise, so this matters.
2. **Line fit.** Tick the line groups and set the region, which you can also drag on the spectrum,
   and the background order. The default for your 5 kV Rh tube in an air path is Al, Si, Rh-L and Ar
   over 1.15–3.4 keV with a linear background.
3. **Calibration.** Choose the signal: the rate of a line group in counts per live second, or its
   ratio to another group. Ratio to Rh-L scatter compensates tube-current drift. Put a reference
   sample under the beam, type its known value and press *Add current window signal as reference
   point*. Repeat with more references, then *Fit function to reference points* and *Apply calibration*.
   Set a target and tolerance to get the OK/HIGH/LOW status.

Line energies are tabulated values. Kβ/Kα and Rh-L ratios are approximate; check them against your
own spectra or xrfit if you need better.

## Logging

Tick *Write results CSV* (repeat modes). Each run creates `results_YYYYMMDD_HHMMSS.csv` with one row
per frame: timing, ICR, OCR, dead time, board temperature, per-frame and window rates with
uncertainties, calibrated values and status, and read/analysis times. Set *Save spectrum every N
frames* to also keep .mca files.

## Headless / unattended

Save the configuration from the GUI (File → Save configuration), then run:

```
python -m dpp3inline.headless --config line_config.json --out D:\xrf_data
```

It logs to CSV, prints a status line every second, and reconnects automatically after
communication errors. Stop it with Ctrl+C.

## Using the driver from your own code

```python
from dpp3inline import DPP3
from dpp3inline.protocol import StopCondition

with DPP3("192.168.0.100", protocol="tcp") as d:
    d.set_setting("slow_peaking_us", 0.1)
    d.set_stop_condition(StopCondition.REAL_TIME, 0.1)
    d.start()
    ...
    spectrum, stats = d.snapshot()     # numpy array, RunStats(real_time, live_time, icr, ocr, ...)
```

## Tests

```
python -m pytest -q tests
```

The tests run the driver, both acquisition modes and the fits against the simulator over TCP and UDP.

## Status and limits

* **Tested against the simulator only, not real hardware yet.** The protocol follows KETEK's
  documents: *DPP3 Basic Communication rev. 1.0*, *DPP3 Complete Parameter Set Overview* (Apr 2025)
  and *DPP3 Manual rev. 0.9*. The EPICS `ketek` driver (Mark Rivers) was used to cross-check port
  3141 and the frame handling. Check these first on the real detector:
  * an MCA read over UDP (multi-datagram reassembly) and over TCP;
  * that the live time from the DPP matches real time × OCR/ICR (you can switch the source);
  * the board temperature and MCU flags.
* **Detector-side controls (SDD high voltage, TEC/cooling, SDD temperature) are not implemented.**
  On VIAMP/AXAS these go through the DPP3's MCU pass-through (parameter 71), using a datagram format
  KETEK documents separately ("Definition_MCU_Datagram"). It is not in the public documents. The raw
  pass-through is on the Diagnostics tab. Once the format is taken from KETEK or from the VICOLib
  source on ketek.net, adding typed functions is straightforward.
* USB is not supported, only Ethernet.
* Spectra are saved as .mca and .csv. KETEK's .vspc format is not written.
* Event-scope sample formatting (signed or unsigned 24-bit) is a guess for filter outputs; use the
  *Signed* box.
