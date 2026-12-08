"""Repeated short acquisitions (e.g. every 0.1 s) with per-frame analysis.

Two frame modes:

* "continuous" (default, no dead gaps): the DPP3 run is started once and never stopped. Every
  frame period the cumulative MCA and run statistics are read and the previous read is
  subtracted. The run is restarted automatically before any bin can overflow.
* "preset": each frame is its own run with a real-time stop condition. Exact frame length, but a
  few ms of dead gap per frame for the start/poll/read round trips.

The engine runs in its own thread and hands Frame objects to a callback (GUI or headless logger).
"""
from __future__ import annotations

import csv
import json
import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field, asdict
from datetime import datetime

import numpy as np

from .analysis import Calibration, EnergyCal, FitResult, LineFit, LineFitConfig, fit_peak, PeakResult
from .device import DPP3
from .protocol import RunStats, StopCondition
from .transport import TransportError


@dataclass
class Frame:
    index: int
    wall_time: float                  # unix time at end of frame
    spectrum: np.ndarray              # counts in this frame
    real_time: float
    live_time: float
    input_counts: int
    output_counts: int
    cumulative: np.ndarray | None = None
    fit: FitResult | None = None              # fit of this frame
    fit_avg: FitResult | None = None          # fit of the rolling window sum
    avg_live_time: float = 0.0
    quantities: dict = field(default_factory=dict)   # name -> (signal, sig_err, q, q_err, status) for window
    quantities_frame: dict = field(default_factory=dict)
    peak: PeakResult | None = None
    read_ms: float = 0.0
    analysis_ms: float = 0.0
    board_temp_c: float = float("nan")

    @property
    def icr(self):
        return self.input_counts / self.live_time if self.live_time > 0 else 0.0

    @property
    def ocr(self):
        return self.output_counts / self.real_time if self.real_time > 0 else 0.0

    @property
    def dead_frac(self):
        return 1 - self.output_counts / self.input_counts if self.input_counts else 0.0


@dataclass
class AcqConfig:
    frame_s: float = 0.1
    mode: str = "continuous"            # continuous | preset | single
    single_stop: int = 2                # single mode: StopCondition (0 none, 1 live, 2 real, 3 in, 4 out)
    single_value: float = 10.0          # seconds or counts
    single_resume: bool = False
    average_frames: int = 10            # rolling window for the averaged result
    max_frames: int = 0                 # 0 = run until stopped
    live_time_source: str = "dpp"       # dpp | ratio  (ratio = real x OCR/ICR)
    restart_fill: float = 0.5           # continuous: restart run when a bin reaches this fraction of max
    peak_roi_kev: tuple | None = None   # optional free-peak fit region
    temp_every_s: float = 5.0


@dataclass
class AnalysisSetup:
    cal: EnergyCal = field(default_factory=EnergyCal)
    fit: LineFitConfig = field(default_factory=LineFitConfig)
    calibrations: list[Calibration] = field(default_factory=list)

    def to_dict(self):
        return {"cal": asdict(self.cal), "fit": asdict(self.fit),
                "calibrations": [c.to_dict() for c in self.calibrations]}

    @classmethod
    def from_dict(cls, d):
        fit = dict(d.get("fit", {}))
        if "roi_kev" in fit:
            fit["roi_kev"] = tuple(fit["roi_kev"])
        return cls(EnergyCal(**d.get("cal", {})), LineFitConfig(**fit),
                   [Calibration.from_dict(c) for c in d.get("calibrations", [])])


class Analyzer:
    """Holds the precomputed fit and evaluates frames. Rebuilt when the setup changes."""

    def __init__(self, setup: AnalysisSetup, nbins: int):
        self.setup, self.nbins = setup, nbins
        self.linefit = LineFit(setup.cal, setup.fit, nbins) if setup.fit.elements else None

    def run(self, spectrum, live_time):
        if self.linefit is None:
            return None, {}
        r = self.linefit.fit(spectrum, live_time)
        q = {}
        for c in self.setup.calibrations:
            s, ss, v, vs = c.quantity(r.lines)
            q[c.name] = (s, ss, v, vs, c.status(v))
        return r, q


class AcquisitionEngine:
    def __init__(self, dev: DPP3, cfg: AcqConfig, setup: AnalysisSetup, on_frame=None, on_error=None,
                 on_status=None):
        self.dev, self.cfg, self.setup = dev, cfg, setup
        self.on_frame, self.on_error, self.on_status = on_frame, on_error, on_status
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._analyzer: Analyzer | None = None
        self._dirty = True
        self.window: deque = deque()
        self.cumulative: np.ndarray | None = None
        self.loggers: list = []

    # -- control
    @property
    def running(self):
        return self._thread is not None and self._thread.is_alive()

    def start(self):
        if self.running:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="dpp3-acq", daemon=True)
        self._thread.start()

    def stop(self, wait=True):
        self._stop.set()
        if wait and self._thread:
            self._thread.join(timeout=5)

    def update_setup(self, setup: AnalysisSetup | None = None):
        with self._lock:
            if setup is not None:
                self.setup = setup
            self._dirty = True

    def window_spectrum(self):
        with self._lock:
            if not self.window:
                return None
            return np.sum([w[0] for w in self.window], axis=0)

    def clear_cumulative(self):
        with self._lock:
            self.cumulative = None
            self.window.clear()

    # -- internals
    def _status(self, msg):
        if self.on_status:
            self.on_status(msg)

    def _analyzer_for(self, nbins):
        with self._lock:
            if self._dirty or self._analyzer is None or self._analyzer.nbins != nbins:
                try:
                    self._analyzer = Analyzer(self.setup, nbins)
                except Exception as e:     # bad ROI etc.: keep acquiring, report once
                    self._analyzer = None
                    if self.on_error:
                        self.on_error(f"analysis disabled: {e}")
                self._dirty = False
            return self._analyzer

    def _live(self, st_real, st_live, n_in, n_out):
        if self.cfg.live_time_source == "ratio" and n_in > 0:
            return st_real * n_out / n_in
        return st_live

    def _loop(self):
        dev, cfg = self.dev, self.cfg
        idx = 0
        try:
            nbins, bpb = dev.mca_format()
            cap = (1 << (8 * bpb)) - 1
            self._analyzer_for(nbins)          # build the fit matrices before timing starts
            dev.stop()
            if cfg.mode == "single":
                self._single(nbins)
                return
            if cfg.mode == "preset":
                dev.set_stop_condition(StopCondition.REAL_TIME, cfg.frame_s)
            else:
                dev.set_stop_condition(StopCondition.NONE, 0)
                dev.start(resume=False)
            prev_spec = np.zeros(nbins, dtype=np.int64)
            prev = RunStats()
            next_t = time.monotonic() + cfg.frame_s     # set right after the run start
            last_temp, temp = 0.0, float("nan")
            self._status("acquiring")
            while not self._stop.is_set():
                if cfg.mode == "preset":
                    dev.start(resume=False)
                    time.sleep(max(0.0, cfg.frame_s - 0.003))
                    deadline = time.monotonic() + cfg.frame_s + 1.0
                    while dev.read(5) and time.monotonic() < deadline:
                        time.sleep(0.0005)
                    t1 = time.perf_counter()
                    spec, st = dev.snapshot()
                    read_ms = (time.perf_counter() - t1) * 1e3
                    d_spec, d_real, d_live = spec, st.real_time, st.live_time
                    d_in, d_out = st.input_counts, st.output_counts
                else:
                    sl = next_t - time.monotonic()
                    if sl > 0:
                        self._stop.wait(sl)
                        if self._stop.is_set():
                            break
                    next_t += cfg.frame_s
                    if next_t < time.monotonic():           # fell behind: resync, don't burst
                        next_t = time.monotonic() + cfg.frame_s
                    t1 = time.perf_counter()
                    spec, st = dev.snapshot()
                    read_ms = (time.perf_counter() - t1) * 1e3
                    d_spec = spec - prev_spec
                    d_real, d_live = st.real_time - prev.real_time, st.live_time - prev.live_time
                    d_in, d_out = st.input_counts - prev.input_counts, st.output_counts - prev.output_counts
                    if np.any(d_spec < 0) or d_real < 0:       # run was restarted externally
                        d_spec, d_real, d_live = spec, st.real_time, st.live_time
                        d_in, d_out = st.input_counts, st.output_counts
                    prev_spec, prev = spec, st
                    if spec.max() > cfg.restart_fill * cap or st.real_time > 3.5e4 or not st.active:
                        dev.stop()
                        dev.start(resume=False)
                        prev_spec, prev = np.zeros(nbins, dtype=np.int64), RunStats()
                now = time.monotonic()
                if cfg.temp_every_s and now - last_temp > cfg.temp_every_s:
                    try:
                        temp = dev.board_temperature()
                    except Exception:
                        pass
                    last_temp = now
                live = self._live(d_real, d_live, d_in, d_out)
                fr = Frame(idx, time.time(), d_spec, d_real, live, d_in, d_out, read_ms=read_ms, board_temp_c=temp)
                self._analyse(fr, nbins)
                idx += 1
                if self.on_frame:
                    self.on_frame(fr)
                for lg in self.loggers:
                    lg.write(fr)
                if cfg.max_frames and idx >= cfg.max_frames:
                    break
        except (TransportError, OSError) as e:
            if self.on_error:
                self.on_error(f"communication error: {e}")
        except Exception as e:
            if self.on_error:
                self.on_error(f"{type(e).__name__}: {e}")
        finally:
            try:
                dev.stop()
            except Exception:
                pass
            self._status("stopped")

    def _single(self, nbins):
        """VICOScope-style run: one run with a stop condition, display updates every frame_s."""
        dev, cfg = self.dev, self.cfg
        dev.set_stop_condition(StopCondition(cfg.single_stop), cfg.single_value)
        dev.start(resume=cfg.single_resume)
        self._status("single run")
        idx, active = 0, True
        while active:
            stopped = self._stop.wait(cfg.frame_s)
            t1 = time.perf_counter()
            spec, st = dev.snapshot()
            read_ms = (time.perf_counter() - t1) * 1e3
            active = st.active and not stopped
            live = self._live(st.real_time, st.live_time, st.input_counts, st.output_counts)
            fr = Frame(idx, time.time(), spec, st.real_time, live, st.input_counts, st.output_counts,
                       read_ms=read_ms)
            t0 = time.perf_counter()
            fr.cumulative = spec
            an = self._analyzer_for(nbins)
            if an is not None:
                fr.fit, fr.quantities_frame = an.run(spec, live)
                fr.fit_avg, fr.quantities, fr.avg_live_time = fr.fit, fr.quantities_frame, live
            if cfg.peak_roi_kev:
                fr.peak = fit_peak(spec, self.setup.cal, cfg.peak_roi_kev)
            fr.analysis_ms = (time.perf_counter() - t0) * 1e3
            with self._lock:
                self.cumulative = spec
            idx += 1
            if self.on_frame:
                self.on_frame(fr)

    def _analyse(self, fr: Frame, nbins: int):
        t0 = time.perf_counter()
        with self._lock:
            self.cumulative = fr.spectrum.copy() if self.cumulative is None else self.cumulative + fr.spectrum
            fr.cumulative = self.cumulative
            self.window.append((fr.spectrum, fr.live_time))
            while len(self.window) > max(1, self.cfg.average_frames):
                self.window.popleft()
            win_spec = np.sum([w[0] for w in self.window], axis=0)
            win_live = sum(w[1] for w in self.window)
        an = self._analyzer_for(nbins)
        if an is not None:
            fr.fit, fr.quantities_frame = an.run(fr.spectrum, fr.live_time)
            fr.fit_avg, fr.quantities = an.run(win_spec, win_live)
            fr.avg_live_time = win_live
        if self.cfg.peak_roi_kev:
            fr.peak = fit_peak(win_spec, self.setup.cal, self.cfg.peak_roi_kev)
        fr.analysis_ms = (time.perf_counter() - t0) * 1e3


# ---- logging ---------------------------------------------------------------------------------

class CsvLogger:
    """One row per frame: timing, rates, fitted areas/rates and calibrated quantities."""

    def __init__(self, path: str, elements: list[str], calibrations: list[str], save_spectra_every: int = 0,
                 spectra_dir: str | None = None, energy_cal: EnergyCal | None = None):
        self.path = path
        self.f = open(path, "a", newline="", encoding="utf-8")
        self.w = csv.writer(self.f)
        self.elements, self.cals = elements, calibrations
        self.every, self.sdir, self.cal = save_spectra_every, spectra_dir, energy_cal
        if self.f.tell() == 0:
            head = ["time_iso", "frame", "real_s", "live_s", "icr_cps", "ocr_cps", "dead_pct", "board_temp_c"]
            for e in elements:
                head += [f"{e}_area", f"{e}_area_err", f"{e}_cps", f"{e}_cps_err",
                         f"{e}_cps_avg", f"{e}_cps_avg_err"]
            for c in calibrations:
                head += [f"{c}_frame", f"{c}_avg", f"{c}_avg_err", f"{c}_status"]
            head += ["chi2r", "read_ms", "analysis_ms"]
            self.w.writerow(head)
        if self.every and self.sdir:
            os.makedirs(self.sdir, exist_ok=True)

    def write(self, fr: Frame):
        row = [datetime.fromtimestamp(fr.wall_time).isoformat(timespec="milliseconds"), fr.index,
               f"{fr.real_time:.5f}", f"{fr.live_time:.5f}", f"{fr.icr:.0f}", f"{fr.ocr:.0f}",
               f"{fr.dead_frac * 100:.2f}", f"{fr.board_temp_c:.2f}"]
        for e in self.elements:
            a = fr.fit.lines.get(e) if fr.fit else None
            b = fr.fit_avg.lines.get(e) if fr.fit_avg else None
            row += [f"{a.area:.2f}", f"{a.sigma:.2f}", f"{a.rate:.3f}", f"{a.rate_sigma:.3f}"] if a else [""] * 4
            row += [f"{b.rate:.3f}", f"{b.rate_sigma:.3f}"] if b else [""] * 2
        for c in self.cals:
            qf = fr.quantities_frame.get(c)
            qa = fr.quantities.get(c)
            row += [f"{qf[2]:.6g}" if qf else "", f"{qa[2]:.6g}" if qa else "",
                    f"{qa[3]:.3g}" if qa else "", qa[4] if qa else ""]
        row += [f"{fr.fit.chi2r:.3f}" if fr.fit else "", f"{fr.read_ms:.2f}", f"{fr.analysis_ms:.3f}"]
        self.w.writerow(row)
        if fr.index % 10 == 0:
            self.f.flush()
        if self.every and self.sdir and fr.index % self.every == 0:
            stamp = datetime.fromtimestamp(fr.wall_time).strftime("%Y%m%d_%H%M%S_%f")[:-3]
            save_mca(os.path.join(self.sdir, f"frame_{fr.index:07d}_{stamp}.mca"), fr.spectrum,
                     fr.real_time, fr.live_time, self.cal)

    def close(self):
        self.f.close()


# ---- spectrum files --------------------------------------------------------------------------

def save_mca(path: str, spectrum: np.ndarray, real_time: float, live_time: float,
             cal: EnergyCal | None = None, extra: dict | None = None):
    """Amptek-style .mca text file (opens in PyMca and most XRF tools)."""
    with open(path, "w", encoding="ascii", errors="replace") as f:
        f.write("<<PMCA SPECTRUM>>\nTAG - dpp3inline\n")
        f.write("DESCRIPTION - KETEK DPP3 frame\nGAIN - 0\nTHRESHOLD - 0\n")
        f.write(f"LIVE_MODE - 0\nPRESET_TIME - 0\nLIVE_TIME - {live_time:.6f}\nREAL_TIME - {real_time:.6f}\n")
        f.write(f"START_TIME - {datetime.now().strftime('%m/%d/%Y %H:%M:%S')}\nSERIAL_NUMBER - 0\n")
        if cal is not None:
            c0, c1 = 0, len(spectrum) - 1
            f.write(f"<<CALIBRATION>>\nLABEL - keV\n{c0} {float(cal.energy(c0)):.6f}\n{c1} {float(cal.energy(c1)):.6f}\n")
        f.write("<<DATA>>\n")
        f.write("\n".join(str(int(v)) for v in spectrum))
        f.write("\n<<END>>\n")
        if extra:
            f.write("<<DPP CONFIGURATION>>\n" + "\n".join(f"{k}={v};" for k, v in extra.items()) + "\n")


def load_mca(path: str) -> tuple[np.ndarray, dict]:
    meta, data, in_data = {}, [], False
    with open(path, encoding="ascii", errors="replace") as f:
        for line in f:
            s = line.strip()
            if s == "<<DATA>>":
                in_data = True
                continue
            if s.startswith("<<END>>"):
                in_data = False
                continue
            if in_data and s:
                data.append(int(float(s)))
            elif " - " in s:
                k, v = s.split(" - ", 1)
                meta[k] = v
    return np.array(data, dtype=np.int64), meta


def save_csv_spectrum(path: str, spectrum: np.ndarray, cal: EnergyCal | None = None):
    ch = np.arange(len(spectrum))
    e = cal.energy(ch) if cal else np.full(len(ch), np.nan)
    np.savetxt(path, np.column_stack([ch, e, spectrum]), delimiter=",", header="channel,energy_keV,counts",
               fmt=["%d", "%.5f", "%d"], comments="")


def save_json(path: str, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
