"""Run the in-line measurement without a GUI (e.g. as a service on the line PC).

    python -m dpp3inline.headless --config my_config.json [--frames 0] [--out D:/data]

The configuration file is the one saved from the GUI (File > Save configuration). Results are
written to a CSV file, one row per frame, and a status line is printed once per second.
Communication errors trigger automatic reconnection.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time

from .acquisition import AcqConfig, AcquisitionEngine, AnalysisSetup, CsvLogger
from .device import DPP3


def main(argv=None):
    ap = argparse.ArgumentParser(description="DPP3 Inline headless acquisition")
    ap.add_argument("--config", required=True, help="configuration JSON saved from the GUI")
    ap.add_argument("--frames", type=int, default=0, help="stop after N frames (0 = run forever)")
    ap.add_argument("--out", default=None, help="data folder (default: from config)")
    ap.add_argument("--simulator", action="store_true", help="use the built-in simulator")
    a = ap.parse_args(argv)

    with open(a.config, encoding="utf-8") as f:
        cfg = json.load(f)
    con, acq, lg = cfg.get("connection", {}), cfg.get("acquisition", {}), cfg.get("logging", {})
    setup = AnalysisSetup.from_dict(cfg.get("analysis", {}))
    pk = cfg.get("peak", {})
    mode = ["continuous", "preset", "continuous"][acq.get("mode", 0)]   # single-run makes no sense here
    acfg = AcqConfig(frame_s=acq.get("frame_s", 0.1), mode=mode, average_frames=acq.get("average", 10),
                     live_time_source=["dpp", "ratio"][acq.get("live_source", 0)], max_frames=a.frames,
                     peak_roi_kev=tuple(pk["roi"]) if pk.get("enable") else None)
    host, port, proto = con.get("host", "192.168.0.100"), con.get("port", 3141), con.get("protocol", "TCP").lower()
    srv = None
    if a.simulator or con.get("simulator"):
        from .simulator import SimState, serve
        host, srv = "127.0.0.1", serve(SimState(), port, "127.0.0.1", proto)

    out = a.out or lg.get("dir") or "."
    os.makedirs(out, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    logger = CsvLogger(os.path.join(out, f"results_{stamp}.csv"), setup.fit.elements,
                       [c.name for c in setup.calibrations], lg.get("save_every", 0),
                       os.path.join(out, f"spectra_{stamp}"), setup.cal)
    print(f"logging to {logger.path}", flush=True)

    stop = {"flag": False}
    signal.signal(signal.SIGINT, lambda *_: stop.update(flag=True))
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))

    last = {"t": 0.0}
    done = {"n": 0}

    def on_frame(fr):
        done["n"] += 1
        if time.monotonic() - last["t"] >= 1.0:
            last["t"] = time.monotonic()
            qs = "  ".join(f"{k}={v[2]:.4g}±{v[3]:.2g} {v[4]}" for k, v in fr.quantities.items())
            print(f"{time.strftime('%H:%M:%S')} frame {fr.index} ICR {fr.icr:,.0f} cps "
                  f"dead {fr.dead_frac * 100:.1f}%  {qs}", flush=True)

    errors = []
    backoff = 1.0
    while not stop["flag"]:
        try:
            dev = DPP3(host, port, proto).open()
            print(f"connected {host}:{port}/{proto} firmware {dev.info().firmware}", flush=True)
            backoff = 1.0
        except Exception as e:
            print(f"connect failed: {e}; retry in {backoff:.0f} s", flush=True)
            time.sleep(backoff)
            backoff = min(backoff * 2, 30)
            continue
        if a.frames:
            acfg.max_frames = a.frames - done["n"]
        eng = AcquisitionEngine(dev, acfg, setup, on_frame, errors.append)
        eng.loggers.append(logger)
        eng.start()
        while eng.running and not stop["flag"]:
            time.sleep(0.2)
        eng.stop()
        dev.close()
        if errors:
            print(errors.pop(), flush=True)
            errors.clear()
            time.sleep(1.0)
            continue                     # reconnect
        break                            # finished max_frames or stopped
    logger.close()
    if srv:
        srv.shutdown()
    print("stopped", flush=True)


if __name__ == "__main__":
    sys.exit(main())
