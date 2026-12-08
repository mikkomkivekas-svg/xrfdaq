"""DPP3 simulator: speaks the real low-level protocol over TCP or UDP.

Use it to develop and test without hardware:
    python -m dpp3inline.simulator --port 3141          (then connect to 127.0.0.1)

The spectrum model is a low-energy XRF case (5 kV Rh tube, air path): Al K, Si K, Ar K and
Rh L lines over a continuum.  The Si signal drifts slowly so trend plots have something to show.
"""
from __future__ import annotations

import argparse
import math
import socket
import socketserver
import threading
import time

import numpy as np

from . import protocol as pr
from .protocol import P

LINES_KEV = [  # (energy keV, relative weight, group)
    (1.4867, 1.00, "Al"), (1.5575, 0.015, "Al"),
    (1.7398, 1.00, "Si"), (1.8359, 0.03, "Si"),
    (2.9577, 1.00, "Ar"), (3.1905, 0.10, "Ar"),
    (2.6968, 1.00, "Rh"), (2.8344, 0.45, "Rh"), (3.0013, 0.08, "Rh"),
    (0.5249, 1.00, "O"),
]


class SimState:
    def __init__(self, icr: float = 20000.0, seed: int | None = None):
        self.rng = np.random.default_rng(seed)
        self.lock = threading.RLock()
        self.mem = [0] * 256
        m = self.mem
        m[P.MCA_NUM_BINS] = 12
        m[P.MCA_BYTES_PER_BIN] = 3
        m[P.FAST_PEAKING] = 4
        m[P.SLOW_PEAKING] = 8
        m[P.SLOW_GAP] = 2
        m[P.FAST_THRESHOLD] = 30
        m[P.MEDIUM_THRESHOLD] = 30
        m[P.FAST_MAX_WIDTH] = 20
        m[P.MEDIUM_MAX_WIDTH] = 100
        m[P.RESET_INHIBIT] = 80
        m[P.BASELINE_AVG_LEN] = 7
        m[P.BASELINE_TRIM] = 2
        m[P.BASELINE_CORR_ENABLE] = 1
        m[P.ENERGY_GAIN] = 5461
        m[P.ENERGY_OFFSET] = 32768
        m[P.DYN_RESET_ENABLE] = 1
        m[P.DYN_RESET_THRESHOLD] = 55000
        m[P.DYN_RESET_DURATION] = 16
        m[P.FW_MAJOR], m[P.FW_MINOR], m[P.FW_PATCH], m[P.FW_BUILD] = 0, 3, 0, 99
        m[P.MCU_STATUS] = 0b111
        m[P.BOARD_TEMPERATURE] = int((35 + 273.15) * 16)
        m[P.ETH_PROTOCOL] = 1
        m[P.IP_01], m[P.IP_23] = 192 * 256 + 168, 0 * 256 + 100
        m[P.MASK_01], m[P.MASK_23] = 0xFFFF, 0xFF00
        m[P.ETH_PORT] = pr.DEFAULT_PORT
        m[P.MAC_01], m[P.MAC_23], m[P.MAC_45] = 0x0001, 0x02AB, 0x00C0
        m[P.SCOPE_INTERVAL] = 1
        self.saved = [list(m), list(m)]
        self.icr_target = icr
        self.t0 = time.monotonic()
        self.reset_run()
        self.active = False

    # -- physics model --------------------------------------------------------------
    def ev_per_bin(self):
        return 27305.0 / max(1, self.mem[P.ENERGY_GAIN])

    def offset_bins(self):
        return pr.offset_raw_to_bins(self.mem[P.ENERGY_OFFSET])

    def fwhm_ev(self, e_ev):
        tp = self.mem[P.SLOW_PEAKING] * pr.FILTER_TICK * 1e6
        noise = 60 + 40 / math.sqrt(max(tp, 0.025))
        return math.sqrt(noise ** 2 + 5.546 * 3.66 * 0.115 * e_ev)

    def model(self, nbins):
        """Expected counts per second per bin (sum = output-count rate before dead time)."""
        t = time.monotonic() - self.t0
        si_scale = 1.0 + 0.25 * math.sin(2 * math.pi * t / 60.0)       # slow 60 s drift
        al_scale = 0.6 + 0.1 * math.sin(2 * math.pi * t / 23.0)
        w = {"Al": 0.20 * al_scale, "Si": 0.35 * si_scale, "Ar": 0.02, "Rh": 0.08, "O": 0.01}
        epb, off = self.ev_per_bin(), self.offset_bins()
        e = (np.arange(nbins) - off) * epb                                # eV at bin centres
        spec = np.zeros(nbins)
        for ek, rel, g in LINES_KEV:
            mu = ek * 1000
            s = self.fwhm_ev(mu) / 2.3548
            spec += w[g] * rel * np.exp(-0.5 * ((e - mu) / s) ** 2) / (s * math.sqrt(2 * math.pi))
        cont = np.clip(e, 0, None) * np.clip(5000 - e, 0, None) / 5000 ** 2 * 1.2e-4
        cont *= 1 - np.exp(-np.clip(e, 0, None) / 900.0)                  # window absorption
        noise = 0.002 * np.exp(-0.5 * (e / 60.0) ** 2)
        spec = (spec + cont + noise) * epb
        return spec / spec.sum()

    def dead_tau(self):
        m = self.mem
        return (2 * m[P.SLOW_PEAKING] + m[P.SLOW_GAP]) * pr.FILTER_TICK + 0.3e-6

    # -- run handling ---------------------------------------------------------------
    def reset_run(self):
        n = 1 << self.mem[P.MCA_NUM_BINS]
        self.mca = np.zeros(n, dtype=np.int64)
        self.real = self.live = 0.0
        self.icounts = self.ocounts = 0
        self.last = time.monotonic()

    def advance(self):
        now = time.monotonic()
        if not self.active:
            self.last = now
            return
        dt = now - self.last
        self.last = now
        stop_type = self.mem[P.STOP_COND_TYPE]
        stop_val = pr.u32(self.mem[P.STOP_VALUE_LOW], self.mem[P.STOP_VALUE_HIGH])
        if stop_type in (1, 2):
            rem = stop_val * pr.ELAPSED_TICK - (self.live if stop_type == 1 else self.real)
            frac_live = math.exp(-self.icr_target * self.dead_tau())
            dt = min(dt, rem / (frac_live if stop_type == 1 else 1.0))
        if dt > 0:
            n = len(self.mca)
            lam_in = self.icr_target * dt
            nin = int(self.rng.poisson(lam_in))
            frac = math.exp(-self.icr_target * self.dead_tau())
            nout = int(self.rng.binomial(nin, frac))
            if nout:
                self.mca += self.rng.multinomial(nout, self.model(n))
            self.real += dt
            self.live += dt * frac
            self.icounts += nin
            self.ocounts += nout
        cap = (1 << (8 * self.mem[P.MCA_BYTES_PER_BIN])) - 1
        np.minimum(self.mca, cap, out=self.mca)
        if stop_type == 1 and self.live >= stop_val * pr.ELAPSED_TICK - 1e-9: self.active = False
        if stop_type == 2 and self.real >= stop_val * pr.ELAPSED_TICK - 1e-9: self.active = False
        if stop_type == 3 and self.icounts >= stop_val: self.active = False
        if stop_type == 4 and self.ocounts >= stop_val: self.active = False

    # -- protocol -------------------------------------------------------------------
    def handle(self, req: bytes) -> bytes:
        with self.lock:
            self.advance()
            if len(req) >= 2 and req[0] == P.MCU_PASSTHROUGH:
                return bytes([P.MCU_PASSTHROUGH, 1])          # UART timeout: no MCU model
            if len(req) % 4:
                return pr.frame(req[0] if req else 0, 0x08, 0)
            frames = pr.parse_frames(req)
            if len(frames) > 1 and any(p in (P.MCA_READ, P.SCOPE_GET) for p, _, _ in frames):
                return pr.frame(frames[0][0], 0x08, 0)
            out = bytearray()
            for p, c, d in frames:
                if p == P.MCA_READ:
                    out += self._mca_bytes()
                elif p == P.RUN_STATISTICS:
                    out += self._stats_bytes()
                elif p == P.READ_ALL:
                    out += b"".join(pr.frame(i, 0, self.mem[i]) for i in range(256))
                elif p == P.SCOPE_GET:
                    out += self._scope_bytes(d)
                else:
                    out += self._standard(p, c, d)
            return bytes(out)

    def _standard(self, p, c, d):
        m = self.mem
        writable_func = {P.RUN_START, P.RUN_STOP, P.PARAM_SET_LOAD, P.PARAM_SET_SAVE,
                         P.EVENT_RATE_CALC, P.ETH_RECONFIGURE}
        if p == P.RUN_START:
            if d == 0 or not np.any(self.mca):
                self.reset_run()
            self.last = time.monotonic()
            self.active = True
            return pr.frame(p, 0, d)
        if p == P.RUN_STOP:
            self.active = False
            return pr.frame(p, 0, 0)
        if p == P.RUN_STATUS:
            return pr.frame(p, 0, int(self.active))
        if p == P.PARAM_SET_SAVE:
            self.saved[d & 1] = list(m)
            return pr.frame(p, 0, d)
        if p == P.PARAM_SET_LOAD:
            if self.active:
                return pr.frame(p, 0x05, 0)
            m[:] = self.saved[d & 1]
            self.reset_run()
            return pr.frame(p, 0, d)
        if p == P.EVENT_RATE_CALC:
            m[P.EVENT_RATE_LOW] = int(self.icr_target * pr.SCOPE_TIMEOUTS_S[min(d, 4)]) & 0xFFFF
            m[P.EVENT_RATE_HIGH] = int(self.icr_target * pr.SCOPE_TIMEOUTS_S[min(d, 4)]) >> 16
            return pr.frame(p, 0, d)
        if p in writable_func:
            return pr.frame(p, 0, d)
        if c == pr.CMD_READ:
            if p == P.BOARD_TEMPERATURE:
                m[p] = int((35 + 0.5 * math.sin(time.monotonic() / 30) + 273.15) * 16)
            return pr.frame(p, 0, m[p])
        if c != pr.CMD_WRITE:
            return pr.frame(p, 0x04, 0)
        ro = set(range(5, 18)) | {33, 34, 35} | set(range(66, 74)) | {86, 87, 106, 107, 108, 109}
        if p in ro:
            return pr.frame(p, 0x02, 0)
        limits = {P.MCA_NUM_BINS: (9, 13), P.MCA_BYTES_PER_BIN: (1, 3), P.FAST_PEAKING: (2, 40),
                  P.SLOW_PEAKING: (2, 1008), P.SLOW_GAP: (2, 127), P.ENERGY_GAIN: (0, 16383),
                  P.BASELINE_AVG_LEN: (1, 8), P.BASELINE_TRIM: (0, 4), P.STOP_COND_TYPE: (0, 4)}
        if p in limits:
            lo, hi = limits[p]
            if not lo <= d <= hi:
                return pr.frame(p, 0x01, min(max(d, lo), hi))
        protected = {P.MCA_NUM_BINS, P.MCA_BYTES_PER_BIN, P.SLOW_PEAKING, P.FAST_PEAKING, P.SLOW_GAP}
        if self.active and p in protected:
            return pr.frame(p, 0x05, 0)
        if p == P.SLOW_PEAKING and d not in pr.SLOW_PEAKING_ALLOWED:
            return pr.frame(p, 0x01, pr.nearest_slow_peaking(d))
        m[p] = d
        if p in (P.MCA_NUM_BINS, P.MCA_BYTES_PER_BIN):
            self.reset_run()
        return pr.frame(p, 0, d)

    def _mca_bytes(self):
        b = self.mem[P.MCA_BYTES_PER_BIN]
        a = self.mca.astype("<u4").view(np.uint8).reshape(-1, 4)[:, :b]
        return a.tobytes()

    def _stats_bytes(self):
        tick = lambda x: int(x / pr.ELAPSED_TICK) & 0xFFFFFFFF
        ocr = int(self.ocounts / self.real) if self.real > 0 else 0
        icr = int(self.icounts / self.live) if self.live > 0 else 0
        vals = [int(self.active), *self._split(tick(self.real)), *self._split(tick(self.live)),
                *self._split(self.ocounts), *self._split(self.icounts), *self._split(ocr), *self._split(icr)]
        return b"".join(pr.frame(5 + i, 0, v) for i, v in enumerate(vals))

    @staticmethod
    def _split(v):
        v &= 0xFFFFFFFF
        return v & 0xFFFF, v >> 16

    def _scope_bytes(self, source):
        n = pr.SCOPE_POINTS
        interval = max(1, self.mem[P.SCOPE_INTERVAL])
        t = np.arange(n) * interval / pr.CLOCK_HZ
        rate = self.icr_target
        y = np.full(n, 30000.0) + self.rng.normal(0, 8, n)
        ev = np.sort(self.rng.uniform(0, t[-1], max(1, int(rate * t[-1]))))
        for te in ev:
            amp = self.rng.choice([1487, 1740, 2697]) * 0.08
            if source == 0:
                y += np.where(t >= te, amp, 0)
            else:
                tp = self.mem[P.SLOW_PEAKING if source == 3 else P.FAST_PEAKING] * pr.FILTER_TICK
                y += amp * np.clip(1 - np.abs(t - te - tp) / tp, 0, None)
        if source != 0:
            y -= 30000
        y = np.clip(y, 0, (1 << 24) - 1).astype("<u4")
        return y.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()


# ---- servers -----------------------------------------------------------------------

def serve(state: SimState, port: int = pr.DEFAULT_PORT, host: str = "127.0.0.1", protocol: str = "tcp"):
    if protocol == "udp":
        class H(socketserver.BaseRequestHandler):
            def handle(self):
                data, sock = self.request
                resp = state.handle(data)
                for i in range(0, len(resp), 1460):
                    sock.sendto(resp[i:i + 1460], self.client_address)
        srv = socketserver.ThreadingUDPServer((host, port), H)
    else:
        class H(socketserver.BaseRequestHandler):
            def handle(self):
                self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                while True:
                    try:
                        data = self.request.recv(65536)
                    except OSError:
                        return
                    if not data:
                        return
                    # A request may be stacked frames; MCU passthrough is variable length.
                    self.request.sendall(state.handle(data))
        socketserver.ThreadingTCPServer.allow_reuse_address = True
        srv = socketserver.ThreadingTCPServer((host, port), H)
    srv.daemon_threads = True
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv


def main():
    ap = argparse.ArgumentParser(description="KETEK DPP3 protocol simulator")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=pr.DEFAULT_PORT)
    ap.add_argument("--protocol", choices=["tcp", "udp"], default="tcp")
    ap.add_argument("--icr", type=float, default=20000.0, help="input count rate, counts/s")
    a = ap.parse_args()
    serve(SimState(icr=a.icr), a.port, a.host, a.protocol)
    print(f"DPP3 simulator on {a.protocol}://{a.host}:{a.port}  (Ctrl+C to stop)")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
