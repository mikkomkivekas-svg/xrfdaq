"""High-level DPP3 device API (direct protocol, no VICOLib)."""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from . import protocol as pr
from .protocol import P, DPP3Error, RunStats, StopCondition
from .transport import make_transport


# ---- settings table used by the GUI and config files ----------------------------------------

@dataclass(frozen=True)
class Setting:
    key: str
    param: int
    label: str
    kind: str                 # "float", "int", "enum", "bool"
    unit: str = ""
    lo: float = 0
    hi: float = 65535
    choices: tuple = ()
    to_raw: Callable = int
    from_raw: Callable = float
    group: str = "Pulse processing"
    tip: str = ""


def _slow_to_raw(us):
    return pr.nearest_slow_peaking(pr.us_to_ticks(us))


SETTINGS: list[Setting] = [
    Setting("slow_peaking_us", P.SLOW_PEAKING, "Slow filter peaking time", "float", "µs", 0.025, 12.6,
            to_raw=_slow_to_raw, from_raw=pr.ticks_to_us,
            tip="Energy filter. Allowed: 25, 50, 75, 100, 150 ns and n x 200 ns."),
    Setting("slow_gap_us", P.SLOW_GAP, "Slow filter gap time", "float", "µs", 0.025, 1.5875,
            to_raw=lambda v: min(127, max(2, pr.us_to_ticks(v))), from_raw=pr.ticks_to_us),
    Setting("fast_peaking_us", P.FAST_PEAKING, "Fast filter peaking time", "float", "µs", 0.025, 0.5,
            to_raw=lambda v: min(40, max(2, pr.us_to_ticks(v))), from_raw=pr.ticks_to_us),
    Setting("fast_threshold", P.FAST_THRESHOLD, "Fast filter trigger threshold", "int", "a.u.", 0, 16384),
    Setting("fast_max_width_us", P.FAST_MAX_WIDTH, "Fast filter max width", "float", "µs", 0, 3.1875,
            to_raw=lambda v: min(255, pr.us_to_ticks(v)), from_raw=pr.ticks_to_us),
    Setting("medium_trigger_enable", P.MEDIUM_TRIGGER_ENABLE, "Medium filter pulse detection", "bool", lo=0, hi=1),
    Setting("medium_threshold", P.MEDIUM_THRESHOLD, "Medium filter trigger threshold", "int", "a.u.", 0, 16384),
    Setting("medium_max_width_us", P.MEDIUM_MAX_WIDTH, "Medium filter max width", "float", "µs", 0, 12.7875,
            to_raw=lambda v: min(1023, pr.us_to_ticks(v)), from_raw=pr.ticks_to_us),
    Setting("reset_inhibit_us", P.RESET_INHIBIT, "Reset inhibit time", "float", "µs", 0, 3.1875,
            to_raw=lambda v: min(255, pr.us_to_ticks(v)), from_raw=pr.ticks_to_us),
    Setting("baseline_avg_len", P.BASELINE_AVG_LEN, "Baseline average length (2^x)", "int", "", 1, 8),
    Setting("baseline_trim", P.BASELINE_TRIM, "Baseline trim", "enum", choices=tuple(pr.BASELINE_TRIM), lo=0, hi=4),
    Setting("baseline_corr_enable", P.BASELINE_CORR_ENABLE, "Baseline correction", "bool", lo=0, hi=1),
    Setting("energy_gain_raw", P.ENERGY_GAIN, "Digital energy gain", "int", "raw (5461 ≈ 5 eV/bin)", 0, 16383,
            group="MCA"),
    Setting("energy_offset_bins", P.ENERGY_OFFSET, "Digital energy offset", "float", "bins", -256, 255.99,
            to_raw=pr.offset_bins_to_raw, from_raw=pr.offset_raw_to_bins, group="MCA"),
    Setting("mca_bins_exp", P.MCA_NUM_BINS, "MCA bins", "enum",
            choices=("512", "1024", "2048", "4096", "8192"), lo=0, hi=4,
            to_raw=lambda i: int(i) + 9, from_raw=lambda r: int(r) - 9, group="MCA"),
    Setting("mca_bytes_per_bin", P.MCA_BYTES_PER_BIN, "MCA bytes per bin", "int", "", 1, 3, group="MCA"),
    Setting("dyn_reset_enable", P.DYN_RESET_ENABLE, "Dynamic reset", "bool", lo=0, hi=1, group="Reset"),
    Setting("dyn_reset_threshold", P.DYN_RESET_THRESHOLD, "Dynamic reset threshold", "int", "ADC code", 0, 65535,
            group="Reset", tip="0 = -1 V, 65535 = +1 V; typically 50000-60000"),
    Setting("dyn_reset_duration_us", P.DYN_RESET_DURATION, "Dynamic reset duration", "float", "µs", 0, 819,
            to_raw=pr.us_to_ticks, from_raw=pr.ticks_to_us, group="Reset"),
    Setting("analog_powerdown", P.ANALOG_POWERDOWN, "Analog front-end power-down", "bool", lo=0, hi=1,
            group="Hardware"),
]
SETTINGS_BY_KEY = {s.key: s for s in SETTINGS}


@dataclass
class DeviceInfo:
    firmware: str = ""
    variant: int = 0
    mac: str = ""
    ip: str = ""
    board_temp_c: float = float("nan")
    mcu_status: int = 0
    extra: dict = field(default_factory=dict)

    @property
    def mcu_flags(self) -> str:
        names = ["PWR", "RDY", "ARDY"]
        return " ".join(n if self.mcu_status & (1 << i) else f"!{n}" for i, n in enumerate(names))


class DPP3:
    """Direct-protocol driver for KETEK DPP3-based electronics (VIAMP, AXAS 3.0, VICO-DV/AV 3.0)."""

    def __init__(self, host: str, port: int = pr.DEFAULT_PORT, protocol: str = "tcp", timeout: float = 1.0):
        self.t = make_transport(host, port, protocol, timeout)
        self._nbins = None
        self._bpb = None

    # -- connection
    def open(self):
        self.t.open()
        self._nbins = self._bpb = None
        return self

    def close(self):
        self.t.close()

    @property
    def connected(self):
        return self.t.connected

    def __enter__(self):
        return self.open()

    def __exit__(self, *exc):
        self.close()

    # -- primitive access
    def stacked(self, requests: list[tuple[int, int, int]], check=True) -> list[tuple[int, int, int]]:
        """Send up to 32 standard frames (param, cmd, data) at once."""
        out = []
        for i in range(0, len(requests), pr.MAX_STACK):
            chunk = requests[i:i + pr.MAX_STACK]
            req = b"".join(pr.frame(p, c, d) for p, c, d in chunk)
            out += pr.parse_frames(self.t.transact(req, 4 * len(chunk)))
        if check:
            for p, s, d in out:
                if s:
                    raise DPP3Error(p, s, d)
        return out

    def read(self, param: int) -> int:
        return self.stacked([(param, pr.CMD_READ, 0)])[0][2]

    def write(self, param: int, value: int) -> int:
        if param in (P.MCA_NUM_BINS, P.MCA_BYTES_PER_BIN):
            self._nbins = self._bpb = None
        return self.stacked([(param, pr.CMD_WRITE, int(value))])[0][2]

    def read_many(self, params) -> dict[int, int]:
        return {p: d for p, s, d in self.stacked([(p, pr.CMD_READ, 0) for p in params])}

    def read_all_raw(self) -> dict[int, tuple[int, int]]:
        buf = self.t.transact(pr.frame(P.READ_ALL), 256 * 4, timeout=2.0)
        return {p: (s, d) for p, s, d in pr.parse_frames(buf)}

    # -- run control
    def start(self, resume: bool = False):
        self.write(P.RUN_START, 1 if resume else 0)

    def stop(self):
        self.write(P.RUN_STOP, 0)

    def set_stop_condition(self, kind: StopCondition, value: float):
        """value: seconds for live/real time, counts for count presets."""
        kind = StopCondition(kind)
        if kind in (StopCondition.LIVE_TIME, StopCondition.REAL_TIME):
            v = int(round(value / pr.ELAPSED_TICK))
        else:
            v = int(value)
        v = max(0, min(v, 0xFFFFFFFF))
        self.stacked([(P.STOP_VALUE_LOW, 1, v & 0xFFFF), (P.STOP_VALUE_HIGH, 1, v >> 16),
                      (P.STOP_COND_TYPE, 1, int(kind))])

    def stats(self) -> RunStats:
        buf = self.t.transact(pr.frame(P.RUN_STATISTICS), 13 * 4)
        return pr.parse_run_statistics(buf)

    def mca_format(self) -> tuple[int, int]:
        if self._nbins is None:
            r = self.read_many([P.MCA_NUM_BINS, P.MCA_BYTES_PER_BIN])
            self._nbins, self._bpb = 1 << r[P.MCA_NUM_BINS], r[P.MCA_BYTES_PER_BIN]
        return self._nbins, self._bpb

    def mca(self) -> np.ndarray:
        n, b = self.mca_format()
        buf = self.t.transact(pr.frame(P.MCA_READ), n * b, timeout=max(1.0, n * b / 2e6))
        return pr.decode_mca(buf, b)

    def snapshot(self) -> tuple[np.ndarray, RunStats]:
        """MCA then statistics, read back to back (two short transactions)."""
        spec = self.mca()
        return spec, self.stats()

    # -- settings
    def get_settings(self) -> dict:
        raw = self.read_many([s.param for s in SETTINGS])
        return {s.key: s.from_raw(raw[s.param]) for s in SETTINGS}

    def set_setting(self, key: str, value) -> float:
        s = SETTINGS_BY_KEY[key]
        raw = int(s.to_raw(value))
        self.write(s.param, raw)
        return s.from_raw(self.read(s.param))

    def apply_settings(self, values: dict) -> dict:
        reqs = [(SETTINGS_BY_KEY[k].param, 1, int(SETTINGS_BY_KEY[k].to_raw(v)))
                for k, v in values.items() if k in SETTINGS_BY_KEY]
        self.stacked(reqs)
        self._nbins = self._bpb = None
        return self.get_settings()

    def save_param_set(self, slot: int = 0):
        self.write(P.PARAM_SET_SAVE, slot)

    def load_param_set(self, slot: int = 0):
        self.write(P.PARAM_SET_LOAD, slot)
        self._nbins = self._bpb = None

    # -- info / diagnostics
    def info(self) -> DeviceInfo:
        r = self.read_many([P.FW_MAJOR, P.FW_MINOR, P.FW_PATCH, P.FW_BUILD, P.FW_VARIANT,
                            P.MAC_01, P.MAC_23, P.MAC_45, P.IP_01, P.IP_23,
                            P.BOARD_TEMPERATURE, P.MCU_STATUS])
        mac = "".join(f"{r[p]:04X}" for p in (P.MAC_45, P.MAC_23, P.MAC_01))
        ip = struct.pack(">HH", r[P.IP_01], r[P.IP_23])
        return DeviceInfo(
            firmware=f"{r[P.FW_MAJOR]}.{r[P.FW_MINOR]}.{r[P.FW_PATCH]}.{r[P.FW_BUILD]}",
            variant=r[P.FW_VARIANT],
            mac=":".join(mac[i:i + 2] for i in range(0, 12, 2)),
            ip=".".join(str(b) for b in ip),
            board_temp_c=pr.board_temp_c(r[P.BOARD_TEMPERATURE]),
            mcu_status=r[P.MCU_STATUS],
        )

    def board_temperature(self) -> float:
        return pr.board_temp_c(self.read(P.BOARD_TEMPERATURE))

    def scope(self, source: int = 0, trigger_source: int = 0, trigger_value: int = 0,
              interval: int = 1, timeout_code: int = 0, signed: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Event scope trace: returns (time_s, values) with 8192 points."""
        self.stacked([(P.EVENT_TRIGGER_SOURCE, 1, trigger_source), (P.EVENT_TRIGGER_VALUE, 1, trigger_value),
                      (P.SCOPE_INTERVAL, 1, interval), (P.SCOPE_TIMEOUT, 1, timeout_code)])
        wait = pr.SCOPE_TIMEOUTS_S[timeout_code] + interval * pr.SCOPE_POINTS / pr.CLOCK_HZ + 2.0
        buf = self.t.transact(pr.frame(P.SCOPE_GET, 1, source), pr.SCOPE_POINTS * 3, timeout=wait)
        y = pr.decode_scope(buf)
        if signed:
            y = np.where(y >= 1 << 23, y - (1 << 24), y)
        t = np.arange(pr.SCOPE_POINTS) * interval / pr.CLOCK_HZ
        return t, y

    def event_rate(self, trigger_source: int, trigger_value: int = 0, duration_code: int = 0) -> float:
        """Count trigger events for 1..16 s; returns events per second."""
        self.stacked([(P.EVENT_TRIGGER_SOURCE, 1, trigger_source), (P.EVENT_TRIGGER_VALUE, 1, trigger_value)])
        secs = pr.SCOPE_TIMEOUTS_S[duration_code]
        self.t.transact(pr.frame(P.EVENT_RATE_CALC, 1, duration_code), 4, timeout=secs + 2)
        r = self.read_many([P.EVENT_RATE_LOW, P.EVENT_RATE_HIGH])
        return pr.u32(r[P.EVENT_RATE_LOW], r[P.EVENT_RATE_HIGH]) / secs

    def mcu_passthrough(self, datagram: bytes, reply_len: int, timeout: float = 2.0) -> bytes:
        """Raw MCU datagram (detector HV / TEC / SDD temperature on VIAMP and AXAS modules).

        The datagram format is in KETEK's 'Definition_MCU_Datagram' document / VICOLib source.
        Returns the MCU reply (without the 2-byte header)."""
        req = bytes([P.MCU_PASSTHROUGH, 0x01]) + bytes(datagram)
        buf = self.t.transact(req, 2 + reply_len, timeout=timeout)
        if buf[1] != 0:
            raise DPP3Error(P.MCU_PASSTHROUGH, buf[1])
        return buf[2:]

    def ethernet_config(self) -> dict:
        r = self.read_many([P.ETH_PROTOCOL, P.ETH_SPEED, P.IP_01, P.IP_23, P.MASK_01, P.MASK_23,
                            P.GW_01, P.GW_23, P.ETH_PORT])
        ip4 = lambda a, b: ".".join(str(x) for x in struct.pack(">HH", r[a], r[b]))
        return {"protocol": {1: "TCP", 2: "UDP"}.get(r[P.ETH_PROTOCOL], r[P.ETH_PROTOCOL]),
                "speed": r[P.ETH_SPEED], "ip": ip4(P.IP_01, P.IP_23), "mask": ip4(P.MASK_01, P.MASK_23),
                "gateway": ip4(P.GW_01, P.GW_23), "port": r[P.ETH_PORT]}
