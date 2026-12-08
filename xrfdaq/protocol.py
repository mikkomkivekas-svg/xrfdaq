"""KETEK DPP3 low-level protocol: parameter IDs, frame encoding and unit conversions.

Source documents (KETEK, distributed with the EPICS ketek module):
  * DPP3_Basic_Communication rev. 1.0
  * DPP3_Complete_Parameter_Set_Overview (09-Apr-2025)
  * KETEK DPP3 Manual rev. 0.9

Request frame  : [ParamID][Cmd][Data MSB][Data LSB]   Cmd 0x00 = read, 0x01 = write
Response frame : [ParamID][Status][Data MSB][Data LSB]
Up to 32 standard frames may be stacked in one transmission.
Non-standard responses: 18 (13 x 4 B), 19 (raw MCA), 79 (256 x 4 B), 84 (8192 x 3 B), 71 (2 B header + MCU reply).
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from enum import IntEnum

DEFAULT_PORT = 3141          # DPP3 Ethernet port (TCP or UDP)
CMD_READ = 0x00
CMD_WRITE = 0x01
MAX_STACK = 32

FILTER_TICK = 12.5e-9        # filter time unit (s)
ELAPSED_TICK = 10e-6         # real/live time and stop-value time unit (s)
CLOCK_HZ = 80e6              # system clock
SCOPE_POINTS = 8192


class P(IntEnum):
    """DPP3 parameter IDs."""
    RUN_START = 0
    RUN_STOP = 1
    STOP_COND_TYPE = 2
    STOP_VALUE_LOW = 3
    STOP_VALUE_HIGH = 4
    RUN_STATUS = 5
    REALTIME_LOW = 6
    REALTIME_HIGH = 7
    LIVETIME_LOW = 8
    LIVETIME_HIGH = 9
    OUTPUT_COUNTS_LOW = 10
    OUTPUT_COUNTS_HIGH = 11
    INPUT_COUNTS_LOW = 12
    INPUT_COUNTS_HIGH = 13
    OCR_LOW = 14
    OCR_HIGH = 15
    ICR_LOW = 16
    ICR_HIGH = 17
    RUN_STATISTICS = 18
    MCA_READ = 19
    MCA_NUM_BINS = 20
    MCA_BYTES_PER_BIN = 21
    FAST_PEAKING = 32
    FAST_GAP = 33
    MEDIUM_PEAKING = 34
    MEDIUM_GAP = 35
    SLOW_PEAKING = 36
    SLOW_GAP = 37
    FAST_THRESHOLD = 38
    MEDIUM_THRESHOLD = 39
    MEDIUM_TRIGGER_ENABLE = 40
    FAST_MAX_WIDTH = 41
    MEDIUM_MAX_WIDTH = 42
    RESET_INHIBIT = 43
    BASELINE_AVG_LEN = 44
    BASELINE_TRIM = 45
    BASELINE_CORR_ENABLE = 46
    ENERGY_GAIN = 47
    ENERGY_OFFSET = 48
    DYN_RESET_ENABLE = 49
    DYN_RESET_THRESHOLD = 50
    DYN_RESET_DURATION = 51
    PARAM_SET_LOAD = 64
    PARAM_SET_SAVE = 65
    FW_MAJOR = 66
    FW_MINOR = 67
    FW_PATCH = 68
    FW_BUILD = 69
    FW_VARIANT = 70
    MCU_PASSTHROUGH = 71
    MCU_STATUS = 72
    BOARD_TEMPERATURE = 73
    ANALOG_POWERDOWN = 74
    CLOCKING_SPEED = 75
    READ_ALL = 79
    EVENT_TRIGGER_SOURCE = 80
    EVENT_TRIGGER_VALUE = 81
    SCOPE_INTERVAL = 82
    SCOPE_TIMEOUT = 83
    SCOPE_GET = 84
    EVENT_RATE_CALC = 85
    EVENT_RATE_LOW = 86
    EVENT_RATE_HIGH = 87
    ETH_POWERDOWN = 96
    ETH_PROTOCOL = 97
    ETH_SPEED = 98
    IP_01 = 100
    IP_23 = 101
    MASK_01 = 102
    MASK_23 = 103
    GW_01 = 104
    GW_23 = 105
    ETH_PORT = 106
    MAC_01 = 107
    MAC_23 = 108
    MAC_45 = 109
    ETH_RECONFIGURE = 110
    USB_POWERDOWN = 115
    SPI_POWERDOWN = 118


STATUS_TEXT = {
    0x00: "ok",
    0x01: "value out of range (closest valid value returned)",
    0x02: "parameter is read-only",
    0x03: "parameter does not exist",
    0x04: "incorrect command byte",
    0x05: "parameter not accessible now (run active or power-down)",
    0x06: "DPP-internal timeout",
    0x07: "unexpected data length",
    0x08: "incorrect request syntax",
}


class StopCondition(IntEnum):
    NONE = 0
    LIVE_TIME = 1
    REAL_TIME = 2
    INPUT_COUNTS = 3
    OUTPUT_COUNTS = 4


TRIGGER_SOURCES = [
    "Instant", "Specific ADC value", "ADC out of range", "Fast filter trigger",
    "Fast filter reset detected", "Fast filter pile-up", "Medium filter trigger",
    "Medium filter reset detected", "Medium filter pile-up", "New output count (any energy)",
    "New output count (specific bin)", "New baseline sample", "Dynamic reset",
]
SCOPE_SOURCES = ["ADC data", "Fast filter", "Medium filter", "Slow filter",
                 "Baseline average", "Baseline sample"]
SCOPE_TIMEOUTS_S = [1, 2, 4, 8, 16]
BASELINE_TRIM = ["Longest medium filter", "Long", "Intermediate", "Short", "Shortest medium filter"]
SLOW_PEAKING_ALLOWED = [2, 4, 6, 8, 12] + [16 * n for n in range(1, 64)]  # ticks of 12.5 ns


class DPP3Error(Exception):
    def __init__(self, param: int, status: int, data: int = 0):
        self.param, self.status, self.data = param, status, data
        name = P(param).name if param in P._value2member_map_ else str(param)
        super().__init__(f"DPP3 param {param} ({name}): status 0x{status:02X} "
                         f"{STATUS_TEXT.get(status, 'unknown error')} [data={data}]")


def frame(param: int, cmd: int = CMD_READ, data: int = 0) -> bytes:
    return struct.pack(">BBH", param & 0xFF, cmd & 0xFF, data & 0xFFFF)


def parse_frames(buf: bytes) -> list[tuple[int, int, int]]:
    """Split a standard response into (param, status, data) tuples."""
    if len(buf) % 4:
        raise ValueError(f"response length {len(buf)} is not a multiple of 4")
    return [struct.unpack_from(">BBH", buf, i) for i in range(0, len(buf), 4)]


def u32(low: int, high: int) -> int:
    return (high << 16) | low


@dataclass
class RunStats:
    active: bool = False
    real_time: float = 0.0      # s
    live_time: float = 0.0      # s (fast live time as reported by the DPP3)
    output_counts: int = 0
    input_counts: int = 0
    ocr: float = 0.0            # counts/s
    icr: float = 0.0            # counts/s

    @property
    def dead_time_frac(self) -> float:
        if self.input_counts <= 0:
            return 0.0
        return max(0.0, 1.0 - self.output_counts / self.input_counts)

    @property
    def corrected_live_time(self) -> float:
        """Live time from real time x OCR/ICR ratio (EPICS 'slow live time')."""
        if self.input_counts <= 0:
            return self.real_time
        return self.real_time * self.output_counts / self.input_counts


def parse_run_statistics(buf: bytes) -> RunStats:
    fr = parse_frames(buf)
    if len(fr) != 13:
        raise ValueError(f"run statistics: expected 13 frames, got {len(fr)}")
    v = {p: d for p, s, d in fr}
    for p, s, d in fr:
        if s:
            raise DPP3Error(p, s, d)
    return RunStats(
        active=bool(v[5]),
        real_time=u32(v[6], v[7]) * ELAPSED_TICK,
        live_time=u32(v[8], v[9]) * ELAPSED_TICK,
        output_counts=u32(v[10], v[11]),
        input_counts=u32(v[12], v[13]),
        ocr=float(u32(v[14], v[15])),
        icr=float(u32(v[16], v[17])),
    )


# ---- unit conversions (user units <-> raw register values) -------------------------------

def us_to_ticks(us: float) -> int:
    return int(round(us * 1e-6 / FILTER_TICK))


def ticks_to_us(t: int) -> float:
    return round(t * FILTER_TICK * 1e6, 6)


def nearest_slow_peaking(ticks: int) -> int:
    return min(SLOW_PEAKING_ALLOWED, key=lambda a: abs(a - ticks))


def gain_to_raw(ev_per_bin_hint: float | None = None, raw: int | None = None) -> int:
    """5461 ~ 5 eV/bin; raw x eV/bin ~ const 27305 (approximate, detector dependent)."""
    if raw is not None:
        return int(raw)
    return int(round(27305.0 / ev_per_bin_hint))


def offset_bins_to_raw(bins: float) -> int:
    return int(round(bins / 256.0 * 32768 + 32768))


def offset_raw_to_bins(raw: int) -> float:
    return round((raw - 32768) * 256.0 / 32768.0, 4)


def board_temp_c(raw: int) -> float:
    return round(raw / 16.0 - 273.15, 2)


def decode_mca(buf: bytes, bytes_per_bin: int):
    import numpy as np
    b = np.frombuffer(buf, dtype=np.uint8)
    if bytes_per_bin == 1:
        return b.astype(np.int64)
    if bytes_per_bin == 2:
        return b.view("<u2").astype(np.int64)
    b = b.reshape(-1, 3).astype(np.int64)
    return b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)


def decode_scope(buf: bytes):
    import numpy as np
    b = np.frombuffer(buf, dtype=np.uint8).reshape(-1, 3).astype(np.int64)
    return b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
