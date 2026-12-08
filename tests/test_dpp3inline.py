"""Tests against the built-in protocol simulator: python -m pytest -q"""
import time

import numpy as np
import pytest

from dpp3inline import protocol as pr
from dpp3inline.acquisition import AcqConfig, AcquisitionEngine, AnalysisSetup, load_mca, save_mca
from dpp3inline.analysis import Calibration, EnergyCal, LineFit, LineFitConfig, fit_peak
from dpp3inline.device import DPP3
from dpp3inline.simulator import SimState, serve


@pytest.fixture(params=["tcp", "udp"])
def dev(request):
    port = 32000 + (request.param == "udp")
    srv = serve(SimState(seed=1), port, protocol=request.param)
    d = DPP3("127.0.0.1", port, request.param).open()
    yield d
    d.close()
    srv.shutdown()
    srv.server_close()


def test_frames():
    assert pr.frame(pr.P.RUN_START, 1, 0) == b"\x00\x01\x00\x00"
    assert pr.parse_frames(b"\x49\x00\x12\x34") == [(73, 0, 0x1234)]
    v = 12_000_000                                    # 120 s real time, manual example
    assert (v & 0xFFFF, v >> 16) == (0x1B00, 0xB7)


def test_decode_mca():
    raw = bytes([1, 0, 0, 0, 1, 0, 0, 0, 1])
    assert list(pr.decode_mca(raw, 3)) == [1, 256, 65536]
    assert list(pr.decode_mca(bytes([1, 2, 3, 4]), 2)) == [0x0201, 0x0403]


def test_info_and_settings(dev):
    inf = dev.info()
    assert inf.firmware.startswith("0.3")
    s = dev.set_setting("slow_peaking_us", 0.1)
    assert abs(s - 0.1) < 1e-9
    assert dev.set_setting("slow_peaking_us", 0.17) == pytest.approx(0.15)   # snapped to allowed value
    with pytest.raises(pr.DPP3Error):
        dev.write(pr.P.FW_MAJOR, 1)                                          # read-only


def test_preset_run(dev):
    dev.set_stop_condition(pr.StopCondition.REAL_TIME, 0.2)
    dev.start()
    t = time.monotonic()
    while dev.read(pr.P.RUN_STATUS) and time.monotonic() - t < 2:
        time.sleep(0.01)
    spec, st = dev.snapshot()
    assert st.real_time == pytest.approx(0.2, abs=1e-4)
    assert spec.sum() == st.output_counts


def test_scope(dev):
    t, y = dev.scope(0)
    assert len(y) == pr.SCOPE_POINTS and y.max() > 0


def test_linefit_unbiased():
    st = SimState(seed=2)
    mod = st.model(4096)
    cal = EnergyCal.from_device(5461, 0, 60 + 40 / np.sqrt(0.1))
    lf = LineFit(cal, LineFitConfig(["Al", "Si", "Rh-L", "Ar"], (1.15, 3.4), 1), 4096)
    rng = np.random.default_rng(0)
    big = lf.fit(rng.multinomial(2_000_000, mod)).lines["Si"].area / 2_000_000
    a = np.array([lf.fit(rng.multinomial(2000, mod)).lines["Si"].area for _ in range(300)])
    assert a.mean() / 2000 == pytest.approx(big, rel=0.02)


def test_peakfit():
    x = np.arange(4096)
    cal = EnergyCal(0, 0.005, 0, 150)
    y = np.random.default_rng(1).poisson(5 + 5000 * np.exp(-0.5 * ((x * 0.005 - 1.74) / 0.07) ** 2))
    r = fit_peak(y, cal, (1.5, 2.0))
    assert r.ok and r.centroid_kev == pytest.approx(1.74, abs=0.002)
    assert r.fwhm_ev == pytest.approx(70 * 2.3548, rel=0.03)


def test_calibration():
    c = Calibration(model="linear", points=[(1000, 0.5), (2000, 1.0), (3000, 1.5)])
    c.fit_from_points()
    assert c.evaluate(2500) == pytest.approx(1.25)
    c.target, c.tolerance = 1.0, 0.1
    assert c.status(1.05) == "OK" and c.status(1.2) == "HIGH"
    t = Calibration(model="table", points=[(0, 0), (10, 1), (20, 4)])
    assert t.evaluate(15) == pytest.approx(2.5) and t.evaluate(30) == pytest.approx(7.0)


@pytest.mark.parametrize("mode", ["continuous", "preset"])
def test_engine(dev, mode):
    frames = []
    setup = AnalysisSetup(EnergyCal.from_device(5461, 0, 186), LineFitConfig(["Al", "Si"], (1.2, 2.2), 1),
                          [Calibration("Si", "g/m2", "Si")])
    eng = AcquisitionEngine(dev, AcqConfig(0.1, mode, 5, max_frames=12), setup, frames.append, pytest.fail)
    eng.start()
    eng._thread.join(10)
    assert len(frames) == 12
    rt = np.array([f.real_time for f in frames[1:]])
    assert abs(rt.mean() - 0.1) < 0.01
    assert all(f.fit is not None and "Si" in f.quantities for f in frames)


def test_mca_roundtrip(tmp_path):
    y = np.arange(100)
    p = tmp_path / "a.mca"
    save_mca(str(p), y, 1.0, 0.9, EnergyCal())
    z, meta = load_mca(str(p))
    assert (z == y).all() and float(meta["LIVE_TIME"]) == 0.9
