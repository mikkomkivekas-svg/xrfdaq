"""DPP3 Inline - desktop GUI (PySide6 + pyqtgraph)."""
from __future__ import annotations

import json
import math
import os
import sys
import time
from collections import deque

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from . import protocol as pr
from .acquisition import (AcqConfig, AcquisitionEngine, AnalysisSetup, CsvLogger, Frame, load_mca,
                          save_csv_spectrum, save_json, save_mca)
from .analysis import LINES, Calibration, EnergyCal, LineFit, LineFitConfig, fit_peak, peak_energy
from .device import DPP3, SETTINGS

APP = "DPP3 Inline"
CONFIG_PATH = os.path.join(os.path.expanduser("~"), ".dpp3inline", "config.json")
STATUS_COLORS = {"OK": "#1b8a3a", "HIGH": "#c0392b", "LOW": "#c0392b"}
pg.setConfigOptions(antialias=False, background="w", foreground="k")


def dspin(lo, hi, val, dec=3, step=None, suffix=""):
    w = QtWidgets.QDoubleSpinBox()
    w.setRange(lo, hi)
    w.setDecimals(dec)
    w.setValue(val)
    if step:
        w.setSingleStep(step)
    if suffix:
        w.setSuffix(" " + suffix)
    w.setKeyboardTracking(False)
    return w


def ispin(lo, hi, val):
    w = QtWidgets.QSpinBox()
    w.setRange(lo, hi)
    w.setValue(val)
    w.setKeyboardTracking(False)
    return w


class Bridge(QtCore.QObject):
    frame = QtCore.Signal(object)
    error = QtCore.Signal(str)
    status = QtCore.Signal(str)


# =============================================================================================

class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP)
        self.resize(1400, 880)
        self.dev: DPP3 | None = None
        self.sim_server = None
        self.engine: AcquisitionEngine | None = None
        self.logger: CsvLogger | None = None
        self.setup = AnalysisSetup(EnergyCal.from_device(5461, 0, 186.0),
                                   LineFitConfig(["Al", "Si", "Rh-L", "Ar"], (1.15, 3.4), 1),
                                   [Calibration("Si", "g/m²", "Si", "", "linear", [0.0, 1.0e-4])])
        self.last_frame: Frame | None = None
        self.spectrum: np.ndarray | None = None
        self.spectrum_live = float("nan")
        self.trend = deque(maxlen=20000)
        self.bridge = Bridge()
        self.bridge.frame.connect(self.on_frame)
        self.bridge.error.connect(self.on_error)
        self.bridge.status.connect(lambda s: self.statusBar().showMessage(s))
        self._last_draw = 0.0
        self._build()
        self.load_config(CONFIG_PATH, quiet=True)
        self._refresh_analysis_widgets()

    # ------------------------------------------------------------------ layout
    def _build(self):
        central = QtWidgets.QSplitter(Qt.Horizontal)
        self.setCentralWidget(central)
        left = QtWidgets.QWidget()
        left.setMaximumWidth(360)
        lv = QtWidgets.QVBoxLayout(left)
        lv.addWidget(self._build_connection())
        lv.addWidget(self._build_acq_controls())
        lv.addWidget(self._build_logging())
        lv.addStretch(1)
        central.addWidget(left)
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(self._build_spectrum_tab(), "Spectrum")
        self.tabs.addTab(self._build_trend_tab(), "Trend")
        self.tabs.addTab(self._build_analysis_tab(), "Analysis")
        self.tabs.addTab(self._build_settings_tab(), "DPP settings")
        self.tabs.addTab(self._build_scope_tab(), "Scope")
        self.tabs.addTab(self._build_diag_tab(), "Diagnostics")
        central.addWidget(self.tabs)
        central.setStretchFactor(1, 1)

        m = self.menuBar().addMenu("&File")
        m.addAction("Open spectrum (.mca)…", self.open_spectrum)
        m.addAction("Save spectrum…", self.save_spectrum)
        m.addSeparator()
        m.addAction("Load configuration…", lambda: self._pick_and(self.load_config, open_=True))
        m.addAction("Save configuration…", lambda: self._pick_and(self.save_config, open_=False))
        m.addSeparator()
        m.addAction("Quit", self.close)
        self.statusBar().showMessage("Not connected")

    def _build_connection(self):
        g = QtWidgets.QGroupBox("Connection")
        f = QtWidgets.QFormLayout(g)
        self.host = QtWidgets.QLineEdit("192.168.0.100")
        self.port = ispin(1, 65535, pr.DEFAULT_PORT)
        self.proto = QtWidgets.QComboBox()
        self.proto.addItems(["TCP", "UDP"])
        self.use_sim = QtWidgets.QCheckBox("Use built-in simulator (no hardware)")
        self.btn_connect = QtWidgets.QPushButton("Connect")
        self.btn_connect.clicked.connect(self.toggle_connect)
        self.info = QtWidgets.QLabel("—")
        self.info.setWordWrap(True)
        self.info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        f.addRow("Host / IP", self.host)
        f.addRow("Port", self.port)
        f.addRow("Protocol", self.proto)
        f.addRow(self.use_sim)
        f.addRow(self.btn_connect)
        f.addRow(self.info)
        return g

    def _build_acq_controls(self):
        g = QtWidgets.QGroupBox("Acquisition")
        f = QtWidgets.QFormLayout(g)
        self.mode = QtWidgets.QComboBox()
        self.mode.addItems(["Repeat: continuous (no gaps)", "Repeat: preset run per frame", "Single run (VICOScope-style)"])
        self.mode.currentIndexChanged.connect(self._mode_changed)
        self.frame_s = dspin(0.01, 3600, 0.1, 3, 0.05, "s")
        self.avg_n = ispin(1, 10000, 10)
        self.live_src = QtWidgets.QComboBox()
        self.live_src.addItems(["DPP live time", "Real time × OCR/ICR"])
        self.stop_type = QtWidgets.QComboBox()
        self.stop_type.addItems(["None (manual stop)", "Live time (s)", "Real time (s)", "Input counts", "Output counts"])
        self.stop_type.setCurrentIndex(2)
        self.stop_val = dspin(0, 4.29e9, 10.0, 2)
        self.resume = QtWidgets.QCheckBox("Resume (add to existing MCA data)")
        self.btn_start = QtWidgets.QPushButton("▶  Start")
        self.btn_stop = QtWidgets.QPushButton("■  Stop")
        self.btn_clear = QtWidgets.QPushButton("Clear")
        self.btn_start.clicked.connect(self.start_acq)
        self.btn_stop.clicked.connect(self.stop_acq)
        self.btn_clear.clicked.connect(self.clear_data)
        for b in (self.btn_start, self.btn_stop):
            b.setMinimumHeight(34)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.btn_start)
        row.addWidget(self.btn_stop)
        row.addWidget(self.btn_clear)
        f.addRow("Mode", self.mode)
        self.lbl_frame = QtWidgets.QLabel("Frame time")
        f.addRow(self.lbl_frame, self.frame_s)
        self.lbl_avg = QtWidgets.QLabel("Rolling average (frames)")
        f.addRow(self.lbl_avg, self.avg_n)
        f.addRow("Live time source", self.live_src)
        self.lbl_stop = QtWidgets.QLabel("Stop condition")
        f.addRow(self.lbl_stop, self.stop_type)
        self.lbl_stopv = QtWidgets.QLabel("Stop value")
        f.addRow(self.lbl_stopv, self.stop_val)
        f.addRow(self.resume)
        f.addRow(row)
        self._mode_changed()
        return g

    def _build_logging(self):
        g = QtWidgets.QGroupBox("Logging (repeat modes)")
        f = QtWidgets.QFormLayout(g)
        self.log_enable = QtWidgets.QCheckBox("Write results CSV")
        self.log_dir = QtWidgets.QLineEdit(os.path.join(os.path.expanduser("~"), "dpp3inline_data"))
        b = QtWidgets.QPushButton("…")
        b.setMaximumWidth(30)
        b.clicked.connect(self._pick_log_dir)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.log_dir)
        row.addWidget(b)
        self.save_every = ispin(0, 1000000, 0)
        self.save_every.setToolTip("Save every Nth frame spectrum as .mca (0 = none)")
        f.addRow(self.log_enable)
        f.addRow("Folder", row)
        f.addRow("Save spectrum every N frames", self.save_every)
        return g

    def _build_spectrum_tab(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        top = QtWidgets.QHBoxLayout()
        self.show_what = QtWidgets.QComboBox()
        self.show_what.addItems(["Rolling window", "Last frame", "Cumulative"])
        self.logy = QtWidgets.QCheckBox("Log y")
        self.logy.toggled.connect(lambda on: self.plot.setLogMode(False, on))
        self.xkev = QtWidgets.QCheckBox("Energy axis (keV)")
        self.xkev.setChecked(True)
        self.xkev.toggled.connect(lambda _: (self._update_markers(), self.redraw()))
        self.show_fit = QtWidgets.QCheckBox("Show fit")
        self.show_fit.setChecked(True)
        btn_zoom = QtWidgets.QPushButton("Zoom to fit region")
        btn_zoom.clicked.connect(self._zoom_roi)
        btn_full = QtWidgets.QPushButton("Full range")
        btn_full.clicked.connect(lambda: self.plot.enableAutoRange())
        for x in (QtWidgets.QLabel("Show"), self.show_what, self.logy, self.xkev, self.show_fit, btn_zoom, btn_full):
            top.addWidget(x)
        top.addStretch(1)
        v.addLayout(top)

        self.plot = pg.PlotWidget()
        self.plot.showGrid(x=True, y=True, alpha=0.25)
        self.plot.setLabel("left", "Counts")
        self.plot.setAutoVisible(y=True)
        self.curve = self.plot.plot([], [], pen=pg.mkPen("#1f4e79", width=1), stepMode="center")
        self.fit_curve = self.plot.plot([], [], pen=pg.mkPen("#d35400", width=2))
        self.roi = pg.LinearRegionItem(values=self.setup.fit.roi_kev, brush=(255, 200, 0, 30))
        self.roi.sigRegionChangeFinished.connect(self._roi_moved)
        self.plot.addItem(self.roi)
        self.markers = []
        v.addWidget(self.plot, 1)

        bottom = QtWidgets.QHBoxLayout()
        self.stats_lbl = QtWidgets.QLabel()
        self.stats_lbl.setTextFormat(Qt.RichText)
        self.stats_lbl.setMinimumWidth(260)
        bottom.addWidget(self.stats_lbl)
        self.res_table = QtWidgets.QTableWidget(0, 5)
        self.res_table.setHorizontalHeaderLabels(["Line group", "Frame cps", "± ", "Window cps", "± "])
        self.res_table.verticalHeader().setVisible(False)
        self.res_table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.res_table.setMaximumHeight(170)
        bottom.addWidget(self.res_table, 1)
        self.big = QtWidgets.QLabel("—")
        self.big.setTextFormat(Qt.RichText)
        self.big.setAlignment(Qt.AlignCenter)
        self.big.setMinimumWidth(320)
        self.big.setStyleSheet("QLabel{border:1px solid #bbb; border-radius:6px; padding:6px;}")
        bottom.addWidget(self.big)
        v.addLayout(bottom)
        return w

    def _build_trend_tab(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        top = QtWidgets.QHBoxLayout()
        self.trend_sel = QtWidgets.QComboBox()
        self.trend_sel.currentIndexChanged.connect(lambda _: self.redraw_trend())
        self.trend_len = ispin(10, 20000, 600)
        btn = QtWidgets.QPushButton("Clear trend")
        btn.clicked.connect(lambda: (self.trend.clear(), self.redraw_trend()))
        for x in (QtWidgets.QLabel("Quantity"), self.trend_sel, QtWidgets.QLabel("Show last N frames"),
                  self.trend_len, btn):
            top.addWidget(x)
        top.addStretch(1)
        v.addLayout(top)
        self.tplot = pg.PlotWidget()
        self.tplot.showGrid(x=True, y=True, alpha=0.25)
        self.tplot.setLabel("bottom", "Time", "s")
        self.tplot.addLegend()
        self.t_frame = self.tplot.plot([], [], pen=None, symbol="o", symbolSize=5,
                                       symbolBrush=(120, 120, 120, 120), symbolPen=None, name="frame")
        self.t_avg = self.tplot.plot([], [], pen=pg.mkPen("#c0392b", width=2), name="rolling window")
        self.t_target = pg.InfiniteLine(angle=0, pen=pg.mkPen("#1b8a3a", style=Qt.DashLine))
        self.t_lo = pg.InfiniteLine(angle=0, pen=pg.mkPen("#999", style=Qt.DotLine))
        self.t_hi = pg.InfiniteLine(angle=0, pen=pg.mkPen("#999", style=Qt.DotLine))
        for ln in (self.t_target, self.t_lo, self.t_hi):
            self.tplot.addItem(ln)
            ln.hide()
        v.addWidget(self.tplot, 1)
        self.rplot = pg.PlotWidget()
        self.rplot.setMaximumHeight(200)
        self.rplot.showGrid(x=True, y=True, alpha=0.25)
        self.rplot.setLabel("left", "ICR (cps)")
        self.rplot.setXLink(self.tplot)
        self.r_icr = self.rplot.plot([], [], pen=pg.mkPen("#1f4e79"))
        v.addWidget(self.rplot)
        return w

    def _build_analysis_tab(self):
        w = QtWidgets.QWidget()
        h = QtWidgets.QHBoxLayout(w)

        # energy calibration + fit setup
        col1 = QtWidgets.QVBoxLayout()
        g = QtWidgets.QGroupBox("Energy calibration  E = offset + gain·ch")
        f = QtWidgets.QFormLayout(g)
        self.cal_off = dspin(-10, 10, 0, 5, 0.001, "keV")
        self.cal_gain = dspin(1e-5, 1, 0.005, 7, 1e-5, "keV/ch")
        self.cal_noise = dspin(10, 500, 186, 1, 1, "eV")
        self.cal_noise.setToolTip("Electronic-noise FWHM; resolution model FWHM² = noise² + 2.355²·3.66 eV·F·E")
        b_dev = QtWidgets.QPushButton("From DPP gain/offset")
        b_dev.clicked.connect(self.cal_from_device)
        b_tune = QtWidgets.QPushButton("Auto-tune shift + noise on window/cumulative")
        b_tune.clicked.connect(self.autotune)
        self.tp_e1, self.tp_e2 = dspin(0, 50, 1.4867, 4, suffix="keV"), dspin(0, 50, 1.7398, 4, suffix="keV")
        b_2p = QtWidgets.QPushButton("Two-point: fit peaks near E1 and E2")
        b_2p.clicked.connect(self.two_point_cal)
        for lab, wid in (("Offset", self.cal_off), ("Gain", self.cal_gain), ("Noise FWHM", self.cal_noise)):
            f.addRow(lab, wid)
        f.addRow(b_dev)
        f.addRow(b_tune)
        f.addRow("E1", self.tp_e1)
        f.addRow("E2", self.tp_e2)
        f.addRow(b_2p)
        col1.addWidget(g)

        g2 = QtWidgets.QGroupBox("Line fit")
        f2 = QtWidgets.QFormLayout(g2)
        self.el_list = QtWidgets.QListWidget()
        for el in LINES:
            it = QtWidgets.QListWidgetItem(f"{el}  ({peak_energy(el):.3f} keV)")
            it.setData(Qt.UserRole, el)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Unchecked)
            self.el_list.addItem(it)
        self.el_list.setMaximumHeight(230)
        self.roi_lo, self.roi_hi = dspin(0, 50, 1.15, 3, 0.01, "keV"), dspin(0, 50, 3.4, 3, 0.01, "keV")
        self.bg_order = QtWidgets.QComboBox()
        self.bg_order.addItems(["None", "Constant", "Linear", "Quadratic"])
        self.bg_order.setCurrentIndex(2)
        self.peak_enable = QtWidgets.QCheckBox("Also fit one free peak in")
        self.pk_lo, self.pk_hi = dspin(0, 50, 1.6, 3, 0.01, "keV"), dspin(0, 50, 1.9, 3, 0.01, "keV")
        pk = QtWidgets.QHBoxLayout()
        pk.addWidget(self.pk_lo)
        pk.addWidget(self.pk_hi)
        b_apply = QtWidgets.QPushButton("Apply analysis settings")
        b_apply.setStyleSheet("font-weight:bold")
        b_apply.clicked.connect(self.apply_analysis)
        f2.addRow("Line groups", self.el_list)
        f2.addRow("Region from", self.roi_lo)
        f2.addRow("Region to", self.roi_hi)
        f2.addRow("Background", self.bg_order)
        f2.addRow(self.peak_enable, pk)
        f2.addRow(b_apply)
        col1.addWidget(g2)
        col1.addStretch(1)
        h.addLayout(col1, 1)

        # calibration functions
        col2 = QtWidgets.QVBoxLayout()
        g3 = QtWidgets.QGroupBox("Calibration and reference comparison")
        f3 = QtWidgets.QFormLayout(g3)
        self.cal_pick = QtWidgets.QComboBox()
        self.cal_pick.currentIndexChanged.connect(self._show_calibration)
        rowb = QtWidgets.QHBoxLayout()
        for txt, fn in (("New", self.new_calibration), ("Delete", self.delete_calibration)):
            b = QtWidgets.QPushButton(txt)
            b.clicked.connect(fn)
            rowb.addWidget(b)
        self.c_name = QtWidgets.QLineEdit()
        self.c_unit = QtWidgets.QLineEdit()
        self.c_el = QtWidgets.QComboBox()
        self.c_norm = QtWidgets.QComboBox()
        self.c_model = QtWidgets.QComboBox()
        self.c_model.addItems(["linear", "quadratic", "power", "table"])
        self.c_coeffs = QtWidgets.QLineEdit()
        self.c_coeffs.setToolTip("linear: a, b  (q = a + b·s)\nquadratic: a, b, c\npower: a, b  (q = a·s^b)")
        self.c_target = QtWidgets.QLineEdit()
        self.c_tol = QtWidgets.QLineEdit()
        self.pts = QtWidgets.QTableWidget(0, 2)
        self.pts.setHorizontalHeaderLabels(["Signal", "Known value"])
        self.pts.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.pts.setMinimumHeight(150)
        self.known = QtWidgets.QLineEdit()
        self.known.setPlaceholderText("known value of the sample now under the beam")
        b_add = QtWidgets.QPushButton("Add current window signal as reference point")
        b_add.clicked.connect(self.add_ref_point)
        b_delpt = QtWidgets.QPushButton("Remove selected point")
        b_delpt.clicked.connect(lambda: [self.pts.removeRow(r.row()) for r in
                                         sorted(self.pts.selectionModel().selectedRows(), key=lambda x: -x.row())])
        b_fit = QtWidgets.QPushButton("Fit function to reference points")
        b_fit.clicked.connect(self.fit_calibration)
        b_save = QtWidgets.QPushButton("Apply calibration")
        b_save.setStyleSheet("font-weight:bold")
        b_save.clicked.connect(self.store_calibration)
        self.calplot = pg.PlotWidget()
        self.calplot.setMinimumHeight(180)
        self.calplot.showGrid(x=True, y=True, alpha=0.3)
        self.cal_pts_item = self.calplot.plot([], [], pen=None, symbol="o")
        self.cal_fn_item = self.calplot.plot([], [], pen=pg.mkPen("#c0392b"))
        self.cal_now_item = pg.InfiniteLine(angle=90, pen=pg.mkPen("#1f4e79", style=Qt.DashLine))
        self.calplot.addItem(self.cal_now_item)
        f3.addRow(self.cal_pick, rowb)
        f3.addRow("Name", self.c_name)
        f3.addRow("Unit", self.c_unit)
        f3.addRow("Signal: line group", self.c_el)
        f3.addRow("…divided by (optional)", self.c_norm)
        f3.addRow("Function", self.c_model)
        f3.addRow("Coefficients", self.c_coeffs)
        f3.addRow("Target / reference value", self.c_target)
        f3.addRow("Tolerance (±, same unit)", self.c_tol)
        f3.addRow(self.pts)
        f3.addRow(self.known)
        f3.addRow(b_add)
        f3.addRow(b_delpt)
        f3.addRow(b_fit)
        f3.addRow(self.calplot)
        f3.addRow(b_save)
        col2.addWidget(g3)
        h.addLayout(col2, 1)
        return w

    def _build_settings_tab(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QtWidgets.QWidget()
        grid = QtWidgets.QVBoxLayout(inner)
        self.set_widgets = {}
        groups = {}
        for s in SETTINGS:
            if s.group not in groups:
                gb = QtWidgets.QGroupBox(s.group)
                groups[s.group] = QtWidgets.QFormLayout(gb)
                grid.addWidget(gb)
            if s.kind == "float":
                wid = dspin(s.lo, s.hi, s.lo, 4 if s.unit == "µs" else 3, suffix=s.unit)
            elif s.kind == "int":
                wid = ispin(int(s.lo), int(s.hi), int(s.lo))
                if s.unit:
                    wid.setSuffix(" " + s.unit)
            elif s.kind == "bool":
                wid = QtWidgets.QCheckBox()
            else:
                wid = QtWidgets.QComboBox()
                wid.addItems(list(s.choices))
            if s.tip:
                wid.setToolTip(s.tip)
            self.set_widgets[s.key] = wid
            groups[s.group].addRow(s.label, wid)
        grid.addStretch(1)
        scroll.setWidget(inner)
        v.addWidget(scroll, 1)
        row = QtWidgets.QHBoxLayout()
        for txt, fn in (("Read from DPP", self.read_settings), ("Write to DPP", self.write_settings)):
            b = QtWidgets.QPushButton(txt)
            b.clicked.connect(fn)
            row.addWidget(b)
        self.slot = QtWidgets.QComboBox()
        self.slot.addItems(["Slot 0", "Slot 1"])
        for txt, fn in (("Save working set to slot", self.save_slot), ("Load slot", self.load_slot)):
            b = QtWidgets.QPushButton(txt)
            b.clicked.connect(fn)
            row.addWidget(b)
        row.addWidget(self.slot)
        b = QtWidgets.QPushButton("Export settings JSON…")
        b.clicked.connect(self.export_settings)
        row.addWidget(b)
        row.addStretch(1)
        v.addLayout(row)
        note = QtWidgets.QLabel("Settings that affect pulse processing or the MCA format cannot be changed while "
                                "a run is active (status 0x05) — stop acquisition first. Saving to a slot makes the "
                                "working set survive power cycles.")
        note.setWordWrap(True)
        note.setStyleSheet("color:#555")
        v.addWidget(note)
        return w

    def _build_scope_tab(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        row = QtWidgets.QHBoxLayout()
        self.sc_src = QtWidgets.QComboBox()
        self.sc_src.addItems(pr.SCOPE_SOURCES)
        self.sc_trig = QtWidgets.QComboBox()
        self.sc_trig.addItems(pr.TRIGGER_SOURCES)
        self.sc_tval = ispin(0, 65535, 0)
        self.sc_int = ispin(1, 65535, 1)
        self.sc_int.setToolTip("Down-sampling of 80 MHz: 1 = 102.4 µs trace, 10 = 1.024 ms")
        self.sc_to = QtWidgets.QComboBox()
        self.sc_to.addItems([f"{s} s" for s in pr.SCOPE_TIMEOUTS_S])
        self.sc_signed = QtWidgets.QCheckBox("Signed")
        b = QtWidgets.QPushButton("Acquire trace")
        b.clicked.connect(self.get_scope)
        for x in (QtWidgets.QLabel("Signal"), self.sc_src, QtWidgets.QLabel("Trigger"), self.sc_trig,
                  QtWidgets.QLabel("Value"), self.sc_tval, QtWidgets.QLabel("Interval"), self.sc_int,
                  QtWidgets.QLabel("Timeout"), self.sc_to, self.sc_signed, b):
            row.addWidget(x)
        row.addStretch(1)
        v.addLayout(row)
        self.splot = pg.PlotWidget()
        self.splot.showGrid(x=True, y=True, alpha=0.25)
        self.splot.setLabel("bottom", "Time", "s")
        self.scurve = self.splot.plot([], [], pen=pg.mkPen("#1f4e79"))
        v.addWidget(self.splot, 1)
        return w

    def _build_diag_tab(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        row = QtWidgets.QHBoxLayout()
        self.raw_id = ispin(0, 255, 73)
        self.raw_val = ispin(0, 65535, 0)
        row.addWidget(QtWidgets.QLabel("Parameter ID"))
        row.addWidget(self.raw_id)
        row.addWidget(QtWidgets.QLabel("Value"))
        row.addWidget(self.raw_val)
        for txt, fn in (("Read", lambda: self.raw_cmd(False)), ("Write", lambda: self.raw_cmd(True)),
                        ("Read all 256", self.read_all), ("Ethernet config", self.show_eth),
                        ("Board temp / MCU", self.show_temp)):
            b = QtWidgets.QPushButton(txt)
            b.clicked.connect(fn)
            row.addWidget(b)
        row.addStretch(1)
        v.addLayout(row)
        row2 = QtWidgets.QHBoxLayout()
        self.mcu_hex = QtWidgets.QLineEdit()
        self.mcu_hex.setPlaceholderText("MCU datagram as hex bytes (format: KETEK Definition_MCU_Datagram / VICOLib source)")
        self.mcu_len = ispin(0, 1024, 8)
        b = QtWidgets.QPushButton("MCU pass-through")
        b.clicked.connect(self.mcu_send)
        row2.addWidget(self.mcu_hex, 1)
        row2.addWidget(QtWidgets.QLabel("Reply bytes"))
        row2.addWidget(self.mcu_len)
        row2.addWidget(b)
        v.addLayout(row2)
        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(5000)
        f = QtGui.QFont("Consolas")
        f.setStyleHint(QtGui.QFont.Monospace)
        self.log.setFont(f)
        v.addWidget(self.log, 1)
        return w

    # ------------------------------------------------------------------ helpers
    def msg(self, text, error=False):
        ts = time.strftime("%H:%M:%S")
        self.log.appendPlainText(f"{ts}  {'ERROR ' if error else ''}{text}")
        self.statusBar().showMessage(text, 8000)

    def guard(self, fn, *a):
        try:
            return fn(*a)
        except Exception as e:
            self.msg(f"{type(e).__name__}: {e}", error=True)
            return None

    def need_dev(self):
        if not (self.dev and self.dev.connected):
            self.msg("not connected", error=True)
            return False
        return True

    def _pick_log_dir(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Data folder", self.log_dir.text())
        if d:
            self.log_dir.setText(d)

    def _pick_and(self, fn, open_=True):
        if open_:
            p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Configuration", "", "JSON (*.json)")
        else:
            p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Configuration", "dpp3inline_config.json", "JSON (*.json)")
        if p:
            fn(p)

    def _mode_changed(self):
        single = self.mode.currentIndex() == 2
        self.lbl_frame.setText("Display update" if single else "Frame time")
        for wd in (self.stop_type, self.stop_val, self.resume, self.lbl_stop, self.lbl_stopv):
            wd.setVisible(single)
        self.avg_n.setVisible(not single)
        self.lbl_avg.setVisible(not single)
        if single and self.frame_s.value() < 0.2:
            self.frame_s.setValue(0.5)

    # ------------------------------------------------------------------ connection
    def toggle_connect(self):
        if self.dev and self.dev.connected:
            self.stop_acq()
            self.dev.close()
            self.dev = None
            if self.sim_server:
                self.sim_server.shutdown()
                self.sim_server = None
            self.btn_connect.setText("Connect")
            self.info.setText("—")
            self.msg("disconnected")
            return
        host, port, proto = self.host.text().strip(), self.port.value(), self.proto.currentText().lower()
        if self.use_sim.isChecked():
            from .simulator import SimState, serve
            host = "127.0.0.1"
            try:
                self.sim_server = serve(SimState(), port, host, proto)
            except OSError as e:
                self.msg(f"simulator could not bind port {port}: {e}", error=True)
                return
        try:
            self.dev = DPP3(host, port, proto).open()
            inf = self.dev.info()
        except Exception as e:
            self.msg(f"connect failed: {e}", error=True)
            self.dev = None
            return
        self.btn_connect.setText("Disconnect")
        self.info.setText(f"<b>{'SIMULATOR' if self.sim_server else host}</b><br>FW {inf.firmware} (variant {inf.variant})"
                          f"<br>MAC {inf.mac}<br>Board {inf.board_temp_c:.1f} °C · MCU {inf.mcu_flags}")
        self.msg(f"connected to {host}:{port}/{proto}, firmware {inf.firmware}")
        self.read_settings()
        nb, bpb = self.dev.mca_format()
        self.msg(f"MCA {nb} bins × {bpb} bytes")

    # ------------------------------------------------------------------ acquisition
    def acq_config(self) -> AcqConfig:
        return AcqConfig(
            frame_s=self.frame_s.value(),
            mode=["continuous", "preset", "single"][self.mode.currentIndex()],
            average_frames=self.avg_n.value(),
            live_time_source=["dpp", "ratio"][self.live_src.currentIndex()],
            peak_roi_kev=(self.pk_lo.value(), self.pk_hi.value()) if self.peak_enable.isChecked() else None,
            single_stop=self.stop_type.currentIndex(), single_value=self.stop_val.value(),
            single_resume=self.resume.isChecked())

    def start_acq(self):
        if not self.need_dev():
            return
        if self.engine and self.engine.running:
            return
        cfg = self.acq_config()
        self.engine = AcquisitionEngine(self.dev, cfg, self.setup, self.bridge.frame.emit,
                                        self.bridge.error.emit, self.bridge.status.emit)
        if cfg.mode != "single" and self.log_enable.isChecked():
            os.makedirs(self.log_dir.text(), exist_ok=True)
            stamp = time.strftime("%Y%m%d_%H%M%S")
            path = os.path.join(self.log_dir.text(), f"results_{stamp}.csv")
            self.logger = CsvLogger(path, self.setup.fit.elements, [c.name for c in self.setup.calibrations],
                                    self.save_every.value(), os.path.join(self.log_dir.text(), f"spectra_{stamp}"),
                                    self.setup.cal)
            self.engine.loggers.append(self.logger)
            self.msg(f"logging to {path}")
        self.engine.start()
        self.btn_start.setEnabled(False)
        self.msg(f"started ({cfg.mode}, {cfg.frame_s:g} s)")

    def stop_acq(self):
        if self.engine:
            self.engine.stop()
        if self.logger:
            self.logger.close()
            self.logger = None
        self.btn_start.setEnabled(True)

    def clear_data(self):
        if self.engine:
            self.engine.clear_cumulative()
        self.trend.clear()
        self.spectrum = None
        self.last_frame = None
        self.curve.setData([], [])
        self.fit_curve.setData([], [])
        self.redraw_trend()

    def on_error(self, text):
        self.msg(text, error=True)
        if self.engine and not self.engine.running:
            self.stop_acq()

    def on_frame(self, fr: Frame):
        self.last_frame = fr
        q = {k: v for k, v in fr.quantities.items()}
        qf = {k: v for k, v in fr.quantities_frame.items()}
        rates = {}
        if fr.fit:
            rates = {k: (fr.fit.lines[k].rate, fr.fit_avg.lines[k].rate) for k in fr.fit.lines}
        self.trend.append((fr.wall_time, fr.icr, qf, q, rates))
        if self.engine and not self.engine.running:
            self.btn_start.setEnabled(True)
        now = time.monotonic()
        if now - self._last_draw < 0.08:         # cap redraw at ~12 Hz
            return
        self._last_draw = now
        self.redraw()
        if self.tabs.currentIndex() == 1:
            self.redraw_trend()

    # ------------------------------------------------------------------ drawing
    def _x(self, n):
        ch = np.arange(n + 1) - 0.5
        return self.setup.cal.energy(ch) if self.xkev.isChecked() else ch

    def redraw(self):
        fr = self.last_frame
        if fr is not None:
            sel = self.show_what.currentIndex()
            single = self.engine is not None and self.engine.cfg.mode == "single"
            win = self.engine.window_spectrum() if (self.engine and not single and sel == 0) else None
            if sel == 1 or single or (sel == 0 and win is None):
                y, fit, live = fr.spectrum, fr.fit, fr.live_time
            elif sel == 2 and fr.cumulative is not None:
                y, fit, live = fr.cumulative, None, float("nan")
            else:
                y, fit, live = win, fr.fit_avg, fr.avg_live_time
            self.spectrum, self.spectrum_live = y, live
        y = self.spectrum
        if y is None:
            return
        x = self._x(len(y))
        yy = np.maximum(y, 0.5) if self.logy.isChecked() else y
        self.curve.setData(x, yy)
        if fr is not None and fit is not None and self.show_fit.isChecked():
            lo, hi = fit.roi
            ch = np.arange(lo, hi)
            xf = self.setup.cal.energy(ch) if self.xkev.isChecked() else ch
            self.fit_curve.setData(xf, np.maximum(fit.model, 0.5) if self.logy.isChecked() else fit.model)
        else:
            self.fit_curve.setData([], [])
        self.plot.setLabel("bottom", "Energy" if self.xkev.isChecked() else "Channel",
                           "keV" if self.xkev.isChecked() else "")
        if fr is None:
            return
        single = self.engine is not None and self.engine.cfg.mode == "single"
        win_n = len(self.engine.window) if self.engine else 1
        win_txt = "Single run (cumulative)" if single else f"Window {win_n} frames, live {fr.avg_live_time:.2f} s"
        pk = ""
        if fr.peak and fr.peak.ok:
            pk = (f"<br><b>Free peak</b>: {fr.peak.centroid_kev * 1000:.1f} eV, FWHM {fr.peak.fwhm_ev:.0f} eV, "
                  f"area {fr.peak.area:.0f}")
        self.stats_lbl.setText(
            f"<b>Frame {fr.index}</b><br>Real {fr.real_time:.4f} s · Live {fr.live_time:.4f} s<br>"
            f"ICR {fr.icr:,.0f} cps · OCR {fr.ocr:,.0f} cps<br>Dead time {fr.dead_frac * 100:.1f} %<br>"
            f"Counts in frame {int(fr.spectrum.sum()):,}<br>{win_txt}<br>"
            f"Read {fr.read_ms:.1f} ms · analysis {fr.analysis_ms:.2f} ms"
            f"{'' if math.isnan(fr.board_temp_c) else f'<br>Board {fr.board_temp_c:.1f} °C'}{pk}")
        if fr.fit:
            names = list(fr.fit.lines)
            self.res_table.setRowCount(len(names))
            for i, n in enumerate(names):
                a, b = fr.fit.lines[n], fr.fit_avg.lines[n]
                for j, val in enumerate([n, f"{a.rate:,.1f}", f"{a.rate_sigma:,.1f}", f"{b.rate:,.1f}", f"{b.rate_sigma:,.1f}"]):
                    it = QtWidgets.QTableWidgetItem(val)
                    if j:
                        it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                    self.res_table.setItem(i, j, it)
        parts = []
        for c in self.setup.calibrations:
            v = fr.quantities.get(c.name)
            if not v:
                continue
            s, ss, qv, qs, st = v
            col = STATUS_COLORS.get(st, "#333")
            tgt = f"<br><span style='font-size:11px;color:#666'>target {c.target:g} ± {c.tolerance:g}</span>" \
                if c.target is not None and c.tolerance is not None else ""
            parts.append(f"<span style='font-size:13px'>{c.name}</span><br>"
                         f"<span style='font-size:26px;font-weight:bold'>{qv:.4g}</span> "
                         f"<span style='font-size:14px'>± {qs:.2g} {c.unit}</span>"
                         f"{'<br><span style=font-size:20px;font-weight:bold;color:' + col + '>' + st + '</span>' if st else ''}"
                         f"{tgt}")
        self.big.setText("<hr>".join(parts) if parts else "no calibration")

    def redraw_trend(self):
        names = [c.name for c in self.setup.calibrations]
        if fr := self.last_frame:
            names += [f"{k} cps" for k in (fr.fit.lines if fr.fit else [])]
        if [self.trend_sel.itemText(i) for i in range(self.trend_sel.count())] != names:
            cur = self.trend_sel.currentText()
            self.trend_sel.blockSignals(True)
            self.trend_sel.clear()
            self.trend_sel.addItems(names)
            if cur in names:
                self.trend_sel.setCurrentText(cur)
            self.trend_sel.blockSignals(False)
        key = self.trend_sel.currentText()
        data = list(self.trend)[-self.trend_len.value():]
        if not data or not key:
            self.t_frame.setData([], [])
            self.t_avg.setData([], [])
            self.r_icr.setData([], [])
            return
        t0 = data[0][0]
        t = np.array([d[0] - t0 for d in data])
        if key.endswith(" cps"):
            el = key[:-4]
            yf = np.array([d[4].get(el, (np.nan, np.nan))[0] for d in data])
            ya = np.array([d[4].get(el, (np.nan, np.nan))[1] for d in data])
            unit, cal = "cps", None
        else:
            yf = np.array([d[2].get(key, (np.nan,) * 5)[2] for d in data])
            ya = np.array([d[3].get(key, (np.nan,) * 5)[2] for d in data])
            cal = next((c for c in self.setup.calibrations if c.name == key), None)
            unit = cal.unit if cal else ""
        self.t_frame.setData(t, yf)
        self.t_avg.setData(t, ya)
        self.tplot.setLabel("left", f"{key} ({unit})" if unit else key)
        self.r_icr.setData(t, np.array([d[1] for d in data]))
        show = cal is not None and cal.target is not None
        self.t_target.setVisible(show)
        if show:
            self.t_target.setValue(cal.target)
        for ln, sgn in ((self.t_lo, -1), (self.t_hi, 1)):
            vis = show and cal.tolerance is not None
            ln.setVisible(vis)
            if vis:
                ln.setValue(cal.target + sgn * cal.tolerance)

    def _update_markers(self):
        for m in self.markers:
            self.plot.removeItem(m)
        self.markers = []
        k = 0
        for el in self.setup.fit.elements:
            for name, e, rel in LINES[el]:
                if rel < 0.05:
                    continue
                x = e if self.xkev.isChecked() else float(self.setup.cal.channel(e))
                pos = (0.95, 0.88, 0.81)[k % 3]
                k += 1
                ln = pg.InfiniteLine(x, angle=90, pen=pg.mkPen((150, 150, 150), style=Qt.DashLine),
                                     label=f"{el} {name}", labelOpts={"position": pos, "color": (90, 90, 90)})
                self.plot.addItem(ln)
                self.markers.append(ln)
        lo, hi = self.setup.fit.roi_kev
        if not self.xkev.isChecked():
            lo, hi = float(self.setup.cal.channel(lo)), float(self.setup.cal.channel(hi))
        self.roi.blockSignals(True)
        self.roi.setRegion((lo, hi))
        self.roi.blockSignals(False)

    def _zoom_roi(self):
        lo, hi = self.roi.getRegion()
        pad = 0.15 * (hi - lo)
        self.plot.setXRange(lo - pad, hi + pad)
        self.plot.setAutoVisible(y=True)          # y follows the data inside the visible x range
        self.plot.enableAutoRange(axis="y")

    def _roi_moved(self):
        lo, hi = self.roi.getRegion()
        if not self.xkev.isChecked():
            lo, hi = float(self.setup.cal.energy(lo)), float(self.setup.cal.energy(hi))
        self.roi_lo.setValue(lo)
        self.roi_hi.setValue(hi)
        self.apply_analysis(quiet=True)

    # ------------------------------------------------------------------ analysis tab
    def _refresh_analysis_widgets(self):
        c, f = self.setup.cal, self.setup.fit
        for w, v in ((self.cal_off, c.offset_kev), (self.cal_gain, c.gain_kev), (self.cal_noise, c.noise_ev),
                     (self.roi_lo, f.roi_kev[0]), (self.roi_hi, f.roi_kev[1])):
            w.blockSignals(True)
            w.setValue(v)
            w.blockSignals(False)
        self.bg_order.setCurrentIndex(f.bg_order + 1)
        for i in range(self.el_list.count()):
            it = self.el_list.item(i)
            it.setCheckState(Qt.Checked if it.data(Qt.UserRole) in f.elements else Qt.Unchecked)
        self.c_el.clear()
        self.c_el.addItems(f.elements)
        self.c_norm.clear()
        self.c_norm.addItems([""] + f.elements)
        self.cal_pick.blockSignals(True)
        cur = self.cal_pick.currentIndex()
        self.cal_pick.clear()
        self.cal_pick.addItems([c.name for c in self.setup.calibrations])
        self.cal_pick.setCurrentIndex(min(max(cur, 0), self.cal_pick.count() - 1))
        self.cal_pick.blockSignals(False)
        self._show_calibration()
        self._update_markers()

    def apply_analysis(self, quiet=False):
        els = [self.el_list.item(i).data(Qt.UserRole) for i in range(self.el_list.count())
               if self.el_list.item(i).checkState() == Qt.Checked]
        cal = EnergyCal(self.cal_off.value(), self.cal_gain.value(), 0.0, self.cal_noise.value())
        fit = LineFitConfig(els, (self.roi_lo.value(), self.roi_hi.value()), self.bg_order.currentIndex() - 1,
                            self.setup.fit.energy_shift_kev)
        nb = len(self.spectrum) if self.spectrum is not None else (self.dev.mca_format()[0] if self.dev else 4096)
        try:
            if els:
                LineFit(cal, fit, nb)
        except Exception as e:
            self.msg(f"analysis settings rejected: {e}", error=True)
            return
        self.setup.cal, self.setup.fit = cal, fit
        if self.engine:
            self.engine.cfg.peak_roi_kev = (self.pk_lo.value(), self.pk_hi.value()) if self.peak_enable.isChecked() else None
            self.engine.update_setup(self.setup)
        self._refresh_analysis_widgets()
        self.reanalyse_static()
        if not quiet:
            self.msg(f"analysis: {', '.join(els) or 'no lines'} in {fit.roi_kev[0]:.2f}–{fit.roi_kev[1]:.2f} keV")

    def reanalyse_static(self):
        """When not acquiring (e.g. a loaded spectrum), refit the displayed spectrum."""
        if (self.engine and self.engine.running) or self.spectrum is None or not self.setup.fit.elements:
            self.redraw() if self.spectrum is not None else None
            return
        from .acquisition import Analyzer
        fr = self.last_frame
        live = self.spectrum_live if math.isfinite(self.spectrum_live) else (fr.live_time if fr else 1.0)
        an = Analyzer(self.setup, len(self.spectrum))
        fit, q = an.run(self.spectrum, live)
        new = Frame(fr.index if fr else 0, time.time(), self.spectrum, fr.real_time if fr else live, live,
                    fr.input_counts if fr else 0, fr.output_counts if fr else 0, cumulative=self.spectrum,
                    fit=fit, fit_avg=fit, quantities=q, quantities_frame=q, avg_live_time=live)
        if self.peak_enable.isChecked():
            new.peak = fit_peak(self.spectrum, self.setup.cal, (self.pk_lo.value(), self.pk_hi.value()))
        self.last_frame = new
        self.show_what.setCurrentIndex(1)
        self.redraw()

    def _analysis_spectrum(self):
        if self.engine and self.engine.cumulative is not None:
            return self.engine.cumulative
        return self.spectrum

    def cal_from_device(self):
        if not self.need_dev():
            return
        s = self.guard(self.dev.get_settings)
        if s:
            c = EnergyCal.from_device(s["energy_gain_raw"], s["energy_offset_bins"], self.cal_noise.value())
            self.cal_off.setValue(c.offset_kev)
            self.cal_gain.setValue(c.gain_kev)
            self.apply_analysis()

    def autotune(self):
        y = self._analysis_spectrum()
        if y is None:
            self.msg("no spectrum yet", error=True)
            return
        if y.sum() < 20000:
            self.msg(f"only {int(y.sum())} counts; collect more (≥ 20000) for auto-tune", error=True)
        lf = self.guard(LineFit, self.setup.cal, self.setup.fit, len(y))
        if lf is None:
            return
        res = self.guard(lf.autotune, y)
        if res:
            shift, noise = res
            self.setup.fit.energy_shift_kev = shift
            self.cal_noise.setValue(noise)
            self.apply_analysis()
            self.msg(f"auto-tune: line shift {shift * 1000:+.1f} eV, noise FWHM {noise:.0f} eV "
                     f"(FWHM at Si Kα {self.setup.cal.fwhm_kev(1.74) * 1000:.0f} eV)")

    def two_point_cal(self):
        y = self._analysis_spectrum()
        if y is None:
            self.msg("no spectrum yet", error=True)
            return
        cal = self.setup.cal
        chs = []
        for e in (self.tp_e1.value(), self.tp_e2.value()):
            w = max(3 * float(cal.fwhm_kev(e)), 0.15)
            r = fit_peak(y, cal, (e - w / 2, e + w / 2))
            if not r.ok:
                self.msg(f"peak near {e:.3f} keV not found", error=True)
                return
            chs.append(float(cal.channel(r.centroid_kev)))
        new = EnergyCal.two_point(chs[0], self.tp_e1.value(), chs[1], self.tp_e2.value(), cal.noise_ev)
        self.cal_off.setValue(new.offset_kev)
        self.cal_gain.setValue(new.gain_kev)
        self.setup.fit.energy_shift_kev = 0.0
        self.apply_analysis()
        self.msg(f"two-point calibration: ch {chs[0]:.2f} → {self.tp_e1.value()} keV, ch {chs[1]:.2f} → "
                 f"{self.tp_e2.value()} keV; gain {new.gain_kev * 1000:.4f} eV/ch")

    # calibration editor
    def _cur_cal(self) -> Calibration | None:
        i = self.cal_pick.currentIndex()
        return self.setup.calibrations[i] if 0 <= i < len(self.setup.calibrations) else None

    def _show_calibration(self):
        c = self._cur_cal()
        if not c:
            return
        self.c_name.setText(c.name)
        self.c_unit.setText(c.unit)
        self.c_el.setCurrentText(c.element)
        self.c_norm.setCurrentText(c.normalize_by)
        self.c_model.setCurrentText(c.model)
        self.c_coeffs.setText(", ".join(f"{v:.6g}" for v in c.coeffs))
        self.c_target.setText("" if c.target is None else f"{c.target:g}")
        self.c_tol.setText("" if c.tolerance is None else f"{c.tolerance:g}")
        self.pts.setRowCount(0)
        for s, k in c.points:
            r = self.pts.rowCount()
            self.pts.insertRow(r)
            self.pts.setItem(r, 0, QtWidgets.QTableWidgetItem(f"{s:.6g}"))
            self.pts.setItem(r, 1, QtWidgets.QTableWidgetItem(f"{k:.6g}"))
        self._plot_calibration(c)

    def _plot_calibration(self, c: Calibration):
        if c.points:
            xs, ys = zip(*c.points)
            self.cal_pts_item.setData(xs, ys)
            lo, hi = min(xs), max(xs)
        else:
            self.cal_pts_item.setData([], [])
            lo, hi = 0, 1
        span = hi - lo or abs(hi) or 1
        xx = np.linspace(lo - 0.1 * span, hi + 0.1 * span, 100)
        try:
            self.cal_fn_item.setData(xx, [c.evaluate(v) for v in xx])
        except Exception:
            self.cal_fn_item.setData([], [])
        self.calplot.setLabel("bottom", "signal (cps or ratio)")
        self.calplot.setLabel("left", f"{c.name} ({c.unit})" if c.unit else c.name)

    def _cal_from_form(self) -> Calibration:
        def num(t):
            t = t.strip()
            return float(t) if t else None
        pts = []
        for r in range(self.pts.rowCount()):
            a, b = self.pts.item(r, 0), self.pts.item(r, 1)
            if a and b and a.text().strip() and b.text().strip():
                pts.append((float(a.text()), float(b.text())))
        co = [float(v) for v in self.c_coeffs.text().replace(";", ",").split(",") if v.strip()]
        return Calibration(self.c_name.text().strip() or "Q", self.c_unit.text(), self.c_el.currentText(),
                           self.c_norm.currentText(), self.c_model.currentText(), co, pts,
                           num(self.c_target.text()), num(self.c_tol.text()))

    def store_calibration(self):
        try:
            c = self._cal_from_form()
            c.evaluate(1.0)
        except Exception as e:
            self.msg(f"calibration not valid: {e}", error=True)
            return
        i = self.cal_pick.currentIndex()
        if 0 <= i < len(self.setup.calibrations):
            self.setup.calibrations[i] = c
        else:
            self.setup.calibrations.append(c)
        if self.engine:
            self.engine.update_setup(self.setup)
        self._refresh_analysis_widgets()
        self.reanalyse_static()
        self.msg(f"calibration '{c.name}' applied")

    def new_calibration(self):
        el = self.setup.fit.elements[0] if self.setup.fit.elements else "Si"
        self.setup.calibrations.append(Calibration(f"{el} #{len(self.setup.calibrations) + 1}", "", el))
        self._refresh_analysis_widgets()
        self.cal_pick.setCurrentIndex(len(self.setup.calibrations) - 1)

    def delete_calibration(self):
        i = self.cal_pick.currentIndex()
        if 0 <= i < len(self.setup.calibrations):
            del self.setup.calibrations[i]
            if self.engine:
                self.engine.update_setup(self.setup)
            self._refresh_analysis_widgets()

    def add_ref_point(self):
        fr = self.last_frame
        if fr is None or fr.fit_avg is None:
            self.msg("no fitted spectrum yet", error=True)
            return
        try:
            known = float(self.known.text())
        except ValueError:
            self.msg("enter the known value first", error=True)
            return
        c = self._cal_from_form()
        s, ss = c.signal(fr.fit_avg.lines)
        r = self.pts.rowCount()
        self.pts.insertRow(r)
        self.pts.setItem(r, 0, QtWidgets.QTableWidgetItem(f"{s:.6g}"))
        self.pts.setItem(r, 1, QtWidgets.QTableWidgetItem(f"{known:.6g}"))
        self.msg(f"reference point: signal {s:.5g} ± {ss:.2g} ↔ {known:g} (window live {fr.avg_live_time:.2f} s)")
        self._plot_calibration(self._cal_from_form())

    def fit_calibration(self):
        c = self._cal_from_form()
        if c.model == "table":
            self.msg("table model interpolates the points directly; nothing to fit")
        else:
            if self.guard(c.fit_from_points) is None:
                return
            self.c_coeffs.setText(", ".join(f"{v:.6g}" for v in c.coeffs))
            self.msg(f"fitted {c.model}: {self.c_coeffs.text()}")
        self._plot_calibration(c)

    # ------------------------------------------------------------------ settings tab
    def read_settings(self):
        if not self.need_dev():
            return
        s = self.guard(self.dev.get_settings)
        if not s:
            return
        for k, v in s.items():
            w = self.set_widgets[k]
            w.blockSignals(True)
            if isinstance(w, QtWidgets.QCheckBox):
                w.setChecked(bool(v))
            elif isinstance(w, QtWidgets.QComboBox):
                w.setCurrentIndex(int(v))
            elif isinstance(w, QtWidgets.QSpinBox):
                w.setValue(int(v))
            else:
                w.setValue(float(v))
            w.blockSignals(False)
        self.msg("settings read from DPP3")

    def _settings_from_widgets(self):
        out = {}
        for k, w in self.set_widgets.items():
            if isinstance(w, QtWidgets.QCheckBox):
                out[k] = int(w.isChecked())
            elif isinstance(w, QtWidgets.QComboBox):
                out[k] = w.currentIndex()
            else:
                out[k] = w.value()
        return out

    def write_settings(self):
        if not self.need_dev():
            return
        if self.engine and self.engine.running:
            self.msg("stop acquisition before writing settings", error=True)
            return
        vals = self._settings_from_widgets()
        errs = []
        for k, v in vals.items():
            try:
                self.dev.set_setting(k, v)
            except Exception as e:
                errs.append(f"{k}: {e}")
        for e in errs:
            self.msg(e, error=True)
        self.read_settings()
        self.msg(f"settings written ({len(vals) - len(errs)} ok, {len(errs)} rejected)")

    def save_slot(self):
        if self.need_dev() and self.guard(self.dev.save_param_set, self.slot.currentIndex()) is None:
            self.msg(f"working parameter set saved to slot {self.slot.currentIndex()}")

    def load_slot(self):
        if self.need_dev() and self.guard(self.dev.load_param_set, self.slot.currentIndex()) is None:
            self.read_settings()

    def export_settings(self):
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export DPP settings", "dpp3_settings.json", "JSON (*.json)")
        if p:
            save_json(p, self._settings_from_widgets())

    # ------------------------------------------------------------------ scope / diag
    def get_scope(self):
        if not self.need_dev():
            return
        QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            r = self.guard(self.dev.scope, self.sc_src.currentIndex(), self.sc_trig.currentIndex(),
                           self.sc_tval.value(), self.sc_int.value(), self.sc_to.currentIndex(),
                           self.sc_signed.isChecked())
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        if r:
            self.scurve.setData(*r)
            self.splot.setLabel("left", self.sc_src.currentText())

    def raw_cmd(self, write):
        if not self.need_dev():
            return
        pid = self.raw_id.value()
        if write:
            r = self.guard(self.dev.write, pid, self.raw_val.value())
        else:
            r = self.guard(self.dev.read, pid)
        if r is not None:
            self.msg(f"param {pid} {'write' if write else 'read'} -> {r} (0x{r:04X})")

    def read_all(self):
        if not self.need_dev():
            return
        r = self.guard(self.dev.read_all_raw)
        if r:
            names = {p.value: p.name for p in pr.P}
            lines = [f"{i:3d} {names.get(i, ''):24s} {d:6d}  0x{d:04X}" for i, (s, d) in r.items() if i in names]
            self.msg("all parameters:\n" + "\n".join(lines))

    def show_eth(self):
        if self.need_dev():
            r = self.guard(self.dev.ethernet_config)
            if r:
                self.msg(f"ethernet: {r}")

    def show_temp(self):
        if self.need_dev():
            r = self.guard(self.dev.info)
            if r:
                self.msg(f"board {r.board_temp_c:.2f} °C, MCU status {r.mcu_status} ({r.mcu_flags})")

    def mcu_send(self):
        if not self.need_dev():
            return
        try:
            data = bytes.fromhex(self.mcu_hex.text())
        except ValueError:
            self.msg("datagram must be hex bytes, e.g. 'AA 01 00 03'", error=True)
            return
        r = self.guard(self.dev.mcu_passthrough, data, self.mcu_len.value())
        if r is not None:
            self.msg(f"MCU reply: {r.hex(' ')}")

    # ------------------------------------------------------------------ files / config
    def open_spectrum(self):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open spectrum", "", "MCA (*.mca);;All (*)")
        if not p:
            return
        y, meta = self.guard(load_mca, p) or (None, None)
        if y is None:
            return
        live = float(meta.get("LIVE_TIME", 1) or 1)
        real = float(meta.get("REAL_TIME", live) or live)
        self.last_frame = Frame(0, time.time(), y, real, live, 0, 0, cumulative=y)
        self.spectrum, self.spectrum_live = y, live
        self.reanalyse_static()
        self.msg(f"opened {p} ({len(y)} ch, {int(y.sum())} counts, live {live:g} s)")

    def save_spectrum(self):
        if self.spectrum is None:
            self.msg("nothing to save", error=True)
            return
        p, filt = QtWidgets.QFileDialog.getSaveFileName(self, "Save spectrum", "spectrum.mca",
                                                        "MCA (*.mca);;CSV (*.csv)")
        if not p:
            return
        if p.lower().endswith(".csv"):
            save_csv_spectrum(p, self.spectrum, self.setup.cal)
        else:
            extra = self._settings_from_widgets() if self.dev else None
            live = self.spectrum_live if math.isfinite(self.spectrum_live) else 0.0
            save_mca(p, self.spectrum, live, live, self.setup.cal, extra)
        self.msg(f"saved {p}")

    def config_dict(self):
        return {"connection": {"host": self.host.text(), "port": self.port.value(),
                               "protocol": self.proto.currentText(), "simulator": self.use_sim.isChecked()},
                "acquisition": {"frame_s": self.frame_s.value(), "mode": self.mode.currentIndex(),
                                "average": self.avg_n.value(), "live_source": self.live_src.currentIndex(),
                                "stop_type": self.stop_type.currentIndex(), "stop_value": self.stop_val.value()},
                "logging": {"enable": self.log_enable.isChecked(), "dir": self.log_dir.text(),
                            "save_every": self.save_every.value()},
                "peak": {"enable": self.peak_enable.isChecked(), "roi": [self.pk_lo.value(), self.pk_hi.value()]},
                "analysis": self.setup.to_dict()}

    def save_config(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        save_json(path, self.config_dict())
        if path != CONFIG_PATH:
            self.msg(f"configuration saved to {path}")

    def load_config(self, path, quiet=False):
        if not os.path.exists(path):
            return
        try:
            with open(path, encoding="utf-8") as f:
                d = json.load(f)
            c = d.get("connection", {})
            self.host.setText(c.get("host", self.host.text()))
            self.port.setValue(c.get("port", self.port.value()))
            self.proto.setCurrentText(c.get("protocol", "TCP"))
            self.use_sim.setChecked(c.get("simulator", False))
            a = d.get("acquisition", {})
            self.mode.setCurrentIndex(a.get("mode", 0))
            self.frame_s.setValue(a.get("frame_s", 0.1))
            self.avg_n.setValue(a.get("average", 10))
            self.live_src.setCurrentIndex(a.get("live_source", 0))
            self.stop_type.setCurrentIndex(a.get("stop_type", 2))
            self.stop_val.setValue(a.get("stop_value", 10))
            lg = d.get("logging", {})
            self.log_enable.setChecked(lg.get("enable", False))
            self.log_dir.setText(lg.get("dir", self.log_dir.text()))
            self.save_every.setValue(lg.get("save_every", 0))
            pk = d.get("peak", {})
            self.peak_enable.setChecked(pk.get("enable", False))
            if "roi" in pk:
                self.pk_lo.setValue(pk["roi"][0])
                self.pk_hi.setValue(pk["roi"][1])
            if "analysis" in d:
                self.setup = AnalysisSetup.from_dict(d["analysis"])
            self._refresh_analysis_widgets()
            if not quiet:
                self.msg(f"configuration loaded from {path}")
        except Exception as e:
            self.msg(f"could not load configuration {path}: {e}", error=True)

    def closeEvent(self, ev):
        self.stop_acq()
        try:
            self.save_config(CONFIG_PATH)
        except Exception:
            pass
        if self.dev:
            self.dev.close()
        if self.sim_server:
            self.sim_server.shutdown()
        ev.accept()


def main():
    app = QtWidgets.QApplication(sys.argv)
    app.setApplicationName(APP)
    w = MainWindow()
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
