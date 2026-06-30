"""
Main Window — ABC Noise Suppressor Real-Time

Diadaptasi dari DTLN Real-Time. Perbedaan utama:
- InferenceWorker (OpenVINO) → ABCProcessor (Hybrid ABC saja)
- Metrics tambahan: J_final, Ps_mean, n_iter (dari ABC)
- Tab ke-3: Convergence J per frame
"""

import os
import sys
from datetime import datetime
import numpy as np
import soundfile as sf
import sounddevice as sd
import pyqtgraph as pg
from collections import deque

try:
    import darkdetect
    HAS_DARKDETECT = True
except ImportError:
    HAS_DARKDETECT = False

from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout,
    QHBoxLayout, QPushButton, QComboBox, QLabel,
    QGroupBox, QTabWidget,
)
from PyQt6.QtCore import QTimer, Qt

from ..core import ABCProcessor, AudioProcessor
from ..utils import AnalyticsManager
from ..config import (
    WINDOW_TITLE, WINDOW_GEOMETRY, UPDATE_INTERVAL_MS,
    LATENCY_BUFFER_SIZE, JITTER_BUFFER_SIZE,
    SPECTROGRAM_BINS, SPECTROGRAM_LENGTH, CONVERGENCE_BUFFER_SIZE,
    DEFAULT_THEME, SAMPLE_RATE, BLOCK_SHIFT, RESULTS_BASE_DIR, RECORD_SECS,
)

class MainWindow(QMainWindow):
    """Main application window — ABC Noise Suppressor."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle(WINDOW_TITLE)
        self.setGeometry(*WINDOW_GEOMETRY)

        self.analytics      = AnalyticsManager()
        self.processor_up   = None   # mic → VB cable (upstream)
        self.processor_down = None   # VB cable → speaker (downstream)
        self.worker_up        = None
        self.worker_down      = None
        self.is_processing_up = False
        self.is_processing_dn = False

        self.is_dark_mode = self._detect_system_theme()

        # Data buffers — upstream (↑)
        self.latency_buffer     = deque(maxlen=LATENCY_BUFFER_SIZE)
        self.jitter_buffer      = deque(maxlen=JITTER_BUFFER_SIZE)
        self.convergence_buffer = deque(maxlen=CONVERGENCE_BUFFER_SIZE)
        # Data buffers — downstream (↓)
        self.latency_buffer_dn     = deque(maxlen=LATENCY_BUFFER_SIZE)
        self.jitter_buffer_dn      = deque(maxlen=JITTER_BUFFER_SIZE)
        self.convergence_buffer_dn = deque(maxlen=CONVERGENCE_BUFFER_SIZE)
        self._prev_latency_dn      = 0.0
        # Status teks per arah
        self._status_up   = ""
        self._status_down = ""

        # Debug recording state
        self._recording      = False
        self._rec_in: list   = []
        self._rec_out: list  = []
        self._rec_max_frames = int(RECORD_SECS * SAMPLE_RATE / BLOCK_SHIFT)

        self._setup_ui()
        self._setup_graphs()
        self._apply_theme()

    # ── UI Setup ─────────────────────────────────────────────────────────────

    def _setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(15, 15, 15, 15)
        layout.setSpacing(12)

        # ── Control Panel ─────────────────────────────────────────────────────
        ctrl_grp = QGroupBox("CONTROL PANEL")
        ctrl_grp.setMaximumHeight(210)
        ctrl_layout = QVBoxLayout()
        ctrl_layout.setSpacing(6)

        # ── Row 1 (Upstream ↑): Mic → VB Cable ───────────────────────────────
        row1 = QHBoxLayout()
        row1.setSpacing(15)

        lbl_up = QLabel("↑")
        lbl_up.setFixedWidth(16)
        lbl_up.setFixedHeight(36)
        row1.addWidget(lbl_up, 0, Qt.AlignmentFlag.AlignVCenter)

        for label_text, attr, min_w in [
            ("Mic",       'combo_in',  220),
            ("VB Output", 'combo_out', 220),
        ]:
            lbl = QLabel(label_text)
            lbl.setFixedWidth(75)
            lbl.setFixedHeight(36)
            row1.addWidget(lbl, 0, Qt.AlignmentFlag.AlignVCenter)
            combo = QComboBox()
            combo.setMinimumWidth(min_w)
            combo.setFixedHeight(36)
            setattr(self, attr, combo)
            row1.addWidget(combo, 1, Qt.AlignmentFlag.AlignVCenter)

        self.btn_start_up = QPushButton("START ↑")
        self.btn_start_up.setCheckable(True)
        self.btn_start_up.clicked.connect(self.toggle_up)
        self.btn_start_up.setFixedSize(120, 36)
        row1.addWidget(self.btn_start_up, 0, Qt.AlignmentFlag.AlignVCenter)

        ctrl_layout.addLayout(row1)
        ctrl_layout.addSpacing(4)

        # ── Row 2 (Downstream ↓): VB Cable → Speaker ─────────────────────────
        row2 = QHBoxLayout()
        row2.setSpacing(15)

        lbl_down = QLabel("↓")
        lbl_down.setFixedWidth(16)
        lbl_down.setFixedHeight(36)
        row2.addWidget(lbl_down, 0, Qt.AlignmentFlag.AlignVCenter)

        for label_text, attr, min_w in [
            ("VB Input",  'combo_in_down',  220),
            ("Speaker",   'combo_out_down', 220),
        ]:
            lbl = QLabel(label_text)
            lbl.setFixedWidth(75)
            lbl.setFixedHeight(36)
            row2.addWidget(lbl, 0, Qt.AlignmentFlag.AlignVCenter)
            combo = QComboBox()
            combo.setMinimumWidth(min_w)
            combo.setFixedHeight(36)
            setattr(self, attr, combo)
            row2.addWidget(combo, 1, Qt.AlignmentFlag.AlignVCenter)

        self.btn_start_dn = QPushButton("START ↓")
        self.btn_start_dn.setCheckable(True)
        self.btn_start_dn.clicked.connect(self.toggle_down)
        self.btn_start_dn.setFixedSize(120, 36)
        row2.addWidget(self.btn_start_dn, 0, Qt.AlignmentFlag.AlignVCenter)

        ctrl_layout.addLayout(row2)
        ctrl_layout.addSpacing(10)

        # ── Row 3: Status bar + theme toggle ──────────────────────────────────
        row3 = QHBoxLayout()
        row3.setSpacing(15)

        self.btn_theme = QPushButton("DARK" if self.is_dark_mode else "LIGHT")
        self.btn_theme.setFixedSize(55, 40)
        self.btn_theme.setStyleSheet("font-size: 9pt; padding: 0px; font-weight: 600;")
        self.btn_theme.clicked.connect(self.toggle_theme)
        row3.addWidget(self.btn_theme, 0, Qt.AlignmentFlag.AlignVCenter)

        self.btn_rec = QPushButton(f"REC {RECORD_SECS}s")
        self.btn_rec.setCheckable(True)
        self.btn_rec.setFixedSize(65, 40)
        self.btn_rec.setStyleSheet("font-size: 9pt; padding: 0px; font-weight: 600;")
        self.btn_rec.clicked.connect(self.toggle_record)
        row3.addWidget(self.btn_rec, 0, Qt.AlignmentFlag.AlignVCenter)

        self.lbl_status = QLabel("Ready")
        self.lbl_status.setMinimumWidth(400)
        self.lbl_status.setFixedHeight(40)
        self.lbl_status.setAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
        self.lbl_status.setObjectName("statusLabel")
        row3.addWidget(self.lbl_status, 2, Qt.AlignmentFlag.AlignVCenter)

        self.lbl_stats = QLabel("Latency: 0.00 ms  |  Jitter: 0.00 ms")
        self.lbl_stats.setMinimumWidth(350)
        self.lbl_stats.setFixedHeight(40)
        self.lbl_stats.setAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
        self.lbl_stats.setObjectName("statsLabel")
        row3.addWidget(self.lbl_stats, 1, Qt.AlignmentFlag.AlignVCenter)

        ctrl_layout.addLayout(row3)
        ctrl_grp.setLayout(ctrl_layout)

        # ── Tabs ──────────────────────────────────────────────────────────────
        tabs = QTabWidget()

        # Tab 1: Signal Analysis
        tab_sig = QWidget()
        sig_layout = QVBoxLayout(tab_sig)
        sig_layout.setContentsMargins(0, 0, 0, 0)
        self.gl_signal = pg.GraphicsLayoutWidget()
        self.gl_signal.setBackground('#0a0a0a')
        sig_layout.addWidget(self.gl_signal)
        tabs.addTab(tab_sig, "SIGNAL ANALYSIS")

        # Tab 2: Performance
        tab_perf = QWidget()
        perf_layout = QVBoxLayout(tab_perf)
        perf_layout.setContentsMargins(0, 0, 0, 0)
        self.gl_metric = pg.GraphicsLayoutWidget()
        self.gl_metric.setBackground('#0a0a0a')
        perf_layout.addWidget(self.gl_metric)
        tabs.addTab(tab_perf, "PERFORMANCE")

        # Tab 3: ABC Convergence
        tab_abc = QWidget()
        abc_layout = QVBoxLayout(tab_abc)
        abc_layout.setContentsMargins(0, 0, 0, 0)
        self.gl_abc = pg.GraphicsLayoutWidget()
        self.gl_abc.setBackground('#0a0a0a')
        abc_layout.addWidget(self.gl_abc)
        tabs.addTab(tab_abc, "ABC CONVERGENCE")

        layout.addWidget(ctrl_grp)
        layout.addWidget(tabs, 1)

        self._refresh_devices()

    def _setup_graphs(self):
        """Setup semua grafik visualisasi."""
        self.spec_bins = SPECTROGRAM_BINS
        self.spec_len  = SPECTROGRAM_LENGTH
        cmap = pg.colormap.get('inferno')
        lut  = cmap.getLookupTable()

        def _wave_plot(row, col, title, color):
            p = self.gl_signal.addPlot(row=row, col=col, title=title)
            p.setYRange(-1, 1)
            p.showGrid(x=True, y=True, alpha=0.2)
            p.setLabel('left', 'Amplitude', color='#cccccc')
            p.setLabel('bottom', 'Samples', color='#cccccc')
            p.setMouseEnabled(x=False, y=False)
            p.hideButtons()
            return p.plot(pen=pg.mkPen(color, width=1.5))

        def _spec_plot(row, col, title):
            p = self.gl_signal.addPlot(row=row, col=col, title=title)
            p.setLabel('bottom', 'Time', color='#cccccc')
            p.setLabel('left', 'Frequency', color='#cccccc')
            p.setMouseEnabled(x=False, y=False)
            p.hideButtons()
            img = pg.ImageItem()
            img.setLookupTable(lut)
            p.addItem(img)
            return img

        # ── Signal Tab: Upstream (↑ Mic → VB Cable) ──────────────────────────
        # Row 0 — upstream waveforms
        self.curve_in  = _wave_plot(0, 0, "↑ MIC WAVEFORM",    '#00d4ff')
        self.curve_out = _wave_plot(0, 1, "↑ OUTPUT WAVEFORM",  '#00ff88')

        # Row 1 — upstream spectrograms
        self.gl_signal.nextRow()
        self.img_in  = _spec_plot(1, 0, "↑ INPUT SPECTROGRAM")
        self.img_out = _spec_plot(1, 1, "↑ OUTPUT SPECTROGRAM")

        self.buf_spec_in  = np.zeros((self.spec_bins, self.spec_len))
        self.buf_spec_out = np.zeros((self.spec_bins, self.spec_len))

        # ── Signal Tab: Downstream (↓ VB Cable → Speaker) ────────────────────
        # Row 2 — downstream waveforms
        self.gl_signal.nextRow()
        self.curve_in_dn  = _wave_plot(2, 0, "↓ VB SOURCE WAVEFORM",    '#ff9500')
        self.curve_out_dn = _wave_plot(2, 1, "↓ SPEAKER OUTPUT WAVEFORM", '#ff44aa')

        # Row 3 — downstream spectrograms
        self.gl_signal.nextRow()
        self.img_in_dn  = _spec_plot(3, 0, "↓ SOURCE SPECTROGRAM")
        self.img_out_dn = _spec_plot(3, 1, "↓ SPEAKER SPECTROGRAM")

        self.buf_spec_in_dn  = np.zeros((self.spec_bins, self.spec_len))
        self.buf_spec_out_dn = np.zeros((self.spec_bins, self.spec_len))
        self.latest_in_dn    = np.zeros(512, dtype=np.float32)
        self.latest_out_dn   = np.zeros(512, dtype=np.float32)

        # ── Performance Tab ──────────────────────────────────────────────────
        def _perf_plot(gl, row, col, title, y_label, color):
            p = gl.addPlot(row=row, col=col, title=title)
            p.setLabel('left', y_label, color='#cccccc')
            p.setLabel('bottom', 'Frame', color='#cccccc')
            p.showGrid(x=True, y=True, alpha=0.2)
            p.setMouseEnabled(x=False, y=False)
            p.hideButtons()
            r, g, b = int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16)
            return p.plot(pen=pg.mkPen(color, width=2), fillLevel=0,
                          brush=(r, g, b, 80))

        # Row 0: Latency ↑ | ↓
        self.curve_lat    = _perf_plot(self.gl_metric, 0, 0, "↑ INFERENCE LATENCY", "Latency (ms)", '#ff9500')
        self.curve_lat_dn = _perf_plot(self.gl_metric, 0, 1, "↓ INFERENCE LATENCY", "Latency (ms)", '#ff9500')

        # Row 1: Jitter ↑ | ↓
        self.gl_metric.nextRow()
        self.curve_jit    = _perf_plot(self.gl_metric, 1, 0, "↑ PROCESSING JITTER", "Jitter (ms)", '#ff00ff')
        self.curve_jit_dn = _perf_plot(self.gl_metric, 1, 1, "↓ PROCESSING JITTER", "Jitter (ms)", '#ff00ff')

        # ── ABC Convergence Tab ───────────────────────────────────────────────
        def _abc_plot(gl, row, col, title, y_label, y_range=None):
            p = gl.addPlot(row=row, col=col, title=title)
            p.setLabel('left', y_label, color='#cccccc')
            p.setLabel('bottom', 'Frame', color='#cccccc')
            if y_range:
                p.setYRange(*y_range)
            p.showGrid(x=True, y=True, alpha=0.2)
            p.setMouseEnabled(x=False, y=False)
            p.hideButtons()
            return p

        # Row 0: J(g) ↑ | ↓
        p_J_up = _abc_plot(self.gl_abc, 0, 0, "↑ OBJECTIVE J(g)", "J(g)")
        self.curve_J = p_J_up.plot(
            pen=pg.mkPen('#ffdd00', width=2), fillLevel=0, brush=(255, 221, 0, 80))
        p_J_dn = _abc_plot(self.gl_abc, 0, 1, "↓ OBJECTIVE J(g)", "J(g)")
        self.curve_J_dn = p_J_dn.plot(
            pen=pg.mkPen('#ffdd00', width=2), fillLevel=0, brush=(255, 221, 0, 80))

        # Row 1: P_s ↑ | ↓
        self.gl_abc.nextRow()
        _thr = pg.mkPen('#ff4444', width=1, style=Qt.PenStyle.DashLine)
        p_ps_up = _abc_plot(self.gl_abc, 1, 0, "↑ SPEECH PROBABILITY P_s", "P_s", (0, 1))
        self.curve_ps = p_ps_up.plot(pen=pg.mkPen('#00ffcc', width=2))
        p_ps_up.addItem(pg.InfiniteLine(pos=0.5, angle=0, pen=_thr))
        p_ps_dn = _abc_plot(self.gl_abc, 1, 1, "↓ SPEECH PROBABILITY P_s", "P_s", (0, 1))
        self.curve_ps_dn = p_ps_dn.plot(pen=pg.mkPen('#00ffcc', width=2))
        p_ps_dn.addItem(pg.InfiniteLine(pos=0.5, angle=0, pen=_thr))

        self._ps_buffer    = deque(maxlen=CONVERGENCE_BUFFER_SIZE)
        self._ps_buffer_dn = deque(maxlen=CONVERGENCE_BUFFER_SIZE)

    # ── Theme ─────────────────────────────────────────────────────────────────

    def _detect_system_theme(self) -> bool:
        if DEFAULT_THEME == 'dark':
            return True
        if DEFAULT_THEME == 'light':
            return False
        if HAS_DARKDETECT:
            return darkdetect.isDark()
        return True

    def toggle_theme(self):
        self.is_dark_mode = not self.is_dark_mode
        self.btn_theme.setText("DARK" if self.is_dark_mode else "LIGHT")
        self._apply_theme()

    def _apply_theme(self):
        if self.is_dark_mode:
            bg_main          = '#0a0a0a'
            bg_panel         = '#1a1a1a'
            bg_input         = '#1a1a1a'
            bg_hover         = '#1f1f1f'
            bg_button        = '#2a2a2a'
            bg_button_hover  = '#353535'
            bg_button_checked = '#444444'
            border_color     = '#333333'
            text_color       = '#cccccc'
            text_dim         = '#888888'
            accent           = '#666666'
        else:
            bg_main          = '#f5f5f5'
            bg_panel         = '#ffffff'
            bg_input         = '#ffffff'
            bg_hover         = '#e8e8e8'
            bg_button        = '#e0e0e0'
            bg_button_hover  = '#d0d0d0'
            bg_button_checked = '#c0c0c0'
            border_color     = '#cccccc'
            text_color       = '#333333'
            text_dim         = '#666666'
            accent           = '#999999'

        self.setStyleSheet(f"""
            QMainWindow {{ background-color: {bg_main}; }}
            QGroupBox {{
                border: 1px solid {border_color}; border-radius: 0px;
                margin-top: 8px; padding-top: 12px;
                font-weight: 600; font-size: 10pt; color: {text_dim};
                letter-spacing: 1px;
            }}
            QGroupBox::title {{ subcontrol-origin: margin; left: 15px; padding: 0 8px; }}
            QLabel {{
                color: {text_color}; font-size: 10pt; font-weight: 500;
                background: transparent; border: none;
            }}
            QLabel#statusLabel {{
                padding: 8px 12px; border: 1px solid {border_color};
                background-color: {bg_panel}; color: {text_color};
                font-family: 'Consolas', 'Monaco', monospace;
            }}
            QLabel#statsLabel {{
                padding: 8px 12px; border: 1px solid {border_color};
                background-color: {bg_panel}; color: {text_dim};
                font-family: 'Consolas', 'Monaco', monospace; font-size: 10pt;
            }}
            QComboBox {{
                background-color: {bg_input}; color: {text_color};
                border: 1px solid {border_color}; border-radius: 0px;
                padding: 6px 10px; font-size: 10pt;
            }}
            QComboBox:hover {{ border: 1px solid {accent}; background-color: {bg_hover}; }}
            QComboBox::drop-down {{ border: none; width: 20px; }}
            QComboBox::down-arrow {{
                image: none;
                border-left: 4px solid transparent; border-right: 4px solid transparent;
                border-top: 5px solid {text_dim}; margin-right: 5px;
            }}
            QComboBox QAbstractItemView {{
                background-color: {bg_input}; color: {text_color};
                border: 1px solid {border_color};
                selection-background-color: {bg_hover};
            }}
            QPushButton {{
                background-color: {bg_button}; color: {text_color};
                border: 1px solid {border_color}; border-radius: 0px;
                padding: 8px 16px; font-weight: 600; font-size: 11pt; letter-spacing: 2px;
            }}
            QPushButton:hover {{ background-color: {bg_button_hover}; border: 1px solid {accent}; }}
            QPushButton:pressed {{ background-color: {bg_hover}; }}
            QPushButton:checked {{ background-color: {bg_button_checked}; color: {text_color}; }}
            QTabWidget::pane {{ border: 1px solid {border_color}; background: {bg_main}; }}
            QTabBar::tab {{
                background: {bg_panel}; color: {text_dim};
                padding: 10px 24px; margin-right: 2px;
                border: 1px solid {border_color}; border-bottom: none;
                font-weight: 600; font-size: 10pt; letter-spacing: 1px;
            }}
            QTabBar::tab:selected {{
                background: {bg_button}; color: {text_color};
                border-bottom: 2px solid {accent};
            }}
            QTabBar::tab:hover:!selected {{ background: {bg_hover}; color: {text_color}; }}
        """)
        graph_bg = '#0a0a0a' if self.is_dark_mode else '#f8f8f8'
        for gl in ('gl_signal', 'gl_metric', 'gl_abc'):
            if hasattr(self, gl):
                getattr(self, gl).setBackground(graph_bg)

    # ── Device Refresh ────────────────────────────────────────────────────────

    def _refresh_devices(self):
        devs = sd.query_devices()

        try:
            default_in_idx  = sd.default.device[0]
            default_out_idx = sd.default.device[1]
        except Exception:
            default_in_idx  = -1
            default_out_idx = -1

        # Tracker untuk auto-select
        cable_out_idx  = -1   # combo_out  — output device dengan "INPUT" di nama (VB Cable In)
        cable_in_idx   = -1   # combo_in_down — input device dengan "OUTPUT" di nama (VB Cable Out)

        for i, d in enumerate(devs):
            name_up = d['name'].upper()

            if d['max_input_channels'] > 0:
                label = f"{i}: {d['name']}"

                # Upstream input: mic default Windows
                self.combo_in.addItem(label, i)
                if i == default_in_idx:
                    self.combo_in.setCurrentIndex(self.combo_in.count() - 1)

                # Downstream input: VB Cable Output (pertama yang mengandung "OUTPUT")
                self.combo_in_down.addItem(label, i)
                if "OUTPUT" in name_up and cable_in_idx < 0:
                    cable_in_idx = self.combo_in_down.count() - 1

            if d['max_output_channels'] > 0:
                label = f"{i}: {d['name']}"

                # Upstream output: VB Cable Input (pertama yang mengandung "INPUT")
                self.combo_out.addItem(label, i)
                if "INPUT" in name_up and cable_out_idx < 0:
                    cable_out_idx = self.combo_out.count() - 1

                # Downstream output: speaker default Windows
                self.combo_out_down.addItem(label, i)

        # Terapkan pilihan upstream output
        if cable_out_idx >= 0:
            self.combo_out.setCurrentIndex(cable_out_idx)
        else:
            for j in range(self.combo_out.count()):
                if self.combo_out.itemData(j) == default_out_idx:
                    self.combo_out.setCurrentIndex(j)
                    break

        # Terapkan pilihan downstream input (VB Cable Output)
        if cable_in_idx >= 0:
            self.combo_in_down.setCurrentIndex(cable_in_idx)

        # Terapkan pilihan downstream output (speaker default Windows)
        for j in range(self.combo_out_down.count()):
            if self.combo_out_down.itemData(j) == default_out_idx:
                self.combo_out_down.setCurrentIndex(j)
                break

    # ── Processing Control ────────────────────────────────────────────────────

    def _ensure_timer(self):
        if not hasattr(self, 'timer') or not self.timer.isActive():
            self.timer = QTimer()
            self.timer.timeout.connect(self.refresh_charts)
            self.timer.start(UPDATE_INTERVAL_MS)

    def _maybe_stop_timer(self):
        if not self.is_processing_up and not self.is_processing_dn:
            if hasattr(self, 'timer'):
                self.timer.stop()

    def _update_status_label(self):
        parts = [p for p in (self._status_up, self._status_down) if p]
        if parts:
            self.lbl_status.setText("Running — " + "  |  ".join(parts))
        elif not self.is_processing_up and not self.is_processing_dn:
            self.lbl_status.setText("Ready")

    # ── Upstream (↑) ─────────────────────────────────────────────────────────

    def toggle_up(self):
        if self.btn_start_up.isChecked():
            self.start_up()
        else:
            self.stop_up()

    def start_up(self):
        try:
            self.analytics.start_session("Hybrid ABC")
            self.worker_up = ABCProcessor()
            self.worker_up.metrics_signal.connect(
                lambda lat, sp, J, ps, ni: self.update_metrics('up', lat, sp, J, ps, ni)
            )
            self.processor_up = AudioProcessor(
                self.combo_in.currentData(),
                self.combo_out.currentData(),
                self.worker_up,
            )
            self.processor_up.update_signal.connect(self.update_plots)
            self.processor_up.start()
            self.is_processing_up = True
            self.btn_start_up.setText("STOP ↑")
            self._ensure_timer()
        except Exception as e:
            self.lbl_status.setText(f"↑ Error — {e}")
            self.btn_start_up.setChecked(False)

    def stop_up(self):
        if self.processor_up:
            self.processor_up.stop()
            self.processor_up = None
        self.worker_up = None
        self.analytics.stop_session()
        self.is_processing_up = False
        self.btn_start_up.setText("START ↑")
        self._status_up = ""
        self._maybe_stop_timer()
        self._update_status_label()

    # ── Downstream (↓) ───────────────────────────────────────────────────────

    def toggle_down(self):
        if self.btn_start_dn.isChecked():
            self.start_down()
        else:
            self.stop_down()

    def start_down(self):
        try:
            self.worker_down = ABCProcessor()
            self.worker_down.metrics_signal.connect(
                lambda lat, sp, J, ps, ni: self.update_metrics('down', lat, sp, J, ps, ni)
            )
            self.processor_down = AudioProcessor(
                self.combo_in_down.currentData(),
                self.combo_out_down.currentData(),
                self.worker_down,
            )
            self.processor_down.update_signal.connect(self.update_plots_down)
            self.processor_down.start()
            self.is_processing_dn = True
            self.btn_start_dn.setText("STOP ↓")
            self._ensure_timer()
        except Exception as e:
            self.lbl_status.setText(f"↓ Error — {e}")
            self.btn_start_dn.setChecked(False)

    def stop_down(self):
        if self.processor_down:
            self.processor_down.stop()
            self.processor_down = None
        self.worker_down = None
        self.is_processing_dn = False
        self.btn_start_dn.setText("START ↓")
        self._status_down = ""
        self._prev_latency_dn = 0.0
        # Clear downstream plots
        self.curve_in_dn.setData([])
        self.curve_out_dn.setData([])
        self.img_in_dn.clear()
        self.img_out_dn.clear()
        self.buf_spec_in_dn[:]  = -180.0
        self.buf_spec_out_dn[:] = -180.0
        self.latest_in_dn  = np.zeros(512, dtype=np.float32)
        self.latest_out_dn = np.zeros(512, dtype=np.float32)
        self._maybe_stop_timer()
        self._update_status_label()

    # ── Metrics & Plots ───────────────────────────────────────────────────────

    def update_metrics(self, direction: str, latency: float, is_speech: bool,
                       J_final: float, Ps_mean: float, n_iter: int):
        """Update metrik dari sinyal ABCProcessor (upstream atau downstream)."""
        speech_str = "SPEECH" if is_speech else "NOISE"

        if direction == 'up':
            jitter = self.analytics.log_metric(latency, is_speech, J_final, Ps_mean, n_iter)
            self.latency_buffer.append(latency)
            self.jitter_buffer.append(jitter)
            self.convergence_buffer.append(J_final)
            self._ps_buffer.append(Ps_mean)
            self._status_up = (
                f"↑ {speech_str}  J={J_final:.4f}  iter={n_iter}"
                f"  Lat={latency:.1f}ms"
            )
            self.lbl_stats.setText(
                f"↑ Latency: {latency:6.2f} ms  |  Jitter: {jitter:6.2f} ms"
                f"  |  P_s: {Ps_mean:.2f}"
            )
        else:
            jitter_dn = abs(latency - self._prev_latency_dn) if self._prev_latency_dn > 0 else 0.0
            self._prev_latency_dn = latency
            self.latency_buffer_dn.append(latency)
            self.jitter_buffer_dn.append(jitter_dn)
            self.convergence_buffer_dn.append(J_final)
            self._ps_buffer_dn.append(Ps_mean)
            self._status_down = (
                f"↓ {speech_str}  J={J_final:.4f}  iter={n_iter}"
                f"  Lat={latency:.1f}ms"
            )

        parts = [p for p in (self._status_up, self._status_down) if p]
        self.lbl_status.setText("Running — " + "  |  ".join(parts))

    def update_plots(self, in_buf, out_buf, *_):
        self.latest_in  = in_buf
        self.latest_out = out_buf

        in_fft  = np.abs(np.fft.rfft(in_buf))
        out_fft = np.abs(np.fft.rfft(out_buf))

        self.buf_spec_in[:,  :-1] = self.buf_spec_in[:,  1:]
        self.buf_spec_in[:,  -1]  = 20 * np.log10(in_fft  + 1e-9)
        self.buf_spec_out[:, :-1] = self.buf_spec_out[:, 1:]
        self.buf_spec_out[:, -1]  = 20 * np.log10(out_fft + 1e-9)

        if self._recording:
            self._rec_in.append(in_buf[-BLOCK_SHIFT:].copy())
            self._rec_out.append(out_buf[:BLOCK_SHIFT].copy())
            if len(self._rec_in) >= self._rec_max_frames:
                self._finish_record()

    def update_plots_down(self, in_buf, out_buf, *_):
        """Update downstream (↓ VB Cable → Speaker) waveform & spectrogram buffers."""
        self.latest_in_dn  = in_buf
        self.latest_out_dn = out_buf

        in_fft  = np.abs(np.fft.rfft(in_buf))
        out_fft = np.abs(np.fft.rfft(out_buf))

        self.buf_spec_in_dn[:,  :-1] = self.buf_spec_in_dn[:,  1:]
        self.buf_spec_in_dn[:,  -1]  = 20 * np.log10(in_fft  + 1e-9)
        self.buf_spec_out_dn[:, :-1] = self.buf_spec_out_dn[:, 1:]
        self.buf_spec_out_dn[:, -1]  = 20 * np.log10(out_fft + 1e-9)

        if self._recording and not self.is_processing_up:
            self._rec_in.append(in_buf[-BLOCK_SHIFT:].copy())
            self._rec_out.append(out_buf[:BLOCK_SHIFT].copy())
            if len(self._rec_in) >= self._rec_max_frames:
                self._finish_record()

    def refresh_charts(self):
        if hasattr(self, 'latest_in'):
            self.curve_in.setData(self.latest_in)
            self.curve_out.setData(self.latest_out)
            self.img_in.setImage(self.buf_spec_in.T,  autoLevels=False, levels=[-60, 0])
            self.img_out.setImage(self.buf_spec_out.T, autoLevels=False, levels=[-60, 0])

        if self.is_processing_dn:
            self.curve_in_dn.setData(self.latest_in_dn)
            self.curve_out_dn.setData(self.latest_out_dn)
            self.img_in_dn.setImage(self.buf_spec_in_dn.T,  autoLevels=False, levels=[-60, 0])
            self.img_out_dn.setImage(self.buf_spec_out_dn.T, autoLevels=False, levels=[-60, 0])

        if len(self.latency_buffer) > 0:
            self.curve_lat.setData(list(self.latency_buffer))
            self.curve_jit.setData(list(self.jitter_buffer))
        if len(self.latency_buffer_dn) > 0:
            self.curve_lat_dn.setData(list(self.latency_buffer_dn))
            self.curve_jit_dn.setData(list(self.jitter_buffer_dn))

        if len(self.convergence_buffer) > 0:
            self.curve_J.setData(list(self.convergence_buffer))
        if len(self.convergence_buffer_dn) > 0:
            self.curve_J_dn.setData(list(self.convergence_buffer_dn))
        if len(self._ps_buffer) > 0:
            self.curve_ps.setData(list(self._ps_buffer))
        if len(self._ps_buffer_dn) > 0:
            self.curve_ps_dn.setData(list(self._ps_buffer_dn))

    def toggle_record(self):
        if not self.is_processing_up and not self.is_processing_dn:
            self.btn_rec.setChecked(False)
            self.lbl_status.setText("Start a stream first before recording")
            return
        if self.btn_rec.isChecked():
            self._recording = True
            self._rec_in.clear()
            self._rec_out.clear()
            self.btn_rec.setText("● REC")
            self.lbl_status.setText(f"Recording {RECORD_SECS}s...")
        else:
            self._finish_record()

    def _finish_record(self):
        self._recording = False
        self.btn_rec.setChecked(False)
        self.btn_rec.setText(f"REC {RECORD_SECS}s")
        if not self._rec_in:
            return
        rec_dir = os.path.join(RESULTS_BASE_DIR, "recordings")
        os.makedirs(rec_dir, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        audio_in  = np.concatenate(self._rec_in).astype(np.float32)
        audio_out = np.concatenate(self._rec_out).astype(np.float32)
        path_in  = os.path.join(rec_dir, f"input_{ts}.wav")
        path_out = os.path.join(rec_dir, f"output_{ts}.wav")
        sf.write(path_in,  audio_in,  SAMPLE_RATE)
        sf.write(path_out, audio_out, SAMPLE_RATE)
        self.lbl_status.setText(f"Saved → {path_out}")
        self._rec_in.clear()
        self._rec_out.clear()

    def closeEvent(self, event):
        if self.is_processing_up:
            self.stop_up()
        if self.is_processing_dn:
            self.stop_down()
        event.accept()
