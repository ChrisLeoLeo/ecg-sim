"""Step 4 Interactive Native Desktop App (PyQt5 + PyVistaQt + Matplotlib) for Chest-Strap Design."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import traceback
from typing import Any, Callable, Dict, List, Optional, Tuple

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from matplotlib.figure import Figure
import numpy as np
from PyQt5.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt5.QtGui import QColor, QFont
from PyQt5.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSlider,
    QSplitter,
    QStatusBar,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
import pyvista as pv
from pyvistaqt import QtInteractor

from .cardiac_tmp_engine import HEART_REGION_NAMES, SUPPORTED_PATHOLOGIES
from .clinical_transfer import ANATOMICAL_AXIS_LABELS
from .desktop_session import (
    DEFAULT_LAYOUT_PRESETS,
    DEFAULT_PRESET_REFERENCING,
    DEFAULT_STRAP_WIDTH_CM,
    DEFAULT_STRAP_Z_CM,
    ElectrodePlacement,
    LiveEvalSnapshot,
    PRESET_KEY_MAP,
    SIM_ROOT,
    SimulationSession,
    build_strap_band_polydata,
    check_electrodes_inside_band,
    load_exported_layout_metadata,
)


MAX_ELECTRODES = 8
DEFAULT_Z_CENTER_CM = DEFAULT_STRAP_Z_CM
RTOL_CHOICES: Tuple[Tuple[str, float], ...] = (
    ("1e-6 (Fast Live)", 1e-6),
    ("1e-4 (Ultra-Fast Click)", 1e-4),
    ("1e-5 (Fast)", 1e-5),
    ("1e-9 (High Precision)", 1e-9),
)
REFERENCING_CHOICES: Tuple[Tuple[str, str], ...] = (
    ("Shared Ref (ADS1294)", "shared_ref"),
    ("Bipolar (Adjacent)", "bipolar"),
    ("Common Avg Ref", "avg_ref"),
)


class _FunctionWorker(QThread):
    """Generic background QThread executing a callable and emitting progress/result signals."""

    progress_msg = pyqtSignal(str, int, int)
    finished_ok = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        super().__init__()
        self._fn = fn
        self._args = args
        self._kwargs = kwargs

    def emit_progress(self, msg: str, current: int = 0, total: int = 0) -> None:
        """Thread-safe progress emission forwarded into the Qt GUI event loop."""
        self.progress_msg.emit(str(msg), int(current), int(total))

    def run(self) -> None:
        try:
            res = self._fn(self, *self._args, **self._kwargs)
            self.finished_ok.emit(res)
        except Exception:
            self.failed.emit(traceback.format_exc())


class _MplCanvas(FigureCanvasQTAgg):
    """Embedded Matplotlib Qt5 canvas with responsive sizing."""

    def __init__(self, figsize: Tuple[float, float] = (6.2, 3.0), dpi: int = 110) -> None:
        self.fig = Figure(figsize=figsize, dpi=dpi, facecolor="#ffffff")
        super().__init__(self.fig)
        self.setMinimumHeight(190)


class ECGStrapDesktopApp(QMainWindow):
    """Interactive 3D wearable ECG torso simulator and clinical transfer exporter."""

    def __init__(
        self,
        preset_key: str = "subpectoral",
        sync_init: bool = False,
        session: Optional[SimulationSession] = None,
    ) -> None:
        super().__init__()
        self.setWindowTitle("Wearable Chest-Strap ECG 3D Simulator & Clinical Transfer Studio")
        self.resize(1580, 940)

        self.session: Optional[SimulationSession] = session
        self.electrodes: List[ElectrodePlacement] = []
        self.selected_pad_idx: int = 0
        self.noise_seed: int = 0
        self.last_snapshot: Optional[LiveEvalSnapshot] = None
        self._initial_preset_key = preset_key
        self._preset_bipolar_pairs: Optional[List[Tuple[str, str]]] = None
        self._busy_solve = False
        self._busy_export = False
        self._pending_solve = False
        self._syncing_controls = False
        self._workers: List[_FunctionWorker] = []

        # Cached Matplotlib artists for instant in-place updates
        self._ecg_cache_sig: Optional[Tuple[Tuple[str, ...], bool]] = None
        self._ecg_ax: Any = None
        self._ecg_clean_lines: List[Any] = []
        self._ecg_disp_lines: List[Any] = []
        self._heat_cache_sig: Optional[int] = None
        self._heat_ax: Any = None
        self._heat_im: Any = None
        self._heat_texts: List[List[Any]] = []

        self._band_timer = QTimer(self)
        self._band_timer.setSingleShot(True)
        self._band_timer.setInterval(80)
        self._band_timer.timeout.connect(self._update_strap_band_actor)

        self._param_timer = QTimer(self)
        self._param_timer.setSingleShot(True)
        self._param_timer.setInterval(120)
        self._param_timer.timeout.connect(self._trigger_live_evaluation)

        self._noise_timer = QTimer(self)
        self._noise_timer.setSingleShot(True)
        self._noise_timer.setInterval(100)
        self._noise_timer.timeout.connect(self._apply_noise_update)

        self._build_ui()
        self._setup_statusbar()

        if self.session is not None:
            self._on_session_ready(self.session)
        elif sync_init:
            self._set_busy_status("Loading torso FEM & operator synchronously...", 0, 0)
            QApplication.processEvents()
            sess = SimulationSession()
            self._on_session_ready(sess)
        else:
            self._start_session_load_worker()

    def _setup_statusbar(self) -> None:
        bar = QStatusBar(self)
        self.setStatusBar(bar)
        self.status_label = QLabel("Initializing...")
        self.progress_bar = QProgressBar()
        self.progress_bar.setMaximumWidth(240)
        self.progress_bar.setVisible(False)
        bar.addWidget(self.status_label, stretch=1)
        bar.addPermanentWidget(self.progress_bar)

    def _set_busy_status(self, message: str, current: int = 0, total: int = 0) -> None:
        self.status_label.setText(message)
        if total > 0:
            self.progress_bar.setRange(0, total)
            self.progress_bar.setValue(min(current, total))
            self.progress_bar.setVisible(True)
        elif current < 0:
            self.progress_bar.setVisible(False)
        else:
            self.progress_bar.setRange(0, 0)
            self.progress_bar.setVisible(True)

    def _set_idle_status(self, message: str) -> None:
        self.status_label.setText(message)
        self.progress_bar.setVisible(False)

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        root_splitter = QSplitter(Qt.Horizontal, self)
        self.setCentralWidget(root_splitter)

        # 1. Left Control Dock (scrollable groups 1-5 + pinned sticky Export panel below)
        left_container = QWidget()
        left_container.setMinimumWidth(405)
        left_container.setMaximumWidth(465)
        left_dock_layout = QVBoxLayout(left_container)
        left_dock_layout.setContentsMargins(6, 6, 6, 6)
        left_dock_layout.setSpacing(6)

        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(4, 4, 4, 4)
        left_layout.setSpacing(6)
        left_scroll.setWidget(left_panel)

        self._build_electrode_group(left_layout)
        self._build_band_group(left_layout)
        self._build_referencing_group(left_layout)
        self._build_pathology_group(left_layout)
        self._build_noise_group(left_layout)
        left_layout.addStretch(1)

        left_dock_layout.addWidget(left_scroll, stretch=1)
        self._build_solver_export_group(left_dock_layout)

        # 2. Center 3D PyVista Viewport
        center_widget = QWidget()
        center_layout = QVBoxLayout(center_widget)
        center_layout.setContentsMargins(4, 4, 4, 4)
        center_layout.setSpacing(4)

        cam_row = QHBoxLayout()
        cam_row.addWidget(QLabel("<b>Camera:</b>"))
        for view_name in ("Oblique", "Front", "Left", "Back", "Reset"):
            btn = QPushButton(view_name)
            btn.setMaximumWidth(64)
            btn.clicked.connect(lambda _, vn=view_name: self._set_camera_preset(vn))
            cam_row.addWidget(btn)
        cam_row.addStretch(1)
        self.pick_hint_label = QLabel("Right-click / P on torso: Place/Move | Left-drag: Orbit")
        self.pick_hint_label.setStyleSheet("color: #37474f; font-size: 11px;")
        cam_row.addWidget(self.pick_hint_label)
        center_layout.addLayout(cam_row)

        self.plotter = QtInteractor(center_widget)
        self.plotter.set_background("#f4f6f8")
        self.plotter.add_axes()
        center_layout.addWidget(self.plotter.interactor, stretch=1)

        # 3. Right Live Analytics & Plot Panel
        right_splitter = QSplitter(Qt.Vertical)
        right_splitter.setMinimumWidth(510)

        self._build_scorecard_group(right_splitter)

        ecg_box = QGroupBox("Live Multi-Channel Strap ECG (mV)")
        ecg_layout = QVBoxLayout(ecg_box)
        ecg_layout.setContentsMargins(4, 6, 4, 4)
        self.ecg_canvas = _MplCanvas(figsize=(6.4, 3.3), dpi=105)
        ecg_layout.addWidget(self.ecg_canvas)
        right_splitter.addWidget(ecg_box)

        heat_box = QGroupBox("Cardiac 10-Region Sensitivity && Energy Heatmap (%)")
        heat_layout = QVBoxLayout(heat_box)
        heat_layout.setContentsMargins(4, 6, 4, 4)
        heat_top = QHBoxLayout()
        heat_top.addWidget(QLabel("Metric:"))
        self.heatmap_metric_combo = QComboBox()
        self.heatmap_metric_combo.addItems(
            ["Geometric Proximity S_geo (%)", "Dynamic Beat Energy A_energy (%)"]
        )
        self.heatmap_metric_combo.currentIndexChanged.connect(self._redraw_heatmap)
        heat_top.addWidget(self.heatmap_metric_combo)
        heat_top.addStretch(1)
        heat_layout.addLayout(heat_top)
        self.heat_canvas = _MplCanvas(figsize=(6.4, 2.5), dpi=105)
        heat_layout.addWidget(self.heat_canvas)
        right_splitter.addWidget(heat_box)
        right_splitter.setSizes([215, 390, 310])

        root_splitter.addWidget(left_container)
        root_splitter.addWidget(center_widget)
        root_splitter.addWidget(right_splitter)
        root_splitter.setSizes([415, 600, 565])

    def _build_electrode_group(self, parent_layout: QVBoxLayout) -> None:
        box = QGroupBox("1. Electrodes && 3D Surface Picking")
        lay = QVBoxLayout(box)
        lay.setContentsMargins(6, 10, 6, 6)
        lay.setSpacing(5)

        preset_row = QHBoxLayout()
        preset_row.addWidget(QLabel("Preset:"))
        self.preset_combo = QComboBox()
        self.preset_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.preset_combo.setMinimumContentsLength(14)
        self.preset_combo.addItems(list(DEFAULT_LAYOUT_PRESETS.keys()))
        preset_row.addWidget(self.preset_combo, stretch=1)
        self.btn_load_preset = QPushButton("Load")
        self.btn_load_preset.setMaximumWidth(56)
        self.btn_load_preset.clicked.connect(self._on_load_preset_clicked)
        preset_row.addWidget(self.btn_load_preset)
        lay.addLayout(preset_row)

        load_exp_row = QHBoxLayout()
        self.btn_load_exported = QPushButton("Load Exported Layout...")
        self.btn_load_exported.setToolTip("Restore pads, active toggles, Z/width band, and referencing from clean_transfer_base_metadata.json")
        self.btn_load_exported.clicked.connect(self._on_load_exported_clicked)
        load_exp_row.addWidget(self.btn_load_exported)
        lay.addLayout(load_exp_row)

        mode_row = QHBoxLayout()
        self.pick_action_group = QButtonGroup(self)
        self.rb_add_pad = QRadioButton("Add Pad (max 8)")
        self.rb_move_pad = QRadioButton("Move Selected")
        self.rb_add_pad.setChecked(True)
        self.pick_action_group.addButton(self.rb_add_pad)
        self.pick_action_group.addButton(self.rb_move_pad)
        mode_row.addWidget(self.rb_add_pad)
        mode_row.addWidget(self.rb_move_pad)
        lay.addLayout(mode_row)

        self.chk_left_pick = QCheckBox("Left-Click Pick Mode (for trackpads)")
        self.chk_left_pick.toggled.connect(self._configure_picking)
        lay.addWidget(self.chk_left_pick)

        self.elec_table = QTableWidget(0, 6)
        self.elec_table.setHorizontalHeaderLabels(["On", "Pad", "X", "Y", "Z", "Band/tol"])
        self.elec_table.verticalHeader().setVisible(False)
        self.elec_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.elec_table.setSelectionMode(QTableWidget.SingleSelection)
        hdr = self.elec_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.Fixed)
        self.elec_table.setColumnWidth(0, 28)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.Stretch)
        hdr.setSectionResizeMode(3, QHeaderView.Stretch)
        hdr.setSectionResizeMode(4, QHeaderView.Stretch)
        hdr.setSectionResizeMode(5, QHeaderView.ResizeToContents)
        self.elec_table.setMinimumHeight(125)
        self.elec_table.setMaximumHeight(165)
        self.elec_table.itemSelectionChanged.connect(self._on_table_selection_changed)
        self.elec_table.itemChanged.connect(self._on_table_item_changed)
        lay.addWidget(self.elec_table)

        btn_row = QHBoxLayout()
        self.btn_del_pad = QPushButton("Delete Selected")
        self.btn_del_pad.clicked.connect(self._on_delete_selected_pad)
        self.btn_clear_pads = QPushButton("Clear All")
        self.btn_clear_pads.clicked.connect(self._on_clear_pads)
        btn_row.addWidget(self.btn_del_pad)
        btn_row.addWidget(self.btn_clear_pads)
        lay.addLayout(btn_row)
        parent_layout.addWidget(box)

    def _build_band_group(self, parent_layout: QVBoxLayout) -> None:
        box = QGroupBox("2. Adjustable Strap-Band Guide Overlay")
        lay = QVBoxLayout(box)
        lay.setContentsMargins(6, 10, 6, 6)
        lay.setSpacing(4)

        top_row = QHBoxLayout()
        self.chk_show_band = QCheckBox("Show Strap-Band Guide")
        self.chk_show_band.setChecked(True)
        self.chk_show_band.toggled.connect(self._schedule_band_refresh)
        self.chk_show_heart = QCheckBox("Show Heart")
        self.chk_show_heart.setChecked(True)
        self.chk_show_heart.toggled.connect(self._toggle_heart_visibility)
        top_row.addWidget(self.chk_show_band)
        top_row.addWidget(self.chk_show_heart)
        lay.addLayout(top_row)

        grid = QGridLayout()
        grid.setColumnStretch(1, 1)
        # Strap Z center height (100.0 .. 140.0 cm, step 0.1 cm)
        grid.addWidget(QLabel("Center Z (cm):"), 0, 0)
        self.slider_z_cm = QSlider(Qt.Horizontal)
        self.slider_z_cm.setRange(1000, 1400)
        self.slider_z_cm.setValue(int(round(DEFAULT_Z_CENTER_CM * 10)))
        self.spin_z_cm = QDoubleSpinBox()
        self.spin_z_cm.setRange(100.0, 140.0)
        self.spin_z_cm.setSingleStep(0.5)
        self.spin_z_cm.setDecimals(1)
        self.spin_z_cm.setMaximumWidth(64)
        self.spin_z_cm.setValue(DEFAULT_Z_CENTER_CM)
        self.slider_z_cm.valueChanged.connect(lambda v: self._sync_z_control(v / 10.0, from_slider=True))
        self.spin_z_cm.valueChanged.connect(lambda v: self._sync_z_control(v, from_slider=False))
        grid.addWidget(self.slider_z_cm, 0, 1)
        grid.addWidget(self.spin_z_cm, 0, 2)

        # Strap width (3.0 .. 15.0 cm, default 6.0 cm)
        grid.addWidget(QLabel("Width (cm):"), 1, 0)
        self.slider_width_cm = QSlider(Qt.Horizontal)
        self.slider_width_cm.setRange(30, 150)
        self.slider_width_cm.setValue(int(round(DEFAULT_STRAP_WIDTH_CM * 10)))
        self.spin_width_cm = QDoubleSpinBox()
        self.spin_width_cm.setRange(3.0, 15.0)
        self.spin_width_cm.setSingleStep(0.5)
        self.spin_width_cm.setDecimals(1)
        self.spin_width_cm.setMaximumWidth(64)
        self.spin_width_cm.setValue(DEFAULT_STRAP_WIDTH_CM)
        self.slider_width_cm.valueChanged.connect(
            lambda v: self._sync_width_control(v / 10.0, from_slider=True)
        )
        self.spin_width_cm.valueChanged.connect(
            lambda v: self._sync_width_control(v, from_slider=False)
        )
        grid.addWidget(self.slider_width_cm, 1, 1)
        grid.addWidget(self.spin_width_cm, 1, 2)

        # Skin opacity (%)
        grid.addWidget(QLabel("Skin Opacity:"), 2, 0)
        self.slider_skin_opacity = QSlider(Qt.Horizontal)
        self.slider_skin_opacity.setRange(15, 100)
        self.slider_skin_opacity.setValue(58)
        self.lbl_opacity = QLabel("58%")
        self.lbl_opacity.setMinimumWidth(36)
        self.slider_skin_opacity.valueChanged.connect(self._on_skin_opacity_changed)
        grid.addWidget(self.slider_skin_opacity, 2, 1)
        grid.addWidget(self.lbl_opacity, 2, 2)

        lay.addLayout(grid)
        parent_layout.addWidget(box)

    def _build_referencing_group(self, parent_layout: QVBoxLayout) -> None:
        box = QGroupBox("3. Channel Referencing Mode")
        grid = QGridLayout(box)
        grid.setContentsMargins(6, 10, 6, 6)
        grid.setColumnStretch(1, 1)

        grid.addWidget(QLabel("Topology:"), 0, 0)
        self.ref_mode_combo = QComboBox()
        self.ref_mode_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.ref_mode_combo.setMinimumContentsLength(12)
        for label, key in REFERENCING_CHOICES:
            self.ref_mode_combo.addItem(label, userData=key)
        self.ref_mode_combo.currentIndexChanged.connect(self._on_params_changed)
        grid.addWidget(self.ref_mode_combo, 0, 1)

        grid.addWidget(QLabel("Shared Ref Pad:"), 1, 0)
        self.ref_pad_combo = QComboBox()
        self.ref_pad_combo.currentIndexChanged.connect(self._on_params_changed)
        grid.addWidget(self.ref_pad_combo, 1, 1)

        parent_layout.addWidget(box)

    def _build_pathology_group(self, parent_layout: QVBoxLayout) -> None:
        box = QGroupBox("4. Cardiac Pathology && Ischemia Severity")
        lay = QVBoxLayout(box)
        lay.setContentsMargins(6, 10, 6, 6)
        lay.setSpacing(4)

        row1 = QHBoxLayout()
        row1.addWidget(QLabel("Pathology:"))
        self.pathology_combo = QComboBox()
        self.pathology_combo.addItems(list(SUPPORTED_PATHOLOGIES))
        self.pathology_combo.currentIndexChanged.connect(self._on_params_changed)
        row1.addWidget(self.pathology_combo, stretch=1)
        lay.addLayout(row1)

        row2 = QHBoxLayout()
        row2.addWidget(QLabel("Ischemia Sev:"))
        self.slider_isch = QSlider(Qt.Horizontal)
        self.slider_isch.setRange(0, 150)
        self.slider_isch.setValue(100)
        self.slider_isch.setToolTip(
            "Scales local ischemic ST shift (1.00 = maximal acute STEMI ~0.8-1.0 mV; 0.25 = subtle ~0.2 mV ST shift)."
        )
        self.lbl_isch_val = QLabel("1.00")
        self.lbl_isch_val.setMinimumWidth(34)
        self.slider_isch.valueChanged.connect(self._on_ischemia_slider_changed)
        row2.addWidget(self.slider_isch, stretch=1)
        row2.addWidget(self.lbl_isch_val)
        lay.addLayout(row2)

        preset_sev = QHBoxLayout()
        btn_mild = QPushButton("0.25 Mild ST")
        btn_mild.clicked.connect(lambda: self.slider_isch.setValue(25))
        btn_full = QPushButton("1.00 Full STEMI")
        btn_full.clicked.connect(lambda: self.slider_isch.setValue(100))
        preset_sev.addWidget(btn_mild)
        preset_sev.addWidget(btn_full)
        lay.addLayout(preset_sev)

        parent_layout.addWidget(box)

    def _build_noise_group(self, parent_layout: QVBoxLayout) -> None:
        box = QGroupBox("5. MIT-BIH nstdb Noise Overlay")
        lay = QVBoxLayout(box)
        lay.setContentsMargins(6, 10, 6, 6)
        lay.setSpacing(4)

        self.chk_clean_noise = QCheckBox("Clean Mode (Noise OFF)")
        self.chk_clean_noise.setChecked(True)
        self.chk_clean_noise.toggled.connect(self._on_noise_toggle_changed)
        lay.addWidget(self.chk_clean_noise)

        snr_row = QHBoxLayout()
        snr_row.addWidget(QLabel("SNR (dB):"))
        self.slider_snr = QSlider(Qt.Horizontal)
        self.slider_snr.setRange(-6, 30)
        self.slider_snr.setValue(12)
        self.slider_snr.setEnabled(False)
        self.slider_snr.setToolTip(
            "Signal-to-Noise Ratio (dB) using calibrated MIT-BIH nstdb records (bw, ma, em). Uncheck Clean Mode to enable."
        )
        self.lbl_snr_val = QLabel("12 dB")
        self.lbl_snr_val.setMinimumWidth(42)
        self.slider_snr.valueChanged.connect(self._on_snr_slider_changed)
        snr_row.addWidget(self.slider_snr, stretch=1)
        snr_row.addWidget(self.lbl_snr_val)
        lay.addLayout(snr_row)

        src_row = QHBoxLayout()
        self.chk_bw = QCheckBox("bw")
        self.chk_ma = QCheckBox("ma")
        self.chk_em = QCheckBox("em")
        for chk in (self.chk_bw, self.chk_ma, self.chk_em):
            chk.setChecked(True)
            chk.setEnabled(False)
            chk.toggled.connect(self._apply_noise_update)
            src_row.addWidget(chk)
        self.btn_reseed = QPushButton("New Seed")
        self.btn_reseed.setEnabled(False)
        self.btn_reseed.clicked.connect(self._on_reseed_noise)
        src_row.addWidget(self.btn_reseed)
        lay.addLayout(src_row)

        parent_layout.addWidget(box)

    def _build_solver_export_group(self, parent_layout: QVBoxLayout) -> None:
        box = QGroupBox("6. Solver Precision && One-Click Export")
        lay = QVBoxLayout(box)
        lay.setContentsMargins(6, 10, 6, 6)
        lay.setSpacing(4)

        tol_row = QHBoxLayout()
        tol_row.addWidget(QLabel("Live Solve rtol:"))
        self.rtol_combo = QComboBox()
        self.rtol_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.rtol_combo.setMinimumContentsLength(12)
        self.rtol_combo.setToolTip(
            "CG relative tolerance for fresh interactive clicks (1e-4/1e-6 are fast; Export can auto-upgrade to 1e-10)."
        )
        for label, tol in RTOL_CHOICES:
            self.rtol_combo.addItem(label, userData=tol)
        self.rtol_combo.currentIndexChanged.connect(self._on_rtol_changed)
        tol_row.addWidget(self.rtol_combo, stretch=1)
        lay.addLayout(tol_row)

        self.chk_export_1e10 = QCheckBox("Re-solve at full 1e-10 precision on Export")
        self.chk_export_1e10.setChecked(True)
        lay.addWidget(self.chk_export_1e10)

        self.chk_export_slips = QCheckBox("Export ±0.5 && ±1.0 cm slip variants separately")
        self.chk_export_slips.setChecked(True)
        lay.addWidget(self.chk_export_slips)

        self.btn_export = QPushButton("Export Clean + Slip + Stress Bundle...")
        self.btn_export.setStyleSheet(
            "QPushButton { background-color: #1b5e20; color: white; font-weight: bold; padding: 8px; }"
            "QPushButton:disabled { background-color: #9e9e9e; }"
        )
        self.btn_export.clicked.connect(self._on_export_clicked)
        lay.addWidget(self.btn_export)

        parent_layout.addWidget(box)

    def _build_scorecard_group(self, parent_widget: QSplitter) -> None:
        box = QGroupBox("Live 3D Anatomical Orthogonality && Clinical Bridge Scorecard")
        lay = QVBoxLayout(box)

        kpi_grid = QGridLayout()
        self.lbl_kappa_3d = QLabel("κ_3D: —")
        self.lbl_kappa_3d.setFont(QFont("Segoe UI", 11, QFont.Bold))
        self.lbl_kappa_3d.setToolTip(
            "3D Condition Number (sigma_1 / sigma_3 of ventricular lead vectors).\n"
            "< 6.0 Good 3D orthogonality | 6-15 Moderate | > 15 Near-planar (blind along an axis)."
        )
        self.lbl_kappa_2d = QLabel("κ_2D: —")
        self.lbl_kappa_2d.setToolTip("2D Condition Number (sigma_1 / sigma_2) across the strongest two spatial axes.")
        self.lbl_eff_rank = QLabel("Eff Rank: —")
        self.lbl_eff_rank.setToolTip(
            "Spectral entropy effective rank across 3D cardiac axes (1.0 = 1D collinear, 2.0 = planar, 3.0 = isotropic 3D)."
        )
        self.lbl_probe_r2 = QLabel("Probe-FEM R²: —")
        self.lbl_probe_r2.setToolTip(
            "Held-out R² of a linear transfer matrix fitted ONLY on 30 regional unit dipole probes predicting your strap."
        )
        self.lbl_dipole_r2 = QLabel("Dipole R²: —")
        self.lbl_dipole_r2.setToolTip(
            "R² of a pure far-field single-dipole projection; gap vs Probe-FEM reflects near-field chest proximity effects."
        )
        self.btn_metrics_help = QPushButton("? Help")
        self.btn_metrics_help.setMaximumWidth(62)
        self.btn_metrics_help.setToolTip("Open quick guide to all simulator metrics (full reference: 04_simulation/METRICS_GUIDE.md)")
        self.btn_metrics_help.clicked.connect(self._show_metrics_help_dialog)

        kpi_grid.addWidget(self.lbl_kappa_3d, 0, 0)
        kpi_grid.addWidget(self.lbl_kappa_2d, 0, 1)
        kpi_grid.addWidget(self.lbl_eff_rank, 0, 2)
        kpi_grid.addWidget(self.btn_metrics_help, 0, 3)
        kpi_grid.addWidget(self.lbl_probe_r2, 1, 0)
        kpi_grid.addWidget(self.lbl_dipole_r2, 1, 1, 1, 3)
        lay.addLayout(kpi_grid)

        axis_grid = QGridLayout()
        self.axis_bars: Dict[str, QProgressBar] = {}
        self.axis_pct_labels: Dict[str, QLabel] = {}
        bar_colors = ("#d95f02", "#7570b3", "#1b9e77")
        axis_tips = {
            ANATOMICAL_AXIS_LABELS[0]: "Left-Right cardiac dipole coverage (Lead I / V5-V6 axis; lateral & global QRS).",
            ANATOMICAL_AXIS_LABELS[1]: "Anterior-Posterior depth coverage (V1-V2 axis; front chest to back wall separation).",
            ANATOMICAL_AXIS_LABELS[2]: "Superior-Inferior vertical coverage (Lead II / aVF axis; crucial for P-waves & inferior wall).",
        }
        for row_idx, (ax_lbl, col) in enumerate(zip(ANATOMICAL_AXIS_LABELS, bar_colors)):
            lbl = QLabel(ax_lbl + ":")
            lbl.setMinimumWidth(145)
            lbl.setToolTip(axis_tips[ax_lbl])
            bar = QProgressBar()
            bar.setRange(0, 100)
            bar.setTextVisible(False)
            bar.setMaximumHeight(14)
            bar.setToolTip(axis_tips[ax_lbl])
            bar.setStyleSheet(
                f"QProgressBar::chunk {{ background-color: {col}; }} "
                "QProgressBar { background-color: #eceff1; border: 1px solid #cfd8dc; }"
            )
            pct = QLabel("0.0%")
            pct.setMinimumWidth(52)
            axis_grid.addWidget(lbl, row_idx, 0)
            axis_grid.addWidget(bar, row_idx, 1)
            axis_grid.addWidget(pct, row_idx, 2)
            self.axis_bars[ax_lbl] = bar
            self.axis_pct_labels[ax_lbl] = pct
        lay.addLayout(axis_grid)

        self.lbl_top_corrs = QLabel("Clinical Lead Matches: —")
        self.lbl_top_corrs.setWordWrap(True)
        self.lbl_top_corrs.setStyleSheet("color: #263238; font-size: 11px;")
        lay.addWidget(self.lbl_top_corrs)

        parent_widget.addWidget(box)

    # ------------------------------------------------------------------
    # Session & 3D Scene Initialization
    # ------------------------------------------------------------------
    def _start_session_load_worker(self) -> None:
        self._set_controls_enabled(False)
        self._set_busy_status("Loading BodyParts3D torso mesh & assembling HeartLeadOperator...", 0, 0)
        worker = _FunctionWorker(lambda w: SimulationSession(progress_cb=w.emit_progress))
        worker.progress_msg.connect(self._set_busy_status)
        worker.finished_ok.connect(self._on_session_ready)
        worker.failed.connect(self._on_worker_error)
        self._workers.append(worker)
        worker.start()

    def _on_session_ready(self, session: SimulationSession) -> None:
        self.session = session
        self._set_controls_enabled(True)

        # Render static 3D meshes cleanly (only outer skin mesh is pickable!)
        opacity_val = self.slider_skin_opacity.value() / 100.0
        self.plotter.add_mesh(
            self.session.skin_poly,
            name="torso_skin",
            color="#e6c7b2",
            opacity=opacity_val,
            smooth_shading=True,
            pickable=True,
            reset_camera=True,
        )
        self.plotter.add_mesh(
            self.session.heart_poly,
            name="heart_wall",
            scalars="region_id",
            cmap="tab10",
            opacity=0.90,
            smooth_shading=True,
            show_scalar_bar=False,
            pickable=False,
            reset_camera=False,
        )
        self._set_camera_preset("Oblique")
        self._configure_picking()
        self._update_strap_band_actor()

        # Select matching initial preset
        target_label = PRESET_KEY_MAP.get(self._initial_preset_key, self._initial_preset_key)
        idx = self.preset_combo.findText(target_label)
        if idx >= 0:
            self.preset_combo.setCurrentIndex(idx)
        self._load_preset(target_label)

    def _set_camera_preset(self, preset_name: str) -> None:
        focal = (0.01, -0.14, 1.20)
        up = (0.0, 0.0, 1.0)
        presets = {
            "Front": (0.01, -0.95, 1.22),
            "Oblique": (0.48, -0.82, 1.26),
            "Left": (0.90, -0.12, 1.22),
            "Back": (0.01, 0.75, 1.22),
        }
        if preset_name == "Reset":
            self.plotter.reset_camera()
            self.plotter.camera_position = [presets["Oblique"], focal, up]
        else:
            pos = presets.get(preset_name, presets["Oblique"])
            self.plotter.camera_position = [pos, focal, up]
        self.plotter.render()

    def _configure_picking(self) -> None:
        if self.session is None:
            return
        try:
            self.plotter.disable_picking()
        except Exception:
            pass
        left_mode = self.chk_left_pick.isChecked()
        self.plotter.enable_surface_point_picking(
            callback=self._on_surface_picked,
            left_clicking=left_mode,
            show_point=False,
            show_message=False,
            picker="cell",
            clear_on_no_selection=False,
        )
        action = "Left-click" if left_mode else "Right-click / P"
        self.pick_hint_label.setText(f"{action} on torso: Place/Move | Drag: Orbit")

    # ------------------------------------------------------------------
    # 3D Strap Band & Electrode Visual Updates
    # ------------------------------------------------------------------
    def _sync_z_control(self, z_cm: float, from_slider: bool) -> None:
        if self._syncing_controls:
            return
        self._syncing_controls = True
        try:
            if from_slider:
                self.spin_z_cm.setValue(z_cm)
            else:
                self.slider_z_cm.setValue(int(round(z_cm * 10)))
        finally:
            self._syncing_controls = False
        self._schedule_band_refresh()

    def _sync_width_control(self, w_cm: float, from_slider: bool) -> None:
        if self._syncing_controls:
            return
        self._syncing_controls = True
        try:
            if from_slider:
                self.spin_width_cm.setValue(w_cm)
            else:
                self.slider_width_cm.setValue(int(round(w_cm * 10)))
        finally:
            self._syncing_controls = False
        self._schedule_band_refresh()

    def _schedule_band_refresh(self) -> None:
        self._band_timer.start()

    def _update_strap_band_actor(self) -> None:
        if self.session is None:
            return
        if not self.chk_show_band.isChecked():
            try:
                self.plotter.remove_actor("strap_band")
            except Exception:
                pass
            self.plotter.render()
            self._refresh_electrode_table_and_markers()
            return

        z_m = self.spin_z_cm.value() / 100.0
        w_cm = self.spin_width_cm.value()
        band_pd = build_strap_band_polydata(self.session.skin_poly, z_m, w_cm, offset_m=0.0018)
        if band_pd.n_cells > 0:
            self.plotter.add_mesh(
                band_pd,
                name="strap_band",
                color="#1b9e77",
                opacity=0.35,
                smooth_shading=True,
                pickable=False,
                reset_camera=False,
            )
        else:
            try:
                self.plotter.remove_actor("strap_band")
            except Exception:
                pass
        self._refresh_electrode_table_and_markers()

    def _on_skin_opacity_changed(self, value: int) -> None:
        self.lbl_opacity.setText(f"{value}%")
        if self.session is None:
            return
        actor = self.plotter.renderer.actors.get("torso_skin")
        if actor is not None:
            actor.GetProperty().SetOpacity(value / 100.0)
            self.plotter.render()

    def _toggle_heart_visibility(self, checked: bool) -> None:
        if self.session is None:
            return
        actor = self.plotter.renderer.actors.get("heart_wall")
        if actor is not None:
            actor.SetVisibility(bool(checked))
            self.plotter.render()

    def _refresh_electrode_table_and_markers(self) -> None:
        z_m = self.spin_z_cm.value() / 100.0
        w_cm = self.spin_width_cm.value()
        ref_name = self.ref_pad_combo.currentText()
        ref_mode = self.ref_mode_combo.currentData()

        self._syncing_controls = True
        try:
            active_pads = [e for e in self.electrodes if e.active]
            cur_ref = self.ref_pad_combo.currentText()
            self.ref_pad_combo.clear()
            for e in active_pads:
                self.ref_pad_combo.addItem(e.name)
            if cur_ref and self.ref_pad_combo.findText(cur_ref) >= 0:
                self.ref_pad_combo.setCurrentText(cur_ref)
            elif active_pads:
                self.ref_pad_combo.setCurrentIndex(0)
            ref_name = self.ref_pad_combo.currentText()
            self.ref_pad_combo.setEnabled(ref_mode == "shared_ref" and len(active_pads) > 0)

            coords = (
                np.vstack([e.coord_m for e in self.electrodes])
                if self.electrodes
                else np.zeros((0, 3), dtype=np.float64)
            )
            in_band = check_electrodes_inside_band(coords, z_m, w_cm)

            self.elec_table.setRowCount(len(self.electrodes))
            for idx, e in enumerate(self.electrodes):
                chk_item = QTableWidgetItem()
                chk_item.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                chk_item.setCheckState(Qt.Checked if e.active else Qt.Unchecked)
                self.elec_table.setItem(idx, 0, chk_item)

                tag = e.name + (
                    " (REF)" if e.active and ref_mode == "shared_ref" and e.name == ref_name else ""
                )
                tol_txt = f"{e.rtol_solved:.0e}" if e.rtol_solved is not None else "solve..."
                band_txt = f"{'IN' if in_band[idx] else 'OUT'}|{tol_txt}"
                row_vals = (
                    tag,
                    f"{e.coord_m[0] * 100.0:+.1f}",
                    f"{e.coord_m[1] * 100.0:+.1f}",
                    f"{e.coord_m[2] * 100.0:+.1f}",
                    band_txt,
                )
                for col_offset, text in enumerate(row_vals, start=1):
                    item = QTableWidgetItem(text)
                    item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                    if not e.active:
                        item.setForeground(QColor("#90a4ae"))
                    elif col_offset == 5:
                        item.setForeground(QColor("#1b5e20" if in_band[idx] else "#e65100"))
                    self.elec_table.setItem(idx, col_offset, item)
            if 0 <= self.selected_pad_idx < len(self.electrodes):
                self.elec_table.selectRow(self.selected_pad_idx)
        finally:
            self._syncing_controls = False

        if self.session is None:
            return

        # Clean old sphere actors beyond current count
        for idx in range(MAX_ELECTRODES + 2):
            name = f"elec_sphere_{idx}"
            if idx >= len(self.electrodes):
                try:
                    self.plotter.remove_actor(name)
                except Exception:
                    pass
        try:
            self.plotter.remove_actor("elec_labels")
        except Exception:
            pass

        if self.electrodes:
            coords = np.vstack([e.coord_m for e in self.electrodes])
            in_band = check_electrodes_inside_band(coords, z_m, w_cm)
            labels_txt: List[str] = []
            for idx, e in enumerate(self.electrodes):
                if not e.active:
                    col = "#90a4ae"  # muted inactive pad
                    rad = 0.0060
                    op = 0.38
                    labels_txt.append(f"[{e.name}]")
                else:
                    rad = 0.0085
                    op = 1.0
                    labels_txt.append(e.name)
                    if idx == self.selected_pad_idx:
                        col = "#ffb300"  # selected gold
                    elif ref_mode == "shared_ref" and e.name == ref_name:
                        col = "#d32f2f"  # crimson shared ref
                    elif not in_band[idx]:
                        col = "#ff6d00"  # orange outside strap band
                    else:
                        col = "#00acc1"  # cyan normal active pad
                sphere = pv.Sphere(radius=rad, center=e.coord_m)
                self.plotter.add_mesh(
                    sphere,
                    name=f"elec_sphere_{idx}",
                    color=col,
                    opacity=op,
                    smooth_shading=True,
                    pickable=False,
                    reset_camera=False,
                )
            self.plotter.add_point_labels(
                coords + np.array([[0.0, -0.012, 0.012]]),
                labels_txt,
                name="elec_labels",
                font_size=13,
                bold=True,
                text_color="#111111",
                shape_color="#ffffff",
                shape_opacity=0.75,
                always_visible=True,
                pickable=False,
                reset_camera=False,
            )
        self.plotter.render()

    # ------------------------------------------------------------------
    # Electrode Picking & Preset Actions
    # ------------------------------------------------------------------
    def _next_pad_name(self) -> str:
        existing = {e.name for e in self.electrodes}
        for i in range(1, MAX_ELECTRODES + 3):
            cand = f"E{i}"
            if cand not in existing:
                return cand
        return f"E{len(self.electrodes) + 1}"

    def _on_surface_picked(self, picked_point: Optional[np.ndarray]) -> None:
        if self.session is None or picked_point is None or self._busy_export:
            return
        pt = np.asarray(picked_point, dtype=np.float64).ravel()
        if pt.size != 3 or not np.all(np.isfinite(pt)):
            return

        if self.rb_move_pad.isChecked() and 0 <= self.selected_pad_idx < len(self.electrodes):
            cur_name = self.electrodes[self.selected_pad_idx].name
            self.electrodes[self.selected_pad_idx] = self.session.snap_point_to_placement(pt, cur_name)
        else:
            if len(self.electrodes) >= MAX_ELECTRODES:
                self._set_idle_status(f"Maximum {MAX_ELECTRODES} electrodes reached; delete or move a pad.")
                return
            name = self._next_pad_name()
            self.electrodes.append(self.session.snap_point_to_placement(pt, name))
            self.selected_pad_idx = len(self.electrodes) - 1
            self._preset_bipolar_pairs = None

        self._refresh_electrode_table_and_markers()
        self._trigger_live_evaluation()

    def _on_table_selection_changed(self) -> None:
        if self._syncing_controls:
            return
        row = self.elec_table.currentRow()
        if 0 <= row < len(self.electrodes):
            self.selected_pad_idx = row
            self._refresh_electrode_table_and_markers()

    def _on_table_item_changed(self, item: QTableWidgetItem) -> None:
        if self._syncing_controls or item.column() != 0:
            return
        row = item.row()
        if not (0 <= row < len(self.electrodes)):
            return
        self.electrodes[row].active = item.checkState() == Qt.Checked
        self._refresh_electrode_table_and_markers()
        self._trigger_live_evaluation()

    def _on_load_preset_clicked(self) -> None:
        if self.session is None:
            return
        self._load_preset(self.preset_combo.currentText())

    def _on_load_exported_clicked(self) -> None:
        if self.session is None:
            return
        default_dir = str(SIM_ROOT / "logs")
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Exported Metadata JSON",
            default_dir,
            "Metadata JSON (*metadata.json);;JSON Files (*.json)",
        )
        if not file_path:
            return
        try:
            self.load_exported_layout(file_path)
        except Exception as exc:
            QMessageBox.warning(self, "Load Layout Error", str(exc))

    def load_exported_layout(self, json_path: str | Path) -> None:
        """Restore electrode placements, active states, strap Z/width, and referencing from JSON."""
        if self.session is None:
            return
        loaded = load_exported_layout_metadata(
            json_path, self.session.mesh, self.session._rtol_cache
        )
        self._syncing_controls = True
        try:
            self.electrodes = loaded["electrodes"]
            self._preset_bipolar_pairs = None
            self.selected_pad_idx = 0 if self.electrodes else -1
            z_cm = float(loaded["strap_z_cm"])
            w_cm = float(loaded["strap_width_cm"])
            self.spin_z_cm.setValue(z_cm)
            self.slider_z_cm.setValue(int(round(z_cm * 10)))
            self.spin_width_cm.setValue(w_cm)
            self.slider_width_cm.setValue(int(round(w_cm * 10)))

            idx_mode = self.ref_mode_combo.findData(loaded["referencing_mode"])
            if idx_mode >= 0:
                self.ref_mode_combo.setCurrentIndex(idx_mode)
        finally:
            self._syncing_controls = False

        self._update_strap_band_actor()
        if loaded.get("ref_electrode"):
            idx_ref = self.ref_pad_combo.findText(str(loaded["ref_electrode"]))
            if idx_ref >= 0:
                self._syncing_controls = True
                try:
                    self.ref_pad_combo.setCurrentIndex(idx_ref)
                finally:
                    self._syncing_controls = False
                self._refresh_electrode_table_and_markers()
        self._trigger_live_evaluation()
        self._set_idle_status(f"Restored layout from {Path(json_path).name}")

    def _show_metrics_help_dialog(self) -> None:
        help_txt = (
            "<b>Key Simulator & Transfer Metrics</b><br><br>"
            "<b>κ_3D (3D Condition Number):</b> Ratio σ₁ / σ₃ of ventricular lead-field singular values. "
            "Aim for <b>&lt; 6.0</b> (balanced 3D axes). &gt; 15 means the strap is nearly blind along one direction (often Z).<br><br>"
            "<b>Effective Rank:</b> Spectral entropy across X/Y/Z axes (1.0 = 1D line, 2.0 = flat plane, 3.0 = balanced 3D).<br><br>"
            "<b>X (Left-Right) / Y (Anterior-Posterior) / Z (Superior-Inferior) Shares:</b> Fraction of ventricular sensitivity along each anatomical axis. "
            "Include Z-stagger (~5 cm vertical offset) so Z stays meaningful (~5-15%+) for Lead II / P-waves.<br><br>"
            "<b>Probe-FEM R² vs Dipole R²:</b> Accuracy of linear 8-lead → strap prediction on all 30 regional probes vs a pure far-field dipole; a higher Probe-FEM R² shows near-field proximity benefit.<br><br>"
            "<b>S_geo vs A_energy Heatmap:</b> Geometric proximity % to each heart wall vs actual dynamic beat voltage energy %.<br><br>"
            "<i>Full reference: 04_simulation/METRICS_GUIDE.md</i>"
        )
        QMessageBox.information(self, "ECG Simulator Metrics Guide", help_txt)

    def _load_preset(self, label: str) -> None:
        if self.session is None:
            return
        resolved_label = PRESET_KEY_MAP.get(label, label)
        self.electrodes = self.session.get_preset_placements(resolved_label)
        self.selected_pad_idx = 0 if self.electrodes else -1
        ref_cfg = DEFAULT_PRESET_REFERENCING.get(resolved_label, {})
        self._preset_bipolar_pairs = (
            list(ref_cfg["bipolar_pairs"]) if "bipolar_pairs" in ref_cfg else None
        )
        if "referencing_mode" in ref_cfg:
            idx_mode = self.ref_mode_combo.findData(ref_cfg["referencing_mode"])
            if idx_mode >= 0:
                self._syncing_controls = True
                try:
                    self.ref_mode_combo.setCurrentIndex(idx_mode)
                finally:
                    self._syncing_controls = False
        self._refresh_electrode_table_and_markers()
        if "ref_electrode" in ref_cfg:
            idx_ref = self.ref_pad_combo.findText(str(ref_cfg["ref_electrode"]))
            if idx_ref >= 0:
                self._syncing_controls = True
                try:
                    self.ref_pad_combo.setCurrentIndex(idx_ref)
                finally:
                    self._syncing_controls = False
                self._refresh_electrode_table_and_markers()
        self._trigger_live_evaluation()

    def _on_delete_selected_pad(self) -> None:
        if not (0 <= self.selected_pad_idx < len(self.electrodes)):
            return
        del self.electrodes[self.selected_pad_idx]
        self._preset_bipolar_pairs = None
        self.selected_pad_idx = min(self.selected_pad_idx, len(self.electrodes) - 1)
        self._refresh_electrode_table_and_markers()
        self._trigger_live_evaluation()

    def _on_clear_pads(self) -> None:
        self.electrodes.clear()
        self._preset_bipolar_pairs = None
        self.selected_pad_idx = -1
        self._refresh_electrode_table_and_markers()
        self._trigger_live_evaluation()

    # ------------------------------------------------------------------
    # Control Callbacks
    # ------------------------------------------------------------------
    def _on_params_changed(self) -> None:
        if self._syncing_controls or self.session is None:
            return
        self._refresh_electrode_table_and_markers()
        self._trigger_live_evaluation()

    def _on_rtol_changed(self) -> None:
        if self._syncing_controls or self.session is None:
            return
        self._trigger_live_evaluation()

    def _on_ischemia_slider_changed(self, value: int) -> None:
        self.lbl_isch_val.setText(f"{value / 100.0:.2f}")
        if self._syncing_controls or self.session is None:
            return
        self._param_timer.start()

    def _on_noise_toggle_changed(self, clean: bool) -> None:
        for w in (self.slider_snr, self.chk_bw, self.chk_ma, self.chk_em, self.btn_reseed):
            w.setEnabled(not clean)
        if self._syncing_controls or self.session is None:
            return
        self._apply_noise_update()

    def _on_snr_slider_changed(self, value: int) -> None:
        self.lbl_snr_val.setText(f"{value} dB")
        if self._syncing_controls or self.session is None:
            return
        self._noise_timer.start()

    def _on_reseed_noise(self) -> None:
        self.noise_seed += 1
        if self._syncing_controls or self.session is None:
            return
        self._apply_noise_update()

    def _apply_noise_update(self) -> None:
        """Instant noise-only refresh in <10 ms without touching FEM solves or TMP beat tensor U."""
        if self.session is None or self.last_snapshot is None:
            self._trigger_live_evaluation()
            return
        params = self._current_eval_params()
        # Only fast-path if snapshot already matches active referencing & pathology
        if (
            self.last_snapshot.pathology != params["pathology"]
            or not np.isclose(self.last_snapshot.ischemia_severity, params["ischemia_severity"], atol=1e-3)
            or self.last_snapshot.referencing_mode != params["referencing_mode"]
        ):
            self._trigger_live_evaluation()
            return
        snap = self.session.reapply_noise(
            self.last_snapshot,
            noise_clean=params["noise_clean"],
            snr_db=params["snr_db"],
            noise_weights=params["noise_weights"],
            noise_seed=params["noise_seed"],
        )
        self.last_snapshot = snap
        self._redraw_ecg_plot(snap)
        noise_txt = "Clean OFF" if snap.noise_clean else f"nstdb SNR={snap.snr_db:.0f} dB"
        n_active = sum(1 for e in self.electrodes if e.active)
        self._set_idle_status(
            f"Ready | {n_active}/{len(self.electrodes)} pads active, {len(snap.channel_names)} ch "
            f"({snap.referencing_mode}) | {snap.pathology} (sev={snap.ischemia_severity:.2f}) | {noise_txt}"
        )

    # ------------------------------------------------------------------
    # Non-Blocking Live Evaluation & Background FEM Solves
    # ------------------------------------------------------------------
    def _resolve_active_bipolar_pairs(
        self,
        active_pads: Sequence[ElectrodePlacement],
        ref_mode: str,
    ) -> Optional[List[Tuple[str, str]]]:
        """Return preset spanning-tree bipolar pairs only while all preset pads remain active."""
        if ref_mode != "bipolar" or not self._preset_bipolar_pairs:
            return None
        active_names = {e.name for e in active_pads}
        pair_names = {nm for pair in self._preset_bipolar_pairs for nm in pair}
        if pair_names == active_names:
            return list(self._preset_bipolar_pairs)
        return None

    def _current_eval_params(self) -> Dict[str, Any]:
        rtol = float(self.rtol_combo.currentData())
        ref_mode = str(self.ref_mode_combo.currentData())
        active_pads = [e for e in self.electrodes if e.active]
        ref_name = self.ref_pad_combo.currentText() or (
            active_pads[0].name if active_pads else None
        )
        noise_weights = {
            "bw": 1.0 if self.chk_bw.isChecked() else 0.0,
            "ma": 1.0 if self.chk_ma.isChecked() else 0.0,
            "em": 1.0 if self.chk_em.isChecked() else 0.0,
        }
        return {
            "referencing_mode": ref_mode,
            "ref_electrode": ref_name,
            "bipolar_pairs": self._resolve_active_bipolar_pairs(active_pads, ref_mode),
            "pathology": self.pathology_combo.currentText(),
            "ischemia_severity": self.slider_isch.value() / 100.0,
            "noise_clean": self.chk_clean_noise.isChecked(),
            "snr_db": float(self.slider_snr.value()),
            "noise_weights": noise_weights,
            "noise_seed": self.noise_seed,
            "rtol": rtol,
        }

    def _trigger_live_evaluation(self) -> None:
        if self.session is None:
            return
        active_pads = [e for e in self.electrodes if e.active]
        if len(active_pads) < 2:
            self.last_snapshot = None
            self._clear_live_displays("Keep at least 2 active electrodes enabled on the torso.")
            return

        if self._busy_solve or self._busy_export:
            self._pending_solve = True
            return

        params = self._current_eval_params()
        node_ids = [e.node_id for e in active_pads]
        missing = self.session.uncached_node_ids(node_ids, rtol=params["rtol"])
        need_beat = self.session.needs_beat_rebuild(
            params["pathology"], params["ischemia_severity"]
        )

        if not missing and not need_beat:
            # Fast synchronous memory/disk evaluation (< 150 ms)
            try:
                snap = self.session.evaluate_live(self.electrodes, **params)
                self._apply_live_snapshot(snap)
            except Exception as exc:
                self._set_idle_status(f"Evaluation error: {exc}")
            return

        # Background QThread solve &/or beat rebuild -> 3D viewport stays 100% responsive!
        self._busy_solve = True
        electrodes_copy = [
            ElectrodePlacement(e.name, e.node_id, e.coord_m.copy(), e.rtol_solved, e.active)
            for e in self.electrodes
        ]
        if missing:
            self._set_busy_status(
                f"Solving {len(missing)} uncached skin node(s) in background...", 0, len(missing)
            )
        else:
            self._set_busy_status(f"Simulating {params['pathology']} waveform...", 0, 0)

        def _bg_solve_and_eval(worker: _FunctionWorker) -> LiveEvalSnapshot:
            assert self.session is not None
            if missing:
                self.session.ensure_nodes_solved(
                    [e.node_id for e in electrodes_copy if e.active],
                    rtol=params["rtol"],
                    progress_cb=worker.emit_progress,
                )
                worker.emit_progress(f"Computing live metrics ({params['pathology']})...", 0, 0)
            return self.session.evaluate_live(electrodes_copy, **params)

        worker = _FunctionWorker(_bg_solve_and_eval)
        worker.progress_msg.connect(self._set_busy_status)
        worker.finished_ok.connect(self._on_bg_eval_done)
        worker.failed.connect(self._on_worker_error)
        self._workers.append(worker)
        worker.start()

    def _on_bg_eval_done(self, snap: LiveEvalSnapshot) -> None:
        self._busy_solve = False
        if self.session is not None:
            for e in self.electrodes:
                e.rtol_solved = self.session._rtol_cache.get(e.node_id, e.rtol_solved)
        self._apply_live_snapshot(snap)
        if self._pending_solve:
            self._pending_solve = False
            self._trigger_live_evaluation()

    def _apply_live_snapshot(self, snap: LiveEvalSnapshot) -> None:
        self.last_snapshot = snap
        self._refresh_electrode_table_and_markers()
        orth = snap.orthogonality

        k3 = orth.kappa_3d
        k3_color = "#1b5e20" if k3 < 6.0 else ("#e65100" if k3 < 15.0 else "#b71c1c")
        self.lbl_kappa_3d.setStyleSheet(f"color: {k3_color}; font-weight: bold;")
        self.lbl_kappa_3d.setText(f"κ_3D: {k3:.2f}")
        self.lbl_kappa_2d.setText(f"κ_2D: {orth.kappa_2d:.2f}")
        self.lbl_eff_rank.setText(f"Eff Rank: {orth.effective_rank:.3f} / 3.0")
        self.lbl_probe_r2.setText(f"Probe-FEM R²: {snap.probe_fem_r2:.4f}")
        self.lbl_dipole_r2.setText(f"Dipole R²: {snap.dipole_r2:.4f}")

        for ax_lbl in ANATOMICAL_AXIS_LABELS:
            pct = 100.0 * orth.axis_energy_share[ax_lbl]
            self.axis_bars[ax_lbl].setValue(int(round(min(max(pct, 0.0), 100.0))))
            self.axis_pct_labels[ax_lbl].setText(f"{pct:.1f}%")

        corr_parts = [
            f"{cname} → {lead} (r={r_val:+.2f})"
            for cname, lead, r_val in snap.top_clinical_leads
        ]
        self.lbl_top_corrs.setText("<b>Best Clinical Lead Matches:</b> " + " | ".join(corr_parts))

        self._redraw_ecg_plot(snap)
        self._redraw_heatmap()

        noise_txt = "Clean OFF" if snap.noise_clean else f"nstdb SNR={snap.snr_db:.0f} dB"
        n_active = sum(1 for e in self.electrodes if e.active)
        self._set_idle_status(
            f"Ready | {n_active}/{len(self.electrodes)} pads active, {len(snap.channel_names)} ch ({snap.referencing_mode}) "
            f"| {snap.pathology} (sev={snap.ischemia_severity:.2f}) | {noise_txt}"
        )

    def _clear_live_displays(self, reason: str) -> None:
        self.lbl_kappa_3d.setText("κ_3D: —")
        self.lbl_kappa_3d.setStyleSheet("")
        self.lbl_kappa_2d.setText("κ_2D: —")
        self.lbl_eff_rank.setText("Eff Rank: —")
        self.lbl_probe_r2.setText("Probe-FEM R²: —")
        self.lbl_dipole_r2.setText("Dipole R²: —")
        for ax_lbl in ANATOMICAL_AXIS_LABELS:
            self.axis_bars[ax_lbl].setValue(0)
            self.axis_pct_labels[ax_lbl].setText("0.0%")
        self.lbl_top_corrs.setText(f"Clinical Lead Matches: {reason}")
        self._ecg_cache_sig = None
        self._ecg_ax = None
        self._ecg_clean_lines.clear()
        self._ecg_disp_lines.clear()
        self._heat_cache_sig = None
        self._heat_ax = None
        self._heat_im = None
        self._heat_texts.clear()
        self.ecg_canvas.fig.clear()
        self.ecg_canvas.draw_idle()
        self.heat_canvas.fig.clear()
        self.heat_canvas.draw_idle()
        self._set_idle_status(reason)

    def _redraw_ecg_plot(self, snap: LiveEvalSnapshot) -> None:
        t_ms = snap.t * 1e3
        clean = snap.strap_ecg_clean_mv
        disp = snap.strap_ecg_display_mv
        n_ch = len(snap.channel_names)
        span = max(float(np.ptp(clean)), 0.8)
        step = 1.25 * span
        offsets = np.arange(n_ch, dtype=np.float64)[::-1] * step
        noise_tag = "Clean (OFF)" if snap.noise_clean else f"MIT-BIH nstdb SNR={snap.snr_db:.0f} dB"
        title_str = f"{snap.pathology} (sev={snap.ischemia_severity:.2f}) | {noise_tag}"
        sig = (tuple(snap.channel_names), bool(snap.noise_clean))

        if sig == self._ecg_cache_sig and self._ecg_ax is not None and len(self._ecg_disp_lines) == n_ch:
            ax = self._ecg_ax
            for i in range(n_ch):
                off = offsets[i]
                if not snap.noise_clean and i < len(self._ecg_clean_lines):
                    self._ecg_clean_lines[i].set_ydata(clean[i] + off)
                self._ecg_disp_lines[i].set_ydata(disp[i] + off)
            ax.set_yticks(offsets)
            y_lo = min(float(disp[-1].min()), float(clean[-1].min())) - 0.12 * span
            y_hi = float(offsets[0]) + max(float(disp[0].max()), float(clean[0].max())) + 0.12 * span
            if y_hi > y_lo:
                ax.set_ylim(y_lo, y_hi)
            ax.set_title(title_str, fontsize=10, fontweight="bold")
            self.ecg_canvas.draw_idle()
            return

        fig = self.ecg_canvas.fig
        fig.clear()
        ax = fig.add_subplot(111)
        self._ecg_ax = ax
        self._ecg_clean_lines = []
        self._ecg_disp_lines = []
        yticks = []
        ylabels = []
        for i, cname in enumerate(snap.channel_names):
            off = offsets[i]
            yticks.append(off)
            ylabels.append(cname)
            if snap.noise_clean:
                (ln_d,) = ax.plot(t_ms, disp[i] + off, color="#1565c0", lw=1.45)
                self._ecg_disp_lines.append(ln_d)
            else:
                (ln_c,) = ax.plot(
                    t_ms, clean[i] + off, color="#78909c", ls="--", lw=1.0, alpha=0.85, label="Clean" if i == 0 else None
                )
                (ln_d,) = ax.plot(
                    t_ms, disp[i] + off, color="#00695c", lw=1.35, label="Noisy" if i == 0 else None
                )
                self._ecg_clean_lines.append(ln_c)
                self._ecg_disp_lines.append(ln_d)

        ax.set_yticks(yticks)
        ax.set_yticklabels(ylabels, fontsize=9, fontweight="bold")
        ax.set_xlabel("Time (ms)", fontsize=9)
        ax.set_ylabel("Offset Channels (mV)", fontsize=9)
        ax.set_xlim(0.0, 1000.0)
        ax.grid(True, alpha=0.25)
        ax.set_title(title_str, fontsize=10, fontweight="bold")
        if not snap.noise_clean:
            ax.legend(fontsize=8, loc="upper right")
        fig.tight_layout(pad=0.8)
        self._ecg_cache_sig = sig
        self.ecg_canvas.draw_idle()

    def _redraw_heatmap(self) -> None:
        snap = self.last_snapshot
        if snap is None:
            return
        use_energy = self.heatmap_metric_combo.currentIndex() == 1
        mat = snap.A_energy_pct if use_energy else snap.S_geo_pct
        title = (
            "Dynamic Beat Energy Attribution A_energy (%)"
            if use_energy
            else "Geometric Proximity Sensitivity S_geo (%)"
        )
        n_ch = len(snap.channel_names)
        vmax = max(float(mat.max()), 1.0)

        if self._heat_cache_sig == n_ch and self._heat_im is not None and self._heat_ax is not None:
            self._heat_im.set_data(mat)
            self._heat_im.set_clim(0.0, vmax)
            self._heat_ax.set_yticklabels(snap.channel_names, fontsize=8.5, fontweight="bold")
            for r in range(mat.shape[0]):
                for c in range(mat.shape[1]):
                    val = mat[r, c]
                    txt = self._heat_texts[r][c]
                    txt.set_text(f"{val:.1f}%")
                    txt.set_color("white" if val > 0.55 * vmax else "black")
            self._heat_ax.set_title(title, fontsize=9.5, fontweight="bold")
            self.heat_canvas.draw_idle()
            return

        fig = self.heat_canvas.fig
        fig.clear()
        ax = fig.add_subplot(111)
        im = ax.imshow(mat, aspect="auto", cmap="YlOrRd", vmin=0.0, vmax=vmax)
        ax.set_yticks(np.arange(n_ch))
        ax.set_yticklabels(snap.channel_names, fontsize=8.5, fontweight="bold")
        ax.set_xticks(np.arange(len(HEART_REGION_NAMES)))
        ax.set_xticklabels(HEART_REGION_NAMES, rotation=28, ha="right", fontsize=8)
        texts: List[List[Any]] = []
        for r in range(mat.shape[0]):
            row_texts: List[Any] = []
            for c in range(mat.shape[1]):
                val = mat[r, c]
                row_texts.append(
                    ax.text(
                        c,
                        r,
                        f"{val:.1f}%",
                        ha="center",
                        va="center",
                        fontsize=7.2,
                        color="white" if val > 0.55 * vmax else "black",
                    )
                )
            texts.append(row_texts)
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
        fig.tight_layout(pad=0.7)
        self._heat_cache_sig = n_ch
        self._heat_ax = ax
        self._heat_im = im
        self._heat_texts = texts
        self.heat_canvas.draw_idle()

    # ------------------------------------------------------------------
    # Export Pipeline (Background QThread with Optional 1e-10 Re-Solve)
    # ------------------------------------------------------------------
    def _on_export_clicked(self) -> None:
        if self.session is None or self._busy_solve or self._busy_export:
            return
        active_pads = [e for e in self.electrodes if e.active]
        if len(active_pads) < 2:
            QMessageBox.warning(
                self, "Export Unavailable", "Keep at least 2 active electrodes enabled before exporting."
            )
            return

        default_dir = str(SIM_ROOT / "logs" / "desktop_exports")
        chosen_dir = QFileDialog.getExistingDirectory(
            self, "Select Parent Directory for Auto-Named Export Folder", default_dir
        )
        if not chosen_dir:
            return

        self._busy_export = True
        self._set_controls_enabled(False)
        params = self._current_eval_params()
        full_1e10 = self.chk_export_1e10.isChecked()
        include_slips = self.chk_export_slips.isChecked()
        strap_z_cm = float(self.spin_z_cm.value())
        strap_width_cm = float(self.spin_width_cm.value())
        electrodes_copy = [
            ElectrodePlacement(e.name, e.node_id, e.coord_m.copy(), e.rtol_solved, e.active)
            for e in self.electrodes
        ]
        layout_slug = self.preset_combo.currentText().split("(")[0].strip().lower().replace(" ", "_")

        def _bg_export(worker: _FunctionWorker) -> Dict[str, Any]:
            assert self.session is not None
            return self.session.run_full_export(
                output_dir=chosen_dir,
                electrodes=electrodes_copy,
                referencing_mode=params["referencing_mode"],
                ref_electrode=params["ref_electrode"],
                bipolar_pairs=params["bipolar_pairs"],
                ischemia_severity=params["ischemia_severity"],
                interactive_rtol=params["rtol"],
                full_precision_1e10=full_1e10,
                include_slips=include_slips,
                layout_name=layout_slug or "custom_strap",
                auto_subfolder=True,
                strap_z_cm=strap_z_cm,
                strap_width_cm=strap_width_cm,
                progress_cb=worker.emit_progress,
            )

        self._set_busy_status("Starting export bundle...", 0, 100)
        worker = _FunctionWorker(_bg_export)
        worker.progress_msg.connect(self._set_busy_status)
        worker.finished_ok.connect(self._on_export_done)
        worker.failed.connect(self._on_worker_error)
        self._workers.append(worker)
        worker.start()

    def _on_export_done(self, summary: Dict[str, Any]) -> None:
        self._busy_export = False
        self._set_controls_enabled(True)
        res = summary["clean_result"]
        if self.session is not None:
            for e in self.electrodes:
                e.rtol_solved = self.session._rtol_cache.get(e.node_id, e.rtol_solved)
        self._refresh_electrode_table_and_markers()
        self._set_idle_status(
            f"Export complete to {summary['output_dir']} | Held-out R²={res.heldout_forward_r2:.4f}"
        )

        slip_n = len(summary.get("slip_variants", []))
        msg = (
            f"Exported clean base, stress beats, and {slip_n} slip variant(s) to:\n"
            f"{summary['output_dir']}\n\n"
            f"Solve rtol: {summary['export_rtol']:.0e}\n"
            f"Clean Base T_probes,8 (alpha=1e-2) Held-Out R²: {res.heldout_probes_ui_r2:.4f} "
            f"(NRMSE={res.heldout_probes_ui_nrmse:.4f})\n"
            f"Clean Base T_fem_8 Held-Out R²: {res.heldout_forward_r2:.4f} (NRMSE={res.heldout_forward_nrmse:.4f})\n"
            f"Inverse Strap->8 Held-Out R²: {res.heldout_inverse_r2:.4f}\n"
            f"κ_3D: {res.orthogonality.kappa_3d:.2f}"
        )
        QMessageBox.information(self, "Export Complete", msg)

    def _on_worker_error(self, trace_str: str) -> None:
        self._busy_solve = False
        self._busy_export = False
        self._pending_solve = False
        self._set_controls_enabled(True)
        self._set_idle_status("Background task failed (see details).")
        QMessageBox.critical(self, "Simulation Error", trace_str[-1500:])

    def _set_controls_enabled(self, enabled: bool) -> None:
        for w in (
            self.preset_combo,
            self.btn_load_preset,
            self.btn_load_exported,
            self.btn_del_pad,
            self.btn_clear_pads,
            self.ref_mode_combo,
            self.pathology_combo,
            self.slider_isch,
            self.chk_clean_noise,
            self.rtol_combo,
            self.btn_export,
        ):
            w.setEnabled(enabled)
        if enabled:
            active_pads = [e for e in self.electrodes if e.active]
            self.ref_pad_combo.setEnabled(
                self.ref_mode_combo.currentData() == "shared_ref" and len(active_pads) > 0
            )
            clean = self.chk_clean_noise.isChecked()
            for w in (self.slider_snr, self.chk_bw, self.chk_ma, self.chk_em, self.btn_reseed):
                w.setEnabled(not clean)

    def closeEvent(self, event) -> None:  # noqa: N802
        """Cleanly shut down timers, background QThreads, and PyVista VTK OpenGL context."""
        for tmr in (self._band_timer, self._param_timer, self._noise_timer):
            tmr.stop()
        for w in self._workers:
            if w.isRunning():
                w.wait(2000)
        try:
            self.plotter.close()
        except Exception:
            pass
        super().closeEvent(event)


def main(argv: Optional[List[str]] = None) -> int:
    """Launch the interactive PyVista/PyQt5 ECG Chest-Strap Simulation Studio."""
    parser = argparse.ArgumentParser(description="Interactive 3D Chest-Strap ECG Simulator")
    parser.add_argument(
        "--preset",
        choices=tuple(PRESET_KEY_MAP.keys()),
        default="subpectoral",
        help="Initial electrode strap preset",
    )
    parser.add_argument(
        "--screenshot",
        type=str,
        default=None,
        help="Save a desktop window preview screenshot to PNG path and exit cleanly",
    )
    parser.add_argument(
        "--sync-init",
        action="store_true",
        help="Initialize FEM session synchronously before showing main window",
    )
    args = parser.parse_args(argv)

    app = QApplication.instance() or QApplication(sys.argv)
    win = ECGStrapDesktopApp(
        preset_key=args.preset,
        sync_init=args.sync_init or bool(args.screenshot),
    )
    win.show()

    if args.screenshot:
        out_path = Path(args.screenshot)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(8):
            app.processEvents()
        win.plotter.render()
        app.processEvents()
        win.grab().save(str(out_path))
        win.close()
        return 0

    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
