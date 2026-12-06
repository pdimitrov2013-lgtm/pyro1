import os
import re
import sys
import csv
import json
import copy
from collections import Counter
from datetime import datetime
from dataclasses import dataclass
from typing import Tuple, List, Dict, Optional

import numpy as np
import librosa
import serial
from serial.tools.list_ports import comports

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QGridLayout, QPushButton, QLabel, QFileDialog, QMessageBox,
    QSpinBox, QDoubleSpinBox, QTableWidget, QTableWidgetItem,
    QHeaderView, QGroupBox, QScrollBar, QCheckBox, QComboBox, QDialog,
    QLineEdit, QListWidget, QListWidgetItem, QColorDialog, QSizePolicy,
    QAbstractItemView
)
from PyQt6.QtCore import (
    Qt, QTimer, QUrl, pyqtSignal, QElapsedTimer, QItemSelectionModel, QRectF
)
from PyQt6.QtGui import (
    QPainter, QColor, QPen, QFont, QMouseEvent, QWheelEvent,
    QShortcut, QKeySequence, QPainterPath, QLinearGradient, QImage
)
from PyQt6.QtMultimedia import QMediaPlayer, QAudioOutput

MODULES_COUNT = 15
CHANNELS_PER_MODULE = 192
MAX_PREFIRE = 30.0
DURATION_CONSTANT = 0.5
DEFAULT_TIMELINE_DURATION = 60.0
DEFAULT_GROUP_COLOR = "#facc15"
MAX_LATE_FIRE_SECONDS = 0.5
DEFAULT_BAUDRATE = 9600

ARROW_STEP_FINE = 0.05
ARROW_STEP_COARSE = 0.5
MARKER_COLOR = "#60a5fa"
MARKER_EVENT_LINK_TOLERANCE = 0.15

# View modes
VIEW_MODES = [
    ("Вълна (контур)", "waveform"),
    ("Envelope (само отгоре)", "envelope"),
    ("Вълна + Beat grid", "waveform_beats"),
    ("Спектрограма", "spectrogram"),
    ("Bars", "bars"),
    ("Стерео (L/R)", "stereo"),
    ("Onset маркери", "onset"),
    ("Цветове по честота", "colored_freq"),
]

DEFAULT_CONFIG = {
    "hardware": {
        "simulation": True,
        "modules": [
            {"id": i, "baudrate": DEFAULT_BAUDRATE, "port": None}
            for i in range(1, MODULES_COUNT + 1)
        ],
    }
}

CONFIG_FILE = "pyro_config.json"
CATALOG_FILE = "pyro_catalog.json"


def load_config(path: str = CONFIG_FILE) -> dict:
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and "hardware" in data:
                return data
        except Exception as e:
            print(f"[CONFIG] Грешка при четене: {e}")
    return copy.deepcopy(DEFAULT_CONFIG)


# ----------------------------------------------------------------------
# Audio (with visualization data)
# ----------------------------------------------------------------------
class AudioProcessor:
    def __init__(self, sample_rate: int = 44100):
        self.sample_rate = sample_rate

    def load_audio(self, file_path: str) -> Tuple[np.ndarray, float]:
        try:
            y, sr = librosa.load(file_path, sr=self.sample_rate)
            return y, librosa.get_duration(y=y, sr=sr)
        except Exception as e:
            raise RuntimeError(f"Грешка при зареждане на аудио: {str(e)}") from e

    def load_audio_stereo(self, file_path: str) -> np.ndarray:
        try:
            y, sr = librosa.load(file_path, sr=self.sample_rate, mono=False)
            if y.ndim == 1:
                y = np.stack([y, y])
            return y
        except Exception as e:
            print(f"[AUDIO] Стерео грешка: {e}")
            return None

    def detect_beats(self, y: np.ndarray) -> List[float]:
        try:
            result = librosa.beat.beat_track(y=y, sr=self.sample_rate)
            beats = result[1] if isinstance(result, tuple) else result
            return librosa.frames_to_time(beats, sr=self.sample_rate).tolist()
        except Exception as e:
            print(f"[AUDIO] Beat detect грешка: {e}")
            return []

    def detect_onsets(self, y: np.ndarray) -> List[float]:
        try:
            onset_frames = librosa.onset.onset_detect(
                y=y, sr=self.sample_rate, backtrack=False
            )
            return librosa.frames_to_time(
                onset_frames, sr=self.sample_rate
            ).tolist()
        except Exception as e:
            print(f"[AUDIO] Onset detect грешка: {e}")
            return []

    def compute_stereo_peaks(self, y_stereo: np.ndarray, num_bins: int = 50000):
        if y_stereo is None or y_stereo.shape[0] < 2:
            return np.array([]), np.array([])
        left = y_stereo[0]
        right = y_stereo[1]
        n = min(num_bins, len(left))
        left_chunks = np.array_split(left, n)
        right_chunks = np.array_split(right, n)
        left_peaks = np.array([
            np.max(np.abs(c)) if len(c) > 0 else 0 for c in left_chunks
        ])
        right_peaks = np.array([
            np.max(np.abs(c)) if len(c) > 0 else 0 for c in right_chunks
        ])
        mv = max(left_peaks.max(), right_peaks.max(), 0.001)
        return left_peaks / mv, right_peaks / mv

    def compute_spectrogram_image(
        self, y: np.ndarray, width: int = 2000, height: int = 256
    ) -> Optional[QImage]:
        try:
            print("[VIZ] Изчисляване на спектрограма...")
            if self.sample_rate > 22050:
                y_stft = librosa.resample(
                    y, orig_sr=self.sample_rate, target_sr=22050
                )
            else:
                y_stft = y
            S = np.abs(librosa.stft(y_stft, n_fft=2048, hop_length=1024))
            S_db = librosa.amplitude_to_db(S, ref=np.max)
            S_norm = (S_db - S_db.min()) / max(0.001, S_db.max() - S_db.min())

            n_freq, n_time = S_norm.shape
            t_indices = np.linspace(0, n_time - 1, width).astype(int)
            S_resampled = S_norm[:, t_indices]
            f_indices = np.linspace(0, n_freq - 1, height).astype(int)
            S_final = S_resampled[f_indices, :]
            S_final = S_final[::-1, :]

            positions = np.array([0.0, 0.3, 0.6, 0.85, 1.0])
            r = np.interp(S_final, positions, [14, 30, 6, 250, 239]).astype(np.uint8)
            g = np.interp(S_final, positions, [17, 58, 182, 204, 68]).astype(np.uint8)
            b = np.interp(S_final, positions, [22, 138, 212, 21, 68]).astype(np.uint8)
            a = np.full_like(r, 255, dtype=np.uint8)
            rgba = np.stack([r, g, b, a], axis=-1)
            data = np.ascontiguousarray(rgba)
            img = QImage(
                data.tobytes(), width, height, width * 4,
                QImage.Format.Format_RGBA8888
            )
            img = img.copy()
            print(f"[VIZ] Спектрограма готова: {width}x{height}")
            return img
        except Exception as e:
            print(f"[VIZ] Спектрограма грешка: {e}")
            return None

    def compute_freq_colors(
        self, y: np.ndarray, num_bins: int
    ) -> List[QColor]:
        try:
            if self.sample_rate > 22050:
                y_stft = librosa.resample(
                    y, orig_sr=self.sample_rate, target_sr=22050
                )
                sr_stft = 22050
            else:
                y_stft = y
                sr_stft = self.sample_rate
            S = np.abs(librosa.stft(y_stft, n_fft=2048, hop_length=512))
            dom_bin = S.argmax(axis=0)
            dom_freq = dom_bin * sr_stft / 2048.0
            n_time = S.shape[1]
            t_indices = np.linspace(0, n_time - 1, num_bins).astype(int)
            freqs = dom_freq[t_indices]
            colors = []
            for f in freqs:
                if f < 250:
                    colors.append(QColor("#ef4444"))
                elif f < 2000:
                    colors.append(QColor("#22c55e"))
                else:
                    colors.append(QColor("#3b82f6"))
            return colors
        except Exception as e:
            print(f"[VIZ] Freq colors грешка: {e}")
            return []


# ----------------------------------------------------------------------
# Hardware
# ----------------------------------------------------------------------
class HardwareInterface:
    def __init__(self, config: dict):
        self.config = config
        self.simulation = bool(config.get("simulation", True))
        self.connections: Dict[int, serial.Serial] = {}
        self.module_status: Dict[int, str] = {}
        self.initialize_hardware()

    def initialize_hardware(self):
        for module in self.config.get("modules", []):
            mid = module["id"]
            if self.simulation:
                self.module_status[mid] = "simulated"
                continue
            port = module.get("port") or self._guess_port(mid)
            if not port:
                self.module_status[mid] = "missing"
                continue
            try:
                conn = serial.Serial(
                    port=port,
                    baudrate=module.get("baudrate", DEFAULT_BAUDRATE),
                    timeout=0.1,
                )
                self.connections[mid] = conn
                self.module_status[mid] = "connected"
            except Exception as e:
                self.module_status[mid] = "missing"
                print(f"[HW] Модул {mid} ({port}): {e}")

    def _guess_port(self, module_id: int) -> Optional[str]:
        pattern = re.compile(rf"\bMOD{module_id}\b", re.IGNORECASE)
        for port in comports():
            desc = port.description or ""
            if pattern.search(desc):
                return port.device
        return None

    def send_fire_command(self, module: int, channel: int, duration: float) -> str:
        if self.simulation or module not in self.connections:
            print(f"[Симулация] FIRE -> M{module}:C{channel} {duration}s")
            return "simulated"
        try:
            self.connections[module].write(
                f"FIRE {module}:{channel}:{duration}\n".encode()
            )
            return "sent"
        except serial.SerialException as e:
            print(f"[HW ERROR] Модул {module}: {e}")
            self.module_status[module] = "error"
            try:
                self.connections[module].close()
            except Exception:
                pass
            self.connections.pop(module, None)
            return "failed"

    def emergency_stop(self):
        if self.simulation or not self.connections:
            print("[Симулация] EMERGENCY_STOP -> всички модули")
            return
        for mid, conn in list(self.connections.items()):
            try:
                conn.write(b"EMERGENCY_STOP\n")
                conn.flush()
            except Exception as e:
                print(f"[HW ERROR] Emergency stop {mid}: {e}")

    def close(self):
        for conn in self.connections.values():
            try:
                conn.close()
            except Exception:
                pass
        self.connections.clear()


# ----------------------------------------------------------------------
# Catalog
# ----------------------------------------------------------------------
@dataclass
class CatalogGroup:
    name: str
    color: str = DEFAULT_GROUP_COLOR


@dataclass
class CatalogItem:
    name: str
    prefire: float
    duration: float = DURATION_CONSTANT
    group: str = ""


class CatalogManager:
    def __init__(self, file_path: str = CATALOG_FILE):
        self.file_path = file_path
        self.groups: List[CatalogGroup] = []
        self.items: List[CatalogItem] = []
        self.load()

    def load(self):
        if os.path.exists(self.file_path):
            try:
                with open(self.file_path, encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, list):
                    self.groups = []
                    self.items = [
                        CatalogItem(
                            name=d["name"],
                            prefire=float(d.get("prefire", 0.0)),
                            duration=DURATION_CONSTANT, group="",
                        ) for d in data
                    ]
                    self.save()
                elif isinstance(data, dict):
                    self.groups = [
                        CatalogGroup(
                            name=g["name"],
                            color=g.get("color", DEFAULT_GROUP_COLOR),
                        ) for g in data.get("groups", [])
                    ]
                    self.items = [
                        CatalogItem(
                            name=d["name"],
                            prefire=float(d.get("prefire", 0.0)),
                            duration=DURATION_CONSTANT,
                            group=d.get("group", ""),
                        ) for d in data.get("items", [])
                    ]
                return
            except Exception as e:
                print(f"[CATALOG] Повреден файл ({e}), зареждам defaults.")

        self.groups = [
            CatalogGroup("Фонтани", "#facc15"),
            CatalogGroup("Комети", "#f97316"),
            CatalogGroup("Римски свещи", "#ef4444"),
            CatalogGroup("Батерии", "#a855f7"),
            CatalogGroup("Снаряди", "#06b6d4"),
        ]
        self.items = [
            CatalogItem("Фонтан (моментален)", 0.0, group="Фонтани"),
            CatalogItem("Комета / Мина", 0.35, group="Комети"),
            CatalogItem("Римска свещ 30мм", 0.80, group="Римски свещи"),
            CatalogItem("Батерия 25 изстрела", 1.20, group="Батерии"),
            CatalogItem('Снаряд 3" (Shell 75mm)', 2.40, group="Снаряди"),
            CatalogItem('Снаряд 4" (Shell 100mm)', 3.10, group="Снаряди"),
        ]
        self.save()

    def save(self):
        data = {
            "groups": [{"name": g.name, "color": g.color} for g in self.groups],
            "items": [
                {
                    "name": i.name,
                    "prefire": round(i.prefire, 3),
                    "duration": DURATION_CONSTANT,
                    "group": i.group,
                } for i in self.items
            ],
        }
        try:
            with open(self.file_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=4, ensure_ascii=False)
        except Exception as e:
            print(f"[CATALOG] Не може да се запише: {e}")

    def get_group_color(self, group_name: str) -> str:
        for g in self.groups:
            if g.name == group_name:
                return g.color
        return DEFAULT_GROUP_COLOR

    def get_color_for_article(self, article_name: str) -> str:
        for item in self.items:
            if item.name == article_name:
                return self.get_group_color(item.group)
        return DEFAULT_GROUP_COLOR


# ----------------------------------------------------------------------
# Quick article popup
# ----------------------------------------------------------------------
class QuickArticlePopup(QDialog):
    def __init__(self, catalog: CatalogManager, target_time: float, parent=None):
        super().__init__(parent)
        self.catalog = catalog
        self.selected_item: Optional[CatalogItem] = None
        self.setWindowTitle(f"Избор на артикул за ефект в {target_time:.2f} сек.")
        self.resize(460, 380)
        layout = QVBoxLayout(self)

        lbl = QLabel(
            f"Време на ЕФЕКТА (визуален пик): {target_time:.2f} сек.\n"
            f"FIRE командата ще се изпрати по-рано с 'Prefire' секунди."
        )
        lbl.setStyleSheet("font-weight: bold; color: #00aaee;")
        layout.addWidget(lbl)

        self.search_box = QLineEdit()
        self.search_box.setPlaceholderText("Търси артикул...")
        self.search_box.textChanged.connect(self.filter_list)
        self.search_box.returnPressed.connect(self.confirm_selection)
        layout.addWidget(self.search_box)

        self.list_widget = QListWidget()
        self.list_widget.itemDoubleClicked.connect(self.confirm_selection)
        layout.addWidget(self.list_widget)

        btns = QHBoxLayout()
        btn_ok = QPushButton("Постави (Enter)")
        btn_ok.setStyleSheet("background: #2e7d32; color: white; font-weight: bold;")
        btn_ok.clicked.connect(self.confirm_selection)
        btn_cancel = QPushButton("Отказ (Esc)")
        btn_cancel.clicked.connect(self.reject)
        btns.addWidget(btn_ok)
        btns.addWidget(btn_cancel)
        layout.addLayout(btns)

        self.filter_list("")
        self.list_widget.setFocus()

    def filter_list(self, text: str):
        self.list_widget.clear()
        query = text.strip().lower()
        for item in self.catalog.items:
            if query in item.name.lower():
                grp = item.group or "(без група)"
                color = self.catalog.get_group_color(item.group)
                lw = QListWidgetItem(
                    f"● {item.name}   [{grp} | Prefire: {item.prefire:.2f}с]"
                )
                lw.setForeground(QColor(color))
                lw.setData(Qt.ItemDataRole.UserRole, item)
                self.list_widget.addItem(lw)
        if self.list_widget.count() > 0:
            self.list_widget.setCurrentRow(0)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.confirm_selection()
        else:
            super().keyPressEvent(event)

    def confirm_selection(self):
        cur = self.list_widget.currentItem()
        if cur is not None:
            self.selected_item = cur.data(Qt.ItemDataRole.UserRole)
            self.accept()


# ----------------------------------------------------------------------
# Catalog helper tables (drag & drop)
# ----------------------------------------------------------------------
class _DragItemsTable(QTableWidget):
    def __init__(self, dialog, rows, cols):
        super().__init__(rows, cols)
        self._dialog = dialog
        self._drag_pending = False
        self._drag_start_pos = None
        self._drag_start_row = -1
        self.setDragEnabled(True)
        self.setDragDropMode(QAbstractItemView.DragDropMode.DragOnly)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setEditTriggers(
            QAbstractItemView.EditTrigger.DoubleClicked
            | QAbstractItemView.EditTrigger.EditKeyPressed
            | QAbstractItemView.EditTrigger.AnyKeyPressed
        )

    def startDrag(self, supported_actions):
        actual_indices = set()
        for index in self.selectedIndexes():
            row = index.row()
            first = self.item(row, 0)
            if first is not None:
                idx = first.data(Qt.ItemDataRole.UserRole)
                if idx is not None:
                    actual_indices.add(idx)
        self._dialog._drag_item_indices = sorted(actual_indices)
        super().startDrag(supported_actions)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            index = self.indexAt(event.position().toPoint())
            if index.isValid():
                row = index.row()
                current_rows = {idx.row() for idx in self.selectedIndexes()}
                if row in current_rows and len(current_rows) > 1:
                    self._drag_pending = True
                    self._drag_start_pos = event.position().toPoint()
                    self._drag_start_row = row
                    return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if getattr(self, "_drag_pending", False):
            dist = (event.position().toPoint() - self._drag_start_pos).manhattanLength()
            if dist >= QApplication.startDragDistance():
                self._drag_pending = False
                self.startDrag(Qt.DropAction.MoveAction)
                return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if getattr(self, "_drag_pending", False):
            self._drag_pending = False
            self.selectRow(self._drag_start_row)
            return
        super().mouseReleaseEvent(event)


class _DropGroupsTable(QTableWidget):
    MIME_TYPE = "application/x-qabstractitemmodeldatalist"

    def __init__(self, dialog, rows, cols):
        super().__init__(rows, cols)
        self._dialog = dialog
        self.setAcceptDrops(True)
        self.setDragDropMode(QAbstractItemView.DragDropMode.DropOnly)
        self.setDropIndicatorShown(True)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)

    def dragEnterEvent(self, event):
        if event.mimeData().hasFormat(self.MIME_TYPE):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event):
        if event.mimeData().hasFormat(self.MIME_TYPE):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event):
        rows = getattr(self._dialog, "_drag_item_indices", [])
        if not rows:
            event.ignore()
            return
        pos = event.position().toPoint()
        index = self.indexAt(pos)
        if not index.isValid():
            event.ignore()
            return
        target_row = index.row()
        groups = self._dialog.catalog.groups
        if not (0 <= target_row < len(groups)):
            event.ignore()
            return
        target_group = groups[target_row].name
        changed = 0
        for actual_idx in rows:
            if 0 <= actual_idx < len(self._dialog.catalog.items):
                self._dialog.catalog.items[actual_idx].group = target_group
                changed += 1
        if changed == 0:
            event.ignore()
            return
        self._dialog.catalog.save()
        self._dialog.refresh_table()
        self._dialog.refresh_groups_table()
        event.acceptProposedAction()


# ----------------------------------------------------------------------
# Catalog dialog
# ----------------------------------------------------------------------
class CatalogDialog(QDialog):
    def __init__(self, catalog: CatalogManager, parent=None):
        super().__init__(parent)
        self.catalog = catalog
        self._new_group_color = DEFAULT_GROUP_COLOR
        self._drag_item_indices: List[int] = []
        self.setWindowTitle("Номенклатура на артикулите")
        self.resize(820, 780)
        layout = QVBoxLayout(self)

        groups_box = QGroupBox("Групи (цвят на маркера във времевата линия)")
        g_layout = QVBoxLayout(groups_box)

        g_add = QHBoxLayout()
        self.edit_group_name = QLineEdit()
        self.edit_group_name.setPlaceholderText("Име на група")
        self.btn_group_color = QPushButton("Цвят")
        self._update_group_color_button()
        self.btn_group_color.clicked.connect(self._pick_new_group_color)
        btn_g_add = QPushButton("Добави група")
        btn_g_add.clicked.connect(self.add_group)
        g_add.addWidget(self.edit_group_name, 2)
        g_add.addWidget(self.btn_group_color, 1)
        g_add.addWidget(btn_g_add)
        g_layout.addLayout(g_add)

        self.groups_table = _DropGroupsTable(self, 0, 2)
        self.groups_table.setHorizontalHeaderLabels(["Група", "Цвят"])
        self.groups_table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.Stretch
        )
        self.groups_table.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.ResizeMode.ResizeToContents
        )
        self.groups_table.setMaximumHeight(180)
        self.groups_table.cellDoubleClicked.connect(self._edit_group_color)
        g_layout.addWidget(self.groups_table)

        g_hint = QLabel(
            "💡 Плъзнете артикул(и) от списъка по-долу върху група, "
            "за да им присвоите тази група"
        )
        g_hint.setStyleSheet(
            "color: #b45309; font-style: italic; padding: 3px; "
            "background: #fef3c7; border-radius: 3px;"
        )
        g_layout.addWidget(g_hint)

        g_btns = QHBoxLayout()
        btn_g_del = QPushButton("Изтрий избраната група")
        btn_g_del.clicked.connect(self.delete_group)
        g_btns.addWidget(btn_g_del)
        g_btns.addStretch()
        g_layout.addLayout(g_btns)
        layout.addWidget(groups_box)

        items_box = QGroupBox("Артикули")
        i_layout = QVBoxLayout(items_box)

        filter_row = QHBoxLayout()
        filter_row.addWidget(QLabel("Покажи:"))
        self.combo_filter = QComboBox()
        self.combo_filter.setMinimumWidth(220)
        self.combo_filter.currentIndexChanged.connect(self._on_filter_changed)
        filter_row.addWidget(self.combo_filter, 1)
        filter_row.addStretch()
        i_layout.addLayout(filter_row)

        i_add = QHBoxLayout()
        self.edit_name = QLineEdit()
        self.edit_name.setPlaceholderText("Име на артикул")
        self.spin_pre = QDoubleSpinBox()
        self.spin_pre.setRange(0.0, MAX_PREFIRE)
        self.spin_pre.setDecimals(2)
        self.spin_pre.setSingleStep(0.1)
        self.spin_pre.setPrefix("Prefire: ")
        self.spin_pre.setSuffix(" с")
        self.combo_item_group = QComboBox()
        btn_i_add = QPushButton("Добави")
        btn_i_add.clicked.connect(self.add_item)
        i_add.addWidget(self.edit_name, 2)
        i_add.addWidget(self.spin_pre, 1)
        i_add.addWidget(self.combo_item_group, 1)
        i_add.addWidget(btn_i_add)
        i_layout.addLayout(i_add)

        self.table = _DragItemsTable(self, 0, 3)
        self.table.setHorizontalHeaderLabels(["Артикул", "Prefire (с)", "Група"])
        self.table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        self.table.itemChanged.connect(self.on_item_edited)
        i_layout.addWidget(self.table)

        i_btns = QHBoxLayout()
        btn_i_del = QPushButton("Изтрий избрания артикул")
        btn_i_del.clicked.connect(self.delete_item)
        i_btns.addWidget(btn_i_del)
        i_btns.addStretch()
        i_layout.addLayout(i_btns)
        layout.addWidget(items_box)

        btn_close = QPushButton("Затвори и запази")
        btn_close.clicked.connect(self.accept)
        layout.addWidget(btn_close)

        self.refresh_groups_table()
        self.refresh_table()

    def _update_group_color_button(self):
        c = QColor(self._new_group_color)
        lum = (c.red() * 299 + c.green() * 587 + c.blue() * 114) / 1000
        fg = "#000" if lum > 128 else "#fff"
        self.btn_group_color.setStyleSheet(
            f"background: {self._new_group_color}; color: {fg}; font-weight: bold;"
        )

    def _pick_new_group_color(self):
        c = QColorDialog.getColor(
            QColor(self._new_group_color), self, "Цвят на новата група"
        )
        if c.isValid():
            self._new_group_color = c.name()
            self._update_group_color_button()

    def refresh_group_combo(self):
        self.combo_item_group.blockSignals(True)
        current = self.combo_item_group.currentData()
        self.combo_item_group.clear()
        self.combo_item_group.addItem("(без група)", "")
        for g in self.catalog.groups:
            self.combo_item_group.addItem(g.name, g.name)
        idx = self.combo_item_group.findData(current)
        if idx >= 0:
            self.combo_item_group.setCurrentIndex(idx)
        self.combo_item_group.blockSignals(False)

    def refresh_filter_combo(self):
        self.combo_filter.blockSignals(True)
        current = self.combo_filter.currentData()
        self.combo_filter.clear()
        self.combo_filter.addItem("Всички артикули", None)
        self.combo_filter.addItem("(Без група)", "")
        for g in self.catalog.groups:
            self.combo_filter.addItem(f"● {g.name}", g.name)
        idx = self.combo_filter.findData(current)
        if idx >= 0:
            self.combo_filter.setCurrentIndex(idx)
        self.combo_filter.blockSignals(False)

    def refresh_groups_table(self):
        self.groups_table.blockSignals(True)
        self.groups_table.setRowCount(len(self.catalog.groups))
        for r, g in enumerate(self.catalog.groups):
            self.groups_table.setItem(r, 0, QTableWidgetItem(g.name))
            it = QTableWidgetItem(g.color)
            it.setBackground(QColor(g.color))
            c = QColor(g.color)
            lum = (c.red() * 299 + c.green() * 587 + c.blue() * 114) / 1000
            it.setForeground(QColor("#000") if lum > 128 else QColor("#fff"))
            self.groups_table.setItem(r, 1, it)
        self.groups_table.blockSignals(False)
        self.refresh_group_combo()
        self.refresh_filter_combo()

    def add_group(self):
        name = self.edit_group_name.text().strip()
        if not name:
            QMessageBox.warning(self, "Грешка", "Въведете име на група!")
            return
        if any(g.name == name for g in self.catalog.groups):
            QMessageBox.warning(self, "Грешка", "Група с това име вече съществува!")
            return
        self.catalog.groups.append(CatalogGroup(name, self._new_group_color))
        self.catalog.save()
        self.edit_group_name.clear()
        self.refresh_groups_table()
        self.refresh_table()

    def delete_group(self):
        row = self.groups_table.currentRow()
        if 0 <= row < len(self.catalog.groups):
            gname = self.catalog.groups[row].name
            for item in self.catalog.items:
                if item.group == gname:
                    item.group = ""
            self.catalog.groups.pop(row)
            self.catalog.save()
            self.refresh_groups_table()
            self.refresh_table()

    def _edit_group_color(self, row: int, col: int):
        if col != 1 or not (0 <= row < len(self.catalog.groups)):
            return
        g = self.catalog.groups[row]
        c = QColorDialog.getColor(QColor(g.color), self, f"Цвят за група '{g.name}'")
        if c.isValid():
            g.color = c.name()
            self.catalog.save()
            self.refresh_groups_table()
            self.refresh_table()

    def _on_filter_changed(self, _index: int):
        fdata = self.combo_filter.currentData()
        if fdata is not None:
            gi = self.combo_item_group.findData(fdata)
            if gi >= 0:
                self.combo_item_group.blockSignals(True)
                self.combo_item_group.setCurrentIndex(gi)
                self.combo_item_group.blockSignals(False)
        self.refresh_table()

    def _filtered_items(self) -> List[Tuple[int, CatalogItem]]:
        fdata = self.combo_filter.currentData()
        result = []
        for i, item in enumerate(self.catalog.items):
            if fdata is None:
                result.append((i, item))
            elif fdata == "":
                if not item.group:
                    result.append((i, item))
            elif item.group == fdata:
                result.append((i, item))
        return result

    def refresh_table(self):
        self.table.blockSignals(True)
        rows = self._filtered_items()
        self.table.setRowCount(len(rows))
        for r, (actual_idx, item) in enumerate(rows):
            name_item = QTableWidgetItem(item.name)
            name_item.setData(Qt.ItemDataRole.UserRole, actual_idx)
            self.table.setItem(r, 0, name_item)
            pre_item = QTableWidgetItem(f"{item.prefire:.2f}")
            pre_item.setData(Qt.ItemDataRole.UserRole, actual_idx)
            self.table.setItem(r, 1, pre_item)
            grp_item = QTableWidgetItem(item.group)
            grp_item.setData(Qt.ItemDataRole.UserRole, actual_idx)
            if item.group:
                color = self.catalog.get_group_color(item.group)
                grp_item.setBackground(QColor(color))
                cc = QColor(color)
                lum = (cc.red() * 299 + cc.green() * 587 + cc.blue() * 114) / 1000
                grp_item.setForeground(QColor("#000") if lum > 128 else QColor("#fff"))
            self.table.setItem(r, 2, grp_item)
        self.table.blockSignals(False)

    def _actual_index_for_row(self, row: int) -> int:
        it = self.table.item(row, 0)
        if it is None:
            return -1
        idx = it.data(Qt.ItemDataRole.UserRole)
        return idx if isinstance(idx, int) else -1

    def add_item(self):
        name = self.edit_name.text().strip()
        if not name:
            QMessageBox.warning(self, "Грешка", "Въведете име на артикула!")
            return
        group = self.combo_item_group.currentData() or ""
        self.catalog.items.append(
            CatalogItem(name, self.spin_pre.value(), DURATION_CONSTANT, group)
        )
        self.catalog.save()
        self.edit_name.clear()
        self.refresh_table()
        self.refresh_groups_table()

    def delete_item(self):
        rows = sorted({idx.row() for idx in self.table.selectedIndexes()}, reverse=True)
        if not rows:
            return
        actual_indices = []
        for row in rows:
            ai = self._actual_index_for_row(row)
            if ai >= 0:
                actual_indices.append(ai)
        for ai in sorted(actual_indices, reverse=True):
            if 0 <= ai < len(self.catalog.items):
                self.catalog.items.pop(ai)
        self.catalog.save()
        self.refresh_table()
        self.refresh_groups_table()

    def on_item_edited(self, cell: QTableWidgetItem):
        row, col = cell.row(), cell.column()
        actual_idx = self._actual_index_for_row(row)
        if not (0 <= actual_idx < len(self.catalog.items)):
            return
        item = self.catalog.items[actual_idx]
        txt = cell.text().strip().replace(",", ".")
        try:
            if col == 0 and txt:
                item.name = txt
            elif col == 1:
                item.prefire = round(max(0.0, float(txt)), 3)
            elif col == 2:
                if not txt:
                    item.group = ""
                elif any(g.name == txt for g in self.catalog.groups):
                    item.group = txt
                else:
                    QMessageBox.warning(
                        self, "Невалидна група",
                        f"Група '{txt}' не съществува. Изберете от списъка."
                    )
                    self.refresh_table()
                    return
            self.catalog.save()
        except ValueError:
            pass
        self.refresh_table()


# ----------------------------------------------------------------------
# Show model
# ----------------------------------------------------------------------
@dataclass
class PyroEvent:
    module: int
    channel: int
    time: float
    duration: float
    prefire: float = 0.0
    article: str = "Ръчен"
    fired: bool = False
    color: str = DEFAULT_GROUP_COLOR

    @property
    def effect_time(self) -> float:
        return round(self.time + self.prefire, 3)


class ShowManager:
    def __init__(self):
        self.events: List[PyroEvent] = []
        self.time_markers: List[float] = []
        self.current_show: Optional[str] = None

    def find_duplicate_channel(self, module, channel, ignore_index=-1):
        for idx, e in enumerate(self.events):
            if idx != ignore_index and e.module == module and e.channel == channel:
                return e
        return None

    def get_next_free_channel(
        self, start_mod, start_chan,
        max_mod=MODULES_COUNT, max_chan=CHANNELS_PER_MODULE,
    ):
        used = {(e.module, e.channel) for e in self.events}
        m, c = start_mod, start_chan
        for _ in range(max_mod * max_chan):
            c += 1
            if c > max_chan:
                c = 1
                m += 1
                if m > max_mod:
                    m = 1
            if (m, c) not in used:
                return m, c
        return None

    def add_event(
        self, module, channel, target_time, prefire=0.0,
        article="Ръчен", color=DEFAULT_GROUP_COLOR,
    ) -> PyroEvent:
        fire_time = max(0.0, round(target_time - prefire, 3))
        ev = PyroEvent(module, channel, fire_time, DURATION_CONSTANT,
                       round(prefire, 3), article, False, color)
        target_effect = round(fire_time + prefire, 3)
        for m in self.time_markers:
            if abs(m - target_effect) < MARKER_EVENT_LINK_TOLERANCE:
                ev.time = round(m - prefire, 3)
                break
        self.events.append(ev)
        self.events.sort(key=lambda x: x.time)
        return ev

    def add_time_marker(self, t: float) -> bool:
        t = round(t, 3)
        if any(abs(m - t) < 0.001 for m in self.time_markers):
            return False
        self.time_markers.append(t)
        self.time_markers.sort()
        return True

    def delete_time_marker(self, index: int) -> Optional[float]:
        if 0 <= index < len(self.time_markers):
            return self.time_markers.pop(index)
        return None

    def remove_event(self, index):
        if 0 <= index < len(self.events):
            self.events.pop(index)

    def clear_all(self):
        self.events.clear()

    def clear_markers(self):
        self.time_markers.clear()

    def load_show(self, file_path):
        with open(file_path, encoding="utf-8") as f:
            data = json.load(f)
        self.events = [
            PyroEvent(
                module=e["module"], channel=e["channel"], time=e["time"],
                duration=DURATION_CONSTANT,
                prefire=e.get("prefire", 0.0),
                article=e.get("article", "Ръчен"),
                color=e.get("color", DEFAULT_GROUP_COLOR),
            ) for e in data["events"]
        ]
        self.events.sort(key=lambda x: x.time)
        self.time_markers = [round(float(t), 3) for t in data.get("time_markers", [])]
        self.time_markers.sort()
        self.current_show = data.get("metadata", {}).get("name")

    def save_show(self, file_path):
        data = {
            "metadata": {
                "name": self.current_show or "Персонализирано шоу",
                "created": str(datetime.now()),
            },
            "events": [
                {
                    "module": e.module, "channel": e.channel,
                    "time": round(e.time, 3), "prefire": round(e.prefire, 3),
                    "duration": DURATION_CONSTANT, "article": e.article,
                    "color": e.color,
                } for e in self.events
            ],
            "time_markers": [round(t, 3) for t in self.time_markers],
        }
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4, ensure_ascii=False)

    def export_csv(self, file_path):
        with open(file_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f, delimiter=";")
            writer.writerow([
                "#", "FIRE (сек)", "Prefire (сек)", "Ефект (сек)",
                "Артикул", "Модул", "Канал", "Продължителност (сек)",
            ])
            for idx, e in enumerate(self.events, start=1):
                writer.writerow([
                    idx, f"{e.time:.2f}", f"{e.prefire:.2f}",
                    f"{e.effect_time:.2f}", e.article, e.module,
                    e.channel, f"{DURATION_CONSTANT:.2f}",
                ])

    def auto_sync_to_beats(
        self, beat_times, default_prefire=0.0,
        article="Авто-ритъм", color=DEFAULT_GROUP_COLOR,
    ):
        self.events.clear()
        total_slots = MODULES_COUNT * CHANNELS_PER_MODULE
        for i, bt in enumerate(beat_times):
            if i >= total_slots:
                break
            module = (i % MODULES_COUNT) + 1
            channel = (i % CHANNELS_PER_MODULE) + 1
            fire_time = max(0.0, round(bt - default_prefire, 3))
            self.events.append(
                PyroEvent(module, channel, fire_time, DURATION_CONSTANT,
                          round(default_prefire, 3), article, False, color)
            )
        self.current_show = "Авто-синхронизирано шоу"

    def reset_events(self):
        for e in self.events:
            e.fired = False


# ----------------------------------------------------------------------
# Timeline + Canvas (with 8 visualization modes)
# ----------------------------------------------------------------------
class Timeline(QWidget):
    time_selected = pyqtSignal(float)
    add_event_at_time = pyqtSignal(float)
    event_moved = pyqtSignal()
    event_deleted = pyqtSignal(int)
    insert_requested = pyqtSignal(float)
    edit_event_requested = pyqtSignal(int)
    selection_changed = pyqtSignal()
    selection_moved = pyqtSignal()
    copy_requested = pyqtSignal()
    paste_requested = pyqtSignal()
    delete_selected_requested = pyqtSignal()
    select_all_requested = pyqtSignal()
    time_marker_added = pyqtSignal(float)
    time_marker_deleted = pyqtSignal(int)
    markers_moved = pyqtSignal()

    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        self.info_label = QLabel(
            "Времева линия — M: маркер | Ins: артикул | "
            "Клик: селекция | Ctrl+Клик: multi | Стрелки: мести"
        )
        self.info_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.info_label.setStyleSheet(
            "border: 1px solid #444; padding: 6px; "
            "background: #1a1a1a; color: #00ff00; font-size: 13px;"
        )
        layout.addWidget(self.info_label)
        self.canvas = _WaveformCanvas(self)
        layout.addWidget(self.canvas, stretch=1)
        self.scrollbar = QScrollBar(Qt.Orientation.Horizontal)
        self.scrollbar.setEnabled(False)
        self.scrollbar.valueChanged.connect(self._on_scroll)
        layout.addWidget(self.scrollbar)

    def set_audio(self, waveform, audio_duration):
        self.canvas.set_audio(waveform, audio_duration)
        self._sync_scrollbar()

    def set_view_mode(self, mode: str):
        self.canvas.view_mode = mode
        self.canvas.update()

    def set_beats(self, beats):
        self.canvas.beat_times = beats
        self.canvas.update()

    def set_onsets(self, onsets):
        self.canvas.onset_times = onsets
        self.canvas.update()

    def set_spectrogram_image(self, img):
        self.canvas.spectrogram_image = img
        self.canvas.update()

    def set_stereo_peaks(self, left, right):
        self.canvas.left_peaks = left
        self.canvas.right_peaks = right
        self.canvas.update()

    def set_freq_colors(self, colors):
        self.canvas.freq_colors = colors
        self.canvas.update()

    def set_timeline_duration(self, d):
        self.canvas.duration = d
        self.canvas.invalidate_cache()
        self.canvas.update()
        self._sync_scrollbar()

    def set_events(self, events):
        self.canvas.events = events
        self.canvas.update()

    def set_time_markers(self, markers):
        self.canvas.time_markers = markers
        self.canvas.update()

    def update_time(self, current_time, fired_count=0, total_count=0, marker_count=0):
        sel_n = len(self.canvas.selected_event_indices)
        sel_txt = f" | Избрани: {sel_n}" if sel_n > 1 else ""
        marker_txt = f" | 📍 {marker_count}" if marker_count > 0 else ""
        mode_label = next(
            (label for label, m in VIEW_MODES if m == self.canvas.view_mode),
            self.canvas.view_mode
        )
        self.info_label.setText(
            f"ВРЕМЕ: {current_time:.2f}s | Изстреляни: {fired_count}/{total_count}"
            f"{sel_txt}{marker_txt} | Изглед: {mode_label} | "
            f"Zoom: {self.canvas.zoom:.1f}x"
        )
        self.canvas.update_time(current_time)
        self._sync_scrollbar()

    def reset_zoom(self):
        self.canvas.zoom = 1.0
        self.canvas.v_zoom = 1.0
        self.canvas.view_start = 0.0
        self.canvas.invalidate_cache()
        self.canvas.update()
        self._sync_scrollbar()

    def _sync_scrollbar(self):
        c = self.canvas
        if c.duration <= 0 or c.zoom <= 1.0:
            self.scrollbar.setEnabled(False)
            self.scrollbar.setRange(0, 0)
            return
        self.scrollbar.setEnabled(True)
        self.scrollbar.blockSignals(True)
        vis = c.duration / c.zoom
        self.scrollbar.setRange(0, int((c.duration - vis) * 1000))
        self.scrollbar.setPageStep(max(1, int(vis * 1000)))
        self.scrollbar.setValue(int(c.view_start * 1000))
        self.scrollbar.blockSignals(False)

    def _on_scroll(self, val_ms):
        c = self.canvas
        vis = c.duration / c.zoom
        c.view_start = max(0.0, min(c.duration - vis, val_ms / 1000.0))
        c.update()


class _WaveformCanvas(QWidget):
    def __init__(self, parent_timeline):
        super().__init__()
        self.tl = parent_timeline
        self.setMinimumHeight(120)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self.peaks_max = np.array([])
        self.peaks_rms = np.array([])
        self.duration = DEFAULT_TIMELINE_DURATION
        self.audio_duration = 0.0
        self.current_time = 0.0
        self.events: List[PyroEvent] = []
        self.time_markers: List[float] = []
        self.zoom = 1.0
        self.v_zoom = 1.0
        self.view_start = 0.0

        self.view_mode = "waveform"
        self.beat_times: List[float] = []
        self.onset_times: List[float] = []
        self.spectrogram_image: Optional[QImage] = None
        self.left_peaks = np.array([])
        self.right_peaks = np.array([])
        self.freq_colors: List[QColor] = []

        self.drag_pan_x = None
        self.drag_pan_view = 0.0
        self.dragging_event_idx = -1
        self.dragging_marker_idx = -1
        self._drag_marker_origin_time = 0.0
        self._drag_linked_events: List[Tuple[PyroEvent, float]] = []
        self._drag_linked_marker_indices: List[int] = []
        self.selected_event_idx = -1
        self.selected_event_indices: set = set()
        self.hovered_event_idx = -1
        self._cache_key = None
        self._cached_peak_path: Optional[QPainterPath] = None
        self._cached_rms_path: Optional[QPainterPath] = None

    def invalidate_cache(self):
        self._cache_key = None
        self._cached_peak_path = None
        self._cached_rms_path = None

    def set_audio(self, waveform, audio_duration):
        self.audio_duration = audio_duration
        self.zoom = 1.0
        self.v_zoom = 1.0
        self.view_start = 0.0
        self.current_time = 0.0
        self.dragging_event_idx = -1
        self.dragging_marker_idx = -1
        self.drag_pan_x = None
        self.hovered_event_idx = -1
        self.invalidate_cache()
        if len(waveform) > 0:
            num_bins = min(50000, len(waveform))
            chunks = np.array_split(waveform, num_bins)
            self.peaks_max = np.array(
                [np.max(np.abs(c)) if len(c) > 0 else 0 for c in chunks]
            )
            self.peaks_rms = np.array(
                [np.sqrt(np.mean(c ** 2)) if len(c) > 0 else 0 for c in chunks]
            )
            mv = self.peaks_max.max()
            if mv > 0:
                self.peaks_max = self.peaks_max / mv
                self.peaks_rms = self.peaks_rms / mv
        else:
            self.peaks_max = np.array([])
            self.peaks_rms = np.array([])
        self.update()

    def get_num_peaks(self) -> int:
        return len(self.peaks_max)

    def update_time(self, t):
        self.current_time = t
        if self.zoom <= 1.0:
            self.view_start = 0.0
        elif self.duration > 0:
            vis = self.duration / self.zoom
            if t > self.view_start + vis or t < self.view_start:
                self.view_start = max(0.0, min(self.duration - vis, t - vis * 0.1))
        self.update()

    def x_to_time(self, x):
        vis = self.duration / self.zoom
        return self.view_start + max(0.0, min(1.0, x / self.width())) * vis

    def time_to_x(self, t):
        vis = self.duration / self.zoom
        return int(((t - self.view_start) / vis) * self.width()) if vis > 0 else 0

    def find_marker_at_x(self, x, tolerance_px=7):
        best_idx = -1
        best_dist = tolerance_px + 1
        for idx, ev in enumerate(self.events):
            dist = abs(self.time_to_x(ev.effect_time) - x)
            if dist < best_dist:
                best_dist = dist
                best_idx = idx
        return best_idx

    def find_time_marker_at_x(self, x, tolerance_px=6):
        best_idx = -1
        best_dist = tolerance_px + 1
        for idx, t in enumerate(self.time_markers):
            dist = abs(self.time_to_x(t) - x)
            if dist < best_dist:
                best_dist = dist
                best_idx = idx
        return best_idx

    def keyPressEvent(self, event):
        mods = event.modifiers()
        ctrl = bool(mods & Qt.KeyboardModifier.ControlModifier)
        shift = bool(mods & Qt.KeyboardModifier.ShiftModifier)

        if event.key() == Qt.Key.Key_Delete:
            if self.selected_event_indices:
                self.tl.delete_selected_requested.emit()
            return
        if event.key() == Qt.Key.Key_Escape:
            self.selected_event_idx = -1
            self.selected_event_indices = set()
            self.hovered_event_idx = -1
            self.tl.selection_changed.emit()
            self.update()
            return
        if event.key() == Qt.Key.Key_A and ctrl:
            self.selected_event_indices = set(range(len(self.events)))
            if self.events:
                self.selected_event_idx = len(self.events) - 1
            self.tl.selection_changed.emit()
            self.update()
            return
        if event.key() == Qt.Key.Key_C and ctrl:
            if self.selected_event_indices:
                self.tl.copy_requested.emit()
            return
        if event.key() == Qt.Key.Key_V and ctrl:
            self.tl.paste_requested.emit()
            return
        if event.key() == Qt.Key.Key_M:
            self.tl.time_marker_added.emit(round(self.current_time, 3))
            return
        if event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            if self.selected_event_indices:
                step = ARROW_STEP_COARSE if shift else ARROW_STEP_FINE
                delta = -step if event.key() == Qt.Key.Key_Left else step
                for idx in self.selected_event_indices:
                    if 0 <= idx < len(self.events):
                        ev = self.events[idx]
                        ev.time = round(max(0.0, ev.time + delta), 3)
                self.tl.selection_moved.emit()
                self.update()
            else:
                super().keyPressEvent(event)
            return
        super().keyPressEvent(event)

    def wheelEvent(self, event):
        if self.duration <= 0:
            return
        factor = 1.25 if event.angleDelta().y() > 0 else 0.8
        if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            self.v_zoom = max(1.0, min(15.0, self.v_zoom * factor))
            self.invalidate_cache()
            self.update()
            return
        mx = event.position().x()
        t_mouse = self.x_to_time(mx)
        old_zoom = self.zoom
        self.zoom = max(1.0, min(80.0, self.zoom * factor))
        vis = self.duration / self.zoom
        if self.zoom <= 1.0:
            self.view_start = 0.0
        else:
            self.view_start = max(
                0.0, min(self.duration - vis, t_mouse - (mx / self.width()) * vis)
            )
        if old_zoom != self.zoom:
            self.invalidate_cache()
        self.tl._sync_scrollbar()
        self.update()

    def mousePressEvent(self, event):
        if self.duration <= 0:
            return
        self.setFocus()
        mx = event.position().x()
        if event.button() == Qt.MouseButton.MiddleButton:
            self.drag_pan_x = mx
            self.drag_pan_view = self.view_start
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return

        hit_ev = self.find_marker_at_x(mx)
        hit_mk = self.find_time_marker_at_x(mx)
        ctrl = bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier)

        candidates = []
        if hit_ev >= 0:
            d = abs(self.time_to_x(self.events[hit_ev].effect_time) - mx)
            candidates.append((d, 0, 'ev', hit_ev))
        if hit_mk >= 0:
            d = abs(self.time_to_x(self.time_markers[hit_mk]) - mx)
            candidates.append((d, 1, 'mk', hit_mk))
        candidates.sort()

        if event.button() == Qt.MouseButton.LeftButton:
            if candidates:
                _, _, kind, idx = candidates[0]
                if kind == 'ev':
                    if ctrl:
                        self.dragging_event_idx = -1
                        if idx in self.selected_event_indices:
                            self.selected_event_indices.discard(idx)
                            if self.selected_event_idx == idx:
                                self.selected_event_idx = -1
                        else:
                            self.selected_event_indices.add(idx)
                            self.selected_event_idx = idx
                    else:
                        self.dragging_event_idx = idx
                        self.selected_event_indices = {idx}
                        self.selected_event_idx = idx
                        self._drag_linked_marker_indices = [
                            i for i, m in enumerate(self.time_markers)
                            if abs(m - self.events[idx].effect_time) < MARKER_EVENT_LINK_TOLERANCE
                        ]
                        self.setCursor(Qt.CursorShape.SizeHorCursor)
                    self.tl.selection_changed.emit()
                else:
                    self.dragging_marker_idx = idx
                    self._drag_marker_origin_time = self.time_markers[idx]
                    self._drag_linked_events = [
                        (e, e.effect_time) for e in self.events
                        if abs(e.effect_time - self._drag_marker_origin_time) < MARKER_EVENT_LINK_TOLERANCE
                    ]
                    self.setCursor(Qt.CursorShape.SizeHorCursor)
                self.update()
            else:
                self.selected_event_idx = -1
                self.selected_event_indices = set()
                t = round(self.x_to_time(mx), 2)
                self.current_time = t
                self.tl.time_selected.emit(t)
                self.tl.selection_changed.emit()
                self.update()
        elif event.button() == Qt.MouseButton.RightButton:
            if candidates and candidates[0][2] == 'ev':
                idx = candidates[0][3]
                if ctrl:
                    self.selected_event_indices.discard(idx)
                    if self.selected_event_idx == idx:
                        self.selected_event_idx = -1
                    self.tl.event_deleted.emit(idx)
                    self.tl.selection_changed.emit()
                else:
                    self.selected_event_indices = {idx}
                    self.selected_event_idx = idx
                    self.tl.selection_changed.emit()
                    self.update()
            elif candidates and candidates[0][2] == 'mk':
                idx = candidates[0][3]
                if ctrl:
                    self.tl.time_marker_deleted.emit(idx)
                else:
                    t = round(self.time_markers[idx], 3)
                    self.tl.add_event_at_time.emit(t)
            else:
                t = round(self.x_to_time(mx), 2)
                self.tl.add_event_at_time.emit(t)

    def mouseDoubleClickEvent(self, event):
        if self.duration <= 0:
            return
        hit_idx = self.find_marker_at_x(event.position().x())
        if hit_idx >= 0:
            if event.button() == Qt.MouseButton.RightButton:
                self.selected_event_indices.discard(hit_idx)
                if self.selected_event_idx == hit_idx:
                    self.selected_event_idx = -1
                self.tl.event_deleted.emit(hit_idx)
                self.tl.selection_changed.emit()
            elif event.button() == Qt.MouseButton.LeftButton:
                self.selected_event_idx = hit_idx
                self.selected_event_indices = {hit_idx}
                self.tl.selection_changed.emit()
                self.tl.edit_event_requested.emit(hit_idx)
        elif event.button() == Qt.MouseButton.LeftButton:
            t = round(self.x_to_time(event.position().x()), 2)
            self.current_time = t
            self.tl.time_selected.emit(t)
            self.tl.insert_requested.emit(t)

    def mouseMoveEvent(self, event):
        if self.duration <= 0:
            return
        mx = event.position().x()

        if self.dragging_event_idx >= 0 and self.dragging_event_idx < len(self.events):
            ev = self.events[self.dragging_event_idx]
            old_effect = ev.effect_time
            new_effect = round(max(ev.prefire, min(self.duration, self.x_to_time(mx))), 2)
            ev.time = max(0.0, round(new_effect - ev.prefire, 2))
            delta = ev.effect_time - old_effect
            if abs(delta) > 0.0001:
                for i in self._drag_linked_marker_indices:
                    if 0 <= i < len(self.time_markers):
                        self.time_markers[i] = round(self.time_markers[i] + delta, 3)
            self.update()
            return

        if self.dragging_marker_idx >= 0 and self.dragging_marker_idx < len(self.time_markers):
            new_time = round(max(0.0, min(self.duration, self.x_to_time(mx))), 3)
            delta = new_time - self._drag_marker_origin_time
            self.time_markers[self.dragging_marker_idx] = new_time
            for ev, origin_effect in self._drag_linked_events:
                new_effect = max(ev.prefire, origin_effect + delta)
                ev.time = max(0.0, round(new_effect - ev.prefire, 3))
            self.update()
            return

        if self.drag_pan_x is not None:
            vis = self.duration / self.zoom
            dt = ((mx - self.drag_pan_x) / self.width()) * vis
            self.view_start = max(0.0, min(self.duration - vis, self.drag_pan_view - dt))
            self.tl._sync_scrollbar()
            self.update()
            return
        hit = self.find_marker_at_x(mx)
        if hit != self.hovered_event_idx:
            self.hovered_event_idx = hit
            self.setCursor(
                Qt.CursorShape.SizeHorCursor if hit >= 0
                else Qt.CursorShape.PointingHandCursor
            )
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            if self.dragging_event_idx >= 0:
                self.dragging_event_idx = -1
                self._drag_linked_marker_indices = []
                self.setCursor(Qt.CursorShape.PointingHandCursor)
                self.tl.event_moved.emit()
            elif self.dragging_marker_idx >= 0:
                self.dragging_marker_idx = -1
                self._drag_linked_events = []
                self.setCursor(Qt.CursorShape.PointingHandCursor)
                self.tl.markers_moved.emit()
        elif event.button() == Qt.MouseButton.MiddleButton:
            self.drag_pan_x = None
            self.setCursor(Qt.CursorShape.PointingHandCursor)

    def _build_waveform_paths(self, w, h, rh):
        key = (w, h, round(self.view_start, 4), round(self.zoom, 4),
               round(self.v_zoom, 3), len(self.peaks_max),
               round(self.audio_duration, 3), round(self.duration, 3))
        if key == self._cache_key and self._cached_peak_path is not None:
            return self._cached_peak_path, self._cached_rms_path, key
        n = len(self.peaks_max)
        if self.audio_duration <= 0 or n == 0:
            return None, None, key
        mid = rh + (h - rh) / 2.0
        amp_h = (h - rh) * 0.46
        peak_path = QPainterPath()
        rms_path = QPainterPath()
        peak_path.moveTo(0.0, mid)
        rms_path.moveTo(0.0, mid)
        vis = self.duration / self.zoom
        for x in range(w):
            t = self.view_start + (x / w) * vis
            if t < 0 or t > self.audio_duration:
                peak_path.lineTo(float(x), mid)
                rms_path.lineTo(float(x), mid)
            else:
                idx = int((t / self.audio_duration) * (n - 1))
                idx = max(0, min(n - 1, idx))
                a_max = min(1.0, self.peaks_max[idx] * self.v_zoom) * amp_h
                a_rms = min(1.0, self.peaks_rms[idx] * self.v_zoom) * amp_h
                peak_path.lineTo(float(x), mid - a_max)
                rms_path.lineTo(float(x), mid - a_rms)
        for x in range(w - 1, -1, -1):
            t = self.view_start + (x / w) * vis
            if t < 0 or t > self.audio_duration:
                peak_path.lineTo(float(x), mid)
                rms_path.lineTo(float(x), mid)
            else:
                idx = int((t / self.audio_duration) * (n - 1))
                idx = max(0, min(n - 1, idx))
                a_max = min(1.0, self.peaks_max[idx] * self.v_zoom) * amp_h
                a_rms = min(1.0, self.peaks_rms[idx] * self.v_zoom) * amp_h
                peak_path.lineTo(float(x), mid + a_max)
                rms_path.lineTo(float(x), mid + a_rms)
        peak_path.closeSubpath()
        rms_path.closeSubpath()
        self._cache_key = key
        self._cached_peak_path = peak_path
        self._cached_rms_path = rms_path
        return peak_path, rms_path, key

    # ------------------------------------------------------------------
    # Per-mode drawing helpers
    # ------------------------------------------------------------------
    def _draw_waveform(self, p, w, h, rh):
        if self.audio_duration > 0 and len(self.peaks_max) > 0 and w > 0:
            peak_path, _, _ = self._build_waveform_paths(w, h, rh)
            if peak_path is not None:
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(QColor("#e5e7eb"), 1.5))
                p.drawPath(peak_path)
            mid = rh + (h - rh) / 2.0
            p.setPen(QPen(QColor(255, 255, 255, 35), 1))
            p.drawLine(0, int(mid), w, int(mid))

    def _draw_envelope(self, p, w, h, rh):
        n = len(self.peaks_max)
        if self.audio_duration <= 0 or n == 0:
            return
        vis = self.duration / self.zoom
        s_i = int((self.view_start / self.duration) * n)
        e_i = int(((self.view_start + vis) / self.duration) * n)
        span = max(1, e_i - s_i)
        amp_h = (h - rh) * 0.85
        baseline = h - 3
        path = QPainterPath()
        path.moveTo(0.0, baseline)
        for x in range(w):
            idx = min(n - 1, s_i + int((x / w) * span))
            a = min(1.0, self.peaks_max[idx] * self.v_zoom) * amp_h
            path.lineTo(float(x), baseline - a)
        path.lineTo(float(w), baseline)
        path.closeSubpath()
        grad = QLinearGradient(0, rh, 0, h)
        grad.setColorAt(0.0, QColor(229, 231, 235, 240))
        grad.setColorAt(1.0, QColor(229, 231, 235, 60))
        p.setBrush(grad)
        p.setPen(QPen(QColor("#e5e7eb"), 1.2))
        p.drawPath(path)
        p.setPen(QPen(QColor(255, 255, 255, 60), 1))
        p.drawLine(0, baseline, w, baseline)

    def _draw_beats(self, p, w, h, rh):
        if not self.beat_times:
            return
        vend = self.view_start + self.duration / self.zoom
        p.setPen(QPen(QColor(251, 191, 36, 90), 1, Qt.PenStyle.DotLine))
        for t in self.beat_times:
            if self.view_start <= t <= vend:
                x = self.time_to_x(t)
                p.drawLine(x, rh, x, h)

    def _draw_onsets(self, p, w, h, rh):
        if not self.onset_times:
            return
        vend = self.view_start + self.duration / self.zoom
        p.setPen(QPen(QColor(34, 197, 94, 110), 1))
        for t in self.onset_times:
            if self.view_start <= t <= vend:
                x = self.time_to_x(t)
                p.drawLine(x, rh, x, h)

    def _draw_spectrogram(self, p, w, h, rh):
        if self.spectrogram_image is None or self.audio_duration <= 0:
            return
        img_w = self.spectrogram_image.width()
        img_h = self.spectrogram_image.height()
        vis = self.duration / self.zoom
        x_start = (self.view_start / self.audio_duration) * img_w
        x_end = ((self.view_start + vis) / self.audio_duration) * img_w
        x_start = max(0.0, min(float(img_w), x_start))
        x_end = max(0.0, min(float(img_w), x_end))
        if x_end <= x_start:
            return
        src = QRectF(x_start, 0, x_end - x_start, img_h)
        dst = QRectF(0, rh, w, h - rh)
        p.setOpacity(0.9)
        p.drawImage(dst, self.spectrogram_image, src)
        p.setOpacity(1.0)

    def _draw_bars(self, p, w, h, rh):
        n = len(self.peaks_max)
        if self.audio_duration <= 0 or n == 0:
            return
        mid = rh + (h - rh) / 2.0
        amp_h = (h - rh) * 0.46
        vis = self.duration / self.zoom
        s_i = int((self.view_start / self.duration) * n)
        e_i = int(((self.view_start + vis) / self.duration) * n)
        span = max(1, e_i - s_i)
        pen = QPen(QColor("#e5e7eb"), max(1.0, w / 500))
        p.setPen(pen)
        for x in range(w):
            idx = min(n - 1, s_i + int((x / w) * span))
            a = min(1.0, self.peaks_max[idx] * self.v_zoom) * amp_h
            if a < 0.5:
                continue
            p.drawLine(x, int(mid - a), x, int(mid + a))

    def _draw_stereo(self, p, w, h, rh):
        n_l = len(self.left_peaks)
        n_r = len(self.right_peaks)
        if self.audio_duration <= 0 or n_l == 0 or n_r == 0:
            return
        mid_top = rh + (h - rh) * 0.25
        mid_bot = rh + (h - rh) * 0.75
        amp_h = (h - rh) * 0.22
        vis = self.duration / self.zoom

        for peaks, mid_y, color in [
            (self.left_peaks, mid_top, QColor("#38bdf8")),
            (self.right_peaks, mid_bot, QColor("#fb923c")),
        ]:
            n = len(peaks)
            s_i = int((self.view_start / self.duration) * n)
            e_i = int(((self.view_start + vis) / self.duration) * n)
            span = max(1, e_i - s_i)
            path = QPainterPath()
            path.moveTo(0.0, mid_y)
            for x in range(w):
                idx = min(n - 1, s_i + int((x / w) * span))
                a = min(1.0, peaks[idx] * self.v_zoom) * amp_h
                path.lineTo(float(x), mid_y - a)
            for x in range(w - 1, -1, -1):
                idx = min(n - 1, s_i + int((x / w) * span))
                a = min(1.0, peaks[idx] * self.v_zoom) * amp_h
                path.lineTo(float(x), mid_y + a)
            path.closeSubpath()
            p.setBrush(QColor(color.red(), color.green(), color.blue(), 90))
            p.setPen(QPen(color, 1.3))
            p.drawPath(path)
            p.setPen(QPen(color.darker(150), 1))
            p.drawLine(0, int(mid_y), w, int(mid_y))

    def _draw_colored_freq(self, p, w, h, rh):
        n = len(self.peaks_max)
        if self.audio_duration <= 0 or n == 0:
            return
        mid = rh + (h - rh) / 2.0
        amp_h = (h - rh) * 0.46
        vis = self.duration / self.zoom
        s_i = int((self.view_start / self.duration) * n)
        e_i = int(((self.view_start + vis) / self.duration) * n)
        span = max(1, e_i - s_i)
        ncolors = len(self.freq_colors)
        for x in range(w):
            idx = min(n - 1, s_i + int((x / w) * span))
            a = min(1.0, self.peaks_max[idx] * self.v_zoom) * amp_h
            if a < 0.5:
                continue
            color = self.freq_colors[idx] if idx < ncolors else QColor("#e5e7eb")
            p.setPen(QPen(color, 1.0))
            p.drawLine(x, int(mid - a), x, int(mid + a))
        p.setPen(QPen(QColor(255, 255, 255, 35), 1))
        p.drawLine(0, int(mid), w, int(mid))

    # ------------------------------------------------------------------
    # Master paintEvent
    # ------------------------------------------------------------------
    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h, rh = self.width(), self.height(), 22

        p.fillRect(0, 0, w, h, QColor("#0e1116"))
        p.fillRect(0, 0, w, rh, QColor("#1c222b"))

        if self.duration <= 0:
            p.setPen(QColor("#9aa5b4"))
            p.setFont(QFont("Consolas", 9))
            p.drawText(10, 15, "Няма времева линия.")
            return

        vis = self.duration / self.zoom
        vend = self.view_start + vis

        # Ruler + grid
        p.setFont(QFont("Consolas", 8))
        step = max(0.1, round(vis / 12.0, 1) if vis / 12.0 < 1 else int(vis / 12.0))
        t = int(self.view_start / step) * step
        while t <= vend:
            x = self.time_to_x(t)
            p.setPen(QColor("#9aa5b4"))
            p.drawLine(x, 0, x, rh)
            p.setPen(QPen(QColor("#1e242d"), 1, Qt.PenStyle.DotLine))
            p.drawLine(x, rh, x, h)
            p.setPen(QColor("#9aa5b4"))
            m, s = divmod(t, 60)
            p.drawText(
                x + 3, 15,
                f"{int(m):02d}:{s:05.2f}" if step < 1
                else f"{int(m):02d}:{int(s):02d}"
            )
            t += step

        # Main view
        if self.view_mode == "envelope":
            self._draw_envelope(p, w, h, rh)
        elif self.view_mode == "waveform_beats":
            self._draw_waveform(p, w, h, rh)
            self._draw_beats(p, w, h, rh)
        elif self.view_mode == "spectrogram":
            self._draw_spectrogram(p, w, h, rh)
        elif self.view_mode == "bars":
            self._draw_bars(p, w, h, rh)
        elif self.view_mode == "stereo":
            self._draw_stereo(p, w, h, rh)
        elif self.view_mode == "onset":
            self._draw_waveform(p, w, h, rh)
            self._draw_onsets(p, w, h, rh)
        elif self.view_mode == "colored_freq":
            self._draw_colored_freq(p, w, h, rh)
        else:  # waveform
            self._draw_waveform(p, w, h, rh)

        # Markers (blue triangles)
        for t_m in self.time_markers:
            if self.view_start <= t_m <= vend:
                mx = self.time_to_x(t_m)
                mcol = QColor(MARKER_COLOR)
                mcol.setAlpha(160)
                p.setPen(QPen(mcol, 1, Qt.PenStyle.DashLine))
                p.drawLine(mx, rh, mx, h)
                tri = QPainterPath()
                tri.moveTo(mx - 5, 2)
                tri.lineTo(mx + 5, 2)
                tri.lineTo(mx, 9)
                tri.closeSubpath()
                p.setBrush(QColor(MARKER_COLOR))
                p.setPen(Qt.PenStyle.NoPen)
                p.drawPath(tri)

        # Events
        for idx, ev in enumerate(self.events):
            if self.view_start <= ev.effect_time <= vend:
                ex = self.time_to_x(ev.effect_time)
                base = QColor(ev.color or DEFAULT_GROUP_COLOR)
                in_sel = idx in self.selected_event_indices
                is_primary = in_sel and idx == self.selected_event_idx
                is_hover = idx == self.hovered_event_idx

                if in_sel:
                    halo = QColor("#facc15")
                    halo.setAlpha(90)
                    p.setPen(QPen(halo, 9))
                    p.drawLine(ex, rh, ex, h)
                    p.setPen(QPen(base, 3.5))
                    p.drawLine(ex, rh, ex, h)
                    if is_primary:
                        p.setBrush(QColor("#ffffff"))
                        p.setPen(Qt.PenStyle.NoPen)
                        p.drawEllipse(ex - 3, rh - 3, 6, 6)
                        p.setFont(QFont("Consolas", 8, QFont.Weight.Bold))
                        p.setPen(base)
                        extra = (
                            f"  (+{len(self.selected_event_indices) - 1})"
                            if len(self.selected_event_indices) > 1 else ""
                        )
                        p.drawText(
                            ex + 6, rh + 14,
                            f"ЕФЕКТ {ev.effect_time:.2f}s | "
                            f"{ev.article} M{ev.module}:C{ev.channel}{extra}"
                        )
                elif is_hover:
                    p.setPen(QPen(base.lighter(130), 3.5))
                    p.drawLine(ex, rh, ex, h)
                elif ev.fired:
                    dim = base.darker(180)
                    dim.setAlpha(150)
                    p.setPen(QPen(dim, 2.0))
                    p.drawLine(ex, rh, ex, h)
                else:
                    p.setPen(QPen(base, 2.5))
                    p.drawLine(ex, rh, ex, h)

        # Cursor
        if self.view_start <= self.current_time <= vend:
            cx = self.time_to_x(self.current_time)
            p.setPen(QPen(QColor("#ef4444"), 1.5))
            p.drawLine(cx, 0, cx, h)


# ----------------------------------------------------------------------
# App info
# ----------------------------------------------------------------------
class PyroAppInfo:
    name = "Pyro Show Controller"
    version = "5.0"


# ----------------------------------------------------------------------
# Main window
# ----------------------------------------------------------------------
class MainWindow(QMainWindow):
    def __init__(self, app: PyroAppInfo):
        super().__init__()
        self.app = app
        self.setWindowTitle(f"{app.name} v{app.version}")
        self.setGeometry(100, 100, 1280, 860)

        self.current_waveform = None
        self.audio_path = None
        self.duration = 0.0
        self._manual_elapsed = QElapsedTimer()
        self._manual_time = 0.0
        self._manual_playing = False
        self._popup_open = False
        self._clipboard = []

        self.config = load_config()
        self.processor = AudioProcessor()
        self.hardware = HardwareInterface(self.config["hardware"])
        self.show_manager = ShowManager()
        self.catalog = CatalogManager()

        self.media_player = QMediaPlayer(self)
        self.audio_output = QAudioOutput(self)
        self.media_player.setAudioOutput(self.audio_output)
        self.audio_output.setVolume(0.8)

        self.timer = QTimer(self)
        self.timer.setInterval(20)
        self.timer.timeout.connect(self.update_playback)

        self._pending_error = None
        self._error_timer = QTimer(self)
        self._error_timer.setSingleShot(True)
        self._error_timer.timeout.connect(self._show_pending_error)

        self.setup_ui()
        self._sync_timeline_duration()

    def setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)

        controls = QHBoxLayout()
        for text, slot in [
            ("Зареди Аудио", self.load_audio),
            ("Авто-синхрон (Beats)", self.auto_sync),
            ("Старт", self.play),
            ("Пауза", self.pause),
            ("Стоп", self.stop),
            ("Нулирай Zoom", self.reset_zoom),
            ("Номенклатура", self.open_catalog),
            ("Запази Шоу", self.save_show),
            ("Зареди Шоу", self.load_show),
            ("Експорт CSV", self.export_csv_file),
            ("Изтрий всичко", self.clear_all_events),
            ("EMERGENCY STOP", self.emergency_stop),
        ]:
            btn = QPushButton(text)
            if "EMERGENCY" in text:
                btn.setStyleSheet("background: #aa0000; color: white; font-weight: bold;")
            elif "Номенклатура" in text:
                btn.setStyleSheet("background: #1e40af; color: white; font-weight: bold;")
            elif "Изтрий всичко" in text:
                btn.setStyleSheet("background: #663300; color: #ffcc88;")
            btn.clicked.connect(slot)
            controls.addWidget(btn)

        self.btn_add_here = QPushButton("➕ Добави артикул тук (0.00 с)")
        self.btn_add_here.setStyleSheet("background: #2e7d32; color: white; font-weight: bold;")
        self.btn_add_here.setToolTip(
            "Ако НЯМА селекция → избор на артикул за маркираното време.\n"
            "Ако ИМА селекция → сменя артикула на избраното събитие."
        )
        self.btn_add_here.clicked.connect(self.add_article_at_selected_time)
        controls.addWidget(self.btn_add_here)

        self.btn_marker = QPushButton("📍 Маркер (M)")
        self.btn_marker.setStyleSheet("background: #2563eb; color: white; font-weight: bold;")
        self.btn_marker.setToolTip(
            "Добавя маркер за време без артикул — само ориентир.\n"
            "Когато поставите артикул върху маркер → местят се заедно.\n"
            "Ctrl+Десен клик върху маркер → изтрива го."
        )
        self.btn_marker.clicked.connect(self._add_time_marker_at_cursor)
        controls.addWidget(self.btn_marker)

        layout.addLayout(controls)

        # ---- View mode selector row ----
        view_row = QHBoxLayout()
        view_row.addWidget(QLabel("Изглед:"))
        self.combo_view = QComboBox()
        for label, key in VIEW_MODES:
            self.combo_view.addItem(label, key)
        self.combo_view.setMinimumWidth(220)
        self.combo_view.currentIndexChanged.connect(self._on_view_changed)
        view_row.addWidget(self.combo_view)
        view_row.addStretch()
        layout.addLayout(view_row)

        self.timeline = Timeline()
        self.timeline.time_selected.connect(self.on_time_selected)
        self.timeline.add_event_at_time.connect(self.on_quick_add)
        self.timeline.event_moved.connect(self.on_timeline_event_moved)
        self.timeline.event_deleted.connect(self.on_timeline_event_deleted)
        self.timeline.insert_requested.connect(self.open_quick_article_popup)
        self.timeline.edit_event_requested.connect(self.on_edit_event_requested)
        self.timeline.selection_changed.connect(self._on_selection_changed)
        self.timeline.selection_moved.connect(self._on_selection_moved)
        self.timeline.copy_requested.connect(self._copy_selected)
        self.timeline.paste_requested.connect(self._paste_clipboard)
        self.timeline.delete_selected_requested.connect(self.delete_event)
        self.timeline.select_all_requested.connect(self._select_all_events)
        self.timeline.time_marker_added.connect(self._add_time_marker)
        self.timeline.time_marker_deleted.connect(self._delete_time_marker)
        self.timeline.markers_moved.connect(self._on_markers_moved)
        layout.addWidget(self.timeline, stretch=3)

        self.ins_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Insert), self)
        self.ins_shortcut.activated.connect(self.on_insert_pressed)

        bottom = QHBoxLayout()
        box = QGroupBox("Ново събитие")
        box.setMaximumWidth(340)
        form = QGridLayout(box)

        self.combo_article = QComboBox()
        self.combo_article.currentIndexChanged.connect(self.on_article_selected)

        self.spin_time = QDoubleSpinBox()
        self.spin_time.setRange(0.0, 3600.0)
        self.spin_time.setDecimals(2)
        self.spin_time.setSingleStep(0.1)
        self.spin_time.setToolTip(
            "Време на ЕФЕКТА (визуален пик).\n"
            "FIRE командата се изчислява като: това време − Prefire."
        )
        self.spin_time.valueChanged.connect(self._update_add_here_button)

        self.spin_prefire = QDoubleSpinBox()
        self.spin_prefire.setRange(0.0, MAX_PREFIRE)
        self.spin_prefire.setDecimals(2)
        self.spin_prefire.setSingleStep(0.1)
        self.spin_prefire.setToolTip(
            "Колко секунди ПРЕДИ ефекта да се отвори каналът (FIRE)."
        )
        self.spin_prefire.valueChanged.connect(self._update_fire_preview)

        self.spin_mod = QSpinBox()
        self.spin_mod.setRange(1, MODULES_COUNT)
        self.spin_chan = QSpinBox()
        self.spin_chan.setRange(1, CHANNELS_PER_MODULE)
        self.chk_auto_next = QCheckBox("Авто-следващ свободен канал")
        self.chk_auto_next.setChecked(True)

        btn_add = QPushButton("Добави (или Ins)")
        btn_add.clicked.connect(self.add_manual_event)
        btn_del = QPushButton("Изтрий избраното (Del)")
        btn_del.clicked.connect(self.delete_event)
        btn_clear = QPushButton("Изтрий всичко")
        btn_clear.clicked.connect(self.clear_all_events)

        self.lbl_fire_preview = QLabel("FIRE ще е на: 0.00 с")
        self.lbl_fire_preview.setStyleSheet("color: #34d399; font-weight: bold; padding: 3px;")

        form.addWidget(QLabel("Артикул:"), 0, 0)
        form.addWidget(self.combo_article, 0, 1)
        form.addWidget(QLabel("Време на ЕФЕКТ (с):"), 1, 0)
        form.addWidget(self.spin_time, 1, 1)
        form.addWidget(QLabel("Prefire (с):"), 2, 0)
        form.addWidget(self.spin_prefire, 2, 1)
        form.addWidget(self.lbl_fire_preview, 3, 0, 1, 2)
        form.addWidget(QLabel("Модул:"), 4, 0)
        form.addWidget(self.spin_mod, 4, 1)
        form.addWidget(QLabel("Канал:"), 5, 0)
        form.addWidget(self.spin_chan, 5, 1)
        form.addWidget(self.chk_auto_next, 6, 0, 1, 2)
        form.addWidget(btn_add, 7, 0, 1, 2)
        form.addWidget(btn_del, 8, 0)
        form.addWidget(btn_clear, 8, 1)
        bottom.addWidget(box)

        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels([
            "FIRE (с)", "Prefire (с)", "Ефект (с)", "Артикул",
            "Модул", "Канал", "Статус",
        ])
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.ExtendedSelection)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setToolTip(
            "FIRE = кога се изпраща командата (= Ефект − Prefire)\n"
            "Ефект = кога публиката вижда ефекта (= маркираното време)\n"
            f"Продължителност: {DURATION_CONSTANT:.2f}с (фиксирана)"
        )
        self.table.itemChanged.connect(self.on_table_item_changed)
        self.table.itemSelectionChanged.connect(self._on_table_selection_changed)

        self.del_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Delete), self.table)
        self.del_shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
        self.del_shortcut.activated.connect(self.delete_event)

        bottom.addWidget(self.table)
        layout.addLayout(bottom, stretch=2)

        self.reload_catalog_combo()
        self._update_fire_preview()
        self._update_add_here_button()

    # ------------------------------------------------------------------
    # View mode
    # ------------------------------------------------------------------
    def _on_view_changed(self, _idx: int):
        mode = self.combo_view.currentData()
        if mode:
            self.timeline.set_view_mode(mode)

    # ------------------------------------------------------------------
    # Time markers
    # ------------------------------------------------------------------
    def _add_time_marker_at_cursor(self):
        t = round(self.timeline.canvas.current_time, 3)
        self._add_time_marker(t)

    def _add_time_marker(self, t):
        if self.show_manager.add_time_marker(t):
            print(f"[MARKER] Добавен маркер на {t:.2f}с")
            self._sync_timeline_duration()
            self.refresh_events()

    def _delete_time_marker(self, index):
        t = self.show_manager.delete_time_marker(index)
        if t is not None:
            self.refresh_events()

    def _on_markers_moved(self):
        self.show_manager.time_markers.sort()
        self._sync_timeline_duration()
        self.refresh_events()

    def _sync_time_markers(self):
        self.timeline.set_time_markers(self.show_manager.time_markers)

    def _sync_timeline_duration(self):
        if self.duration > 0:
            new_duration = max(self.duration, 1.0)
        else:
            max_event_effect = max(
                (e.effect_time for e in self.show_manager.events), default=0.0
            )
            max_marker = max(self.show_manager.time_markers, default=0.0)
            new_duration = max(
                DEFAULT_TIMELINE_DURATION,
                max_event_effect + 10.0,
                max_marker + 10.0,
            )
        self.timeline.set_timeline_duration(new_duration)
        self.spin_time.setMaximum(new_duration)

    # ------------------------------------------------------------------
    # Selection management
    # ------------------------------------------------------------------
    def _on_selection_changed(self):
        canvas = self.timeline.canvas
        valid = set(range(len(self.show_manager.events)))
        canvas.selected_event_indices &= valid
        if canvas.selected_event_idx not in valid:
            canvas.selected_event_idx = -1

        self.table.blockSignals(True)
        sm = self.table.selectionModel()
        sm.clearSelection()
        for idx in canvas.selected_event_indices:
            if 0 <= idx < self.table.rowCount():
                sm.select(
                    self.table.model().index(idx, 0),
                    QItemSelectionModel.SelectionFlag.Select
                    | QItemSelectionModel.SelectionFlag.Rows
                )
        self.table.blockSignals(False)
        self._update_add_here_button()

    def _on_table_selection_changed(self):
        rows = sorted({idx.row() for idx in self.table.selectedIndexes()})
        canvas = self.timeline.canvas
        canvas.selected_event_indices = set(rows)
        if rows:
            cur = self.table.currentRow()
            canvas.selected_event_idx = cur if cur in rows else rows[0]
        else:
            canvas.selected_event_idx = -1
        canvas.update()
        self._update_add_here_button()

    def _on_selection_moved(self):
        canvas = self.timeline.canvas
        sel_objs = [
            canvas.events[i] for i in canvas.selected_event_indices
            if 0 <= i < len(canvas.events)
        ]
        sel_ids = {id(e) for e in sel_objs}
        primary_obj = (
            canvas.events[canvas.selected_event_idx]
            if 0 <= canvas.selected_event_idx < len(canvas.events) else None
        )
        self.show_manager.events.sort(key=lambda x: x.time)
        new_sel = {
            i for i, e in enumerate(self.show_manager.events)
            if id(e) in sel_ids
        }
        canvas.selected_event_indices = new_sel
        if primary_obj is not None:
            canvas.selected_event_idx = next(
                (i for i, e in enumerate(self.show_manager.events)
                 if e is primary_obj), -1
            )
        self._sync_timeline_duration()
        self.refresh_events()

    def _select_all_events(self):
        canvas = self.timeline.canvas
        canvas.selected_event_indices = set(range(len(self.show_manager.events)))
        if self.show_manager.events:
            canvas.selected_event_idx = len(self.show_manager.events) - 1
        canvas.update()
        self._on_selection_changed()

    def _copy_selected(self):
        canvas = self.timeline.canvas
        if not canvas.selected_event_indices:
            return
        objs = [
            canvas.events[i] for i in sorted(canvas.selected_event_indices)
            if 0 <= i < len(canvas.events)
        ]
        if not objs:
            return
        base = min(e.effect_time for e in objs)
        self._clipboard = [
            {
                "offset": round(e.effect_time - base, 3),
                "article": e.article,
                "prefire": e.prefire,
                "color": e.color,
            } for e in objs
        ]

    def _paste_clipboard(self):
        if not self._clipboard:
            return
        base_time = round(self.timeline.canvas.current_time, 3)
        used = {(e.module, e.channel) for e in self.show_manager.events}
        new_events = []
        for clip in self._clipboard:
            slot = None
            for m in range(1, MODULES_COUNT + 1):
                for c in range(1, CHANNELS_PER_MODULE + 1):
                    if (m, c) not in used:
                        slot = (m, c)
                        used.add(slot)
                        break
                if slot:
                    break
            if not slot:
                QMessageBox.warning(
                    self, "Няма свободни канали",
                    "Не може да поставите всички събития — каналите свършиха."
                )
                break
            target_effect = base_time + clip["offset"]
            fire_time = max(0.0, round(target_effect - clip["prefire"], 3))
            ev = PyroEvent(
                slot[0], slot[1], fire_time, DURATION_CONSTANT,
                clip["prefire"], clip["article"], False, clip["color"],
            )
            new_events.append(ev)
            self.show_manager.events.append(ev)
        if new_events:
            self.show_manager.events.sort(key=lambda x: x.time)
            new_ids = {id(e) for e in new_events}
            canvas = self.timeline.canvas
            canvas.selected_event_indices = {
                i for i, e in enumerate(self.show_manager.events)
                if id(e) in new_ids
            }
            if canvas.selected_event_indices:
                canvas.selected_event_idx = min(canvas.selected_event_indices)
            self._sync_timeline_duration()
            self.refresh_events()

    # ------------------------------------------------------------------
    # UI helpers
    # ------------------------------------------------------------------
    def _show_pending_error(self):
        if self._pending_error:
            msg = self._pending_error
            self._pending_error = None
            QMessageBox.critical(self, "Хардуерна грешка", msg)

    def _queue_error(self, msg):
        if not self._pending_error:
            self._pending_error = msg
            self._error_timer.start(50)

    def _update_add_here_button(self):
        if not hasattr(self, "btn_add_here"):
            return
        canvas = self.timeline.canvas
        sel_n = len(canvas.selected_event_indices)
        if sel_n > 1:
            self.btn_add_here.setText(f"✏️ Смени артикул на {sel_n} избрани")
            self.btn_add_here.setStyleSheet("background: #1e40af; color: white; font-weight: bold;")
        elif sel_n == 1:
            idx = next(iter(canvas.selected_event_indices))
            if 0 <= idx < len(self.show_manager.events):
                ev = self.show_manager.events[idx]
                self.btn_add_here.setText(
                    f"✏️ Смени артикул на избрания ({ev.effect_time:.2f} с)"
                )
                self.btn_add_here.setStyleSheet("background: #1e40af; color: white; font-weight: bold;")
        else:
            self.btn_add_here.setText(
                f"➕ Добави артикул тук ({self.spin_time.value():.2f} с)"
            )
            self.btn_add_here.setStyleSheet("background: #2e7d32; color: white; font-weight: bold;")
        self._update_fire_preview()

    def _update_fire_preview(self):
        if hasattr(self, "lbl_fire_preview"):
            effect = self.spin_time.value()
            prefire = self.spin_prefire.value()
            fire = max(0.0, effect - prefire)
            extra = " (⚠️ FIRE преди началото)" if effect < prefire else ""
            self.lbl_fire_preview.setText(f"FIRE ще е на: {fire:.2f} с{extra}")

    @staticmethod
    def _ensure_extension(path, ext):
        if not os.path.splitext(path)[1]:
            return path + ext
        return path

    # ------------------------------------------------------------------
    # Article adding / editing
    # ------------------------------------------------------------------
    def add_article_at_selected_time(self):
        canvas = self.timeline.canvas
        if len(canvas.selected_event_indices) > 1:
            self._change_article_for_many()
            return
        if canvas.selected_event_idx >= 0 and canvas.selected_event_idx < len(self.show_manager.events):
            self.open_quick_article_popup_for_event(canvas.selected_event_idx)
        else:
            self.open_quick_article_popup(round(self.spin_time.value(), 2))

    def _change_article_for_many(self):
        canvas = self.timeline.canvas
        indices = sorted(canvas.selected_event_indices)
        if not indices or not self.catalog.items:
            return
        if self._popup_open:
            return
        self._popup_open = True
        try:
            popup = QuickArticlePopup(self.catalog, round(self.spin_time.value(), 2), self)
            popup.setWindowTitle(f"Смяна на артикул за {len(indices)} избрани събития")
            if popup.exec() != QDialog.DialogCode.Accepted or not popup.selected_item:
                return
            item = popup.selected_item
            color = self.catalog.get_color_for_article(item.name)
            moved_objs = []
            for idx in indices:
                if 0 <= idx < len(self.show_manager.events):
                    e = self.show_manager.events[idx]
                    e.article = item.name
                    e.prefire = round(item.prefire, 3)
                    e.duration = DURATION_CONSTANT
                    e.color = color
                    moved_objs.append(e)
            self.show_manager.events.sort(key=lambda x: x.time)
            new_ids = {id(e) for e in moved_objs}
            canvas.selected_event_indices = {
                i for i, e in enumerate(self.show_manager.events)
                if id(e) in new_ids
            }
            if canvas.selected_event_indices:
                canvas.selected_event_idx = min(canvas.selected_event_indices)
            self.refresh_events()
        finally:
            self._popup_open = False

    def on_insert_pressed(self):
        self.add_article_at_selected_time()

    def on_edit_event_requested(self, event_index):
        self.open_quick_article_popup_for_event(event_index)

    def open_quick_article_popup(self, target_time):
        if self._popup_open:
            return
        if not self.catalog.items:
            QMessageBox.warning(self, "Празен каталог",
                                "Няма добавени артикули в Номенклатурата!")
            return
        self._popup_open = True
        try:
            popup = QuickArticlePopup(self.catalog, target_time, self)
            if popup.exec() == QDialog.DialogCode.Accepted and popup.selected_item:
                item = popup.selected_item
                self.spin_time.setValue(target_time)
                self.spin_prefire.setValue(item.prefire)
                idx = self.combo_article.findText(item.name, Qt.MatchFlag.MatchStartsWith)
                if idx >= 0:
                    self.combo_article.blockSignals(True)
                    self.combo_article.setCurrentIndex(idx)
                    self.combo_article.blockSignals(False)
                self.add_manual_event()
        finally:
            self._popup_open = False

    def open_quick_article_popup_for_event(self, event_index):
        if self._popup_open:
            return
        if not self.catalog.items:
            QMessageBox.warning(self, "Празен каталог",
                                "Няма добавени артикули в Номенклатурата!")
            return
        if not (0 <= event_index < len(self.show_manager.events)):
            return
        event = self.show_manager.events[event_index]
        target_time = event.effect_time
        self._popup_open = True
        try:
            popup = QuickArticlePopup(self.catalog, target_time, self)
            popup.setWindowTitle(
                f"Смяна на артикул (съществуващ ефект в {target_time:.2f} сек.)"
            )
            if popup.exec() != QDialog.DialogCode.Accepted or not popup.selected_item:
                return
            item = popup.selected_item
            new_fire = max(0.0, round(target_time - item.prefire, 3))
            new_effect = round(new_fire + item.prefire, 3)
            if abs(new_effect - round(target_time, 3)) > 0.001:
                reply = QMessageBox.warning(
                    self, "Ефектът ще се измести",
                    f"Prefire ({item.prefire:.2f}с) е по-дълъг от времето на "
                    f"ефекта ({target_time:.2f}с).\n\n"
                    f"Ефектът ще бъде изместен на {new_effect:.2f}с.\n\n"
                    f"Продължаване?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                if reply != QMessageBox.StandardButton.Yes:
                    return
            event.article = item.name
            event.prefire = round(item.prefire, 3)
            event.duration = DURATION_CONSTANT
            event.color = self.catalog.get_color_for_article(item.name)
            event.time = new_fire
            self.show_manager.events.sort(key=lambda x: x.time)
            new_idx = next(
                (i for i, e in enumerate(self.show_manager.events) if e is event), -1
            )
            canvas = self.timeline.canvas
            canvas.selected_event_idx = new_idx
            canvas.selected_event_indices = {new_idx} if new_idx >= 0 else set()
            self.refresh_events()
        finally:
            self._popup_open = False

    def reload_catalog_combo(self):
        self.combo_article.blockSignals(True)
        self.combo_article.clear()
        self.combo_article.addItem("-- Избери артикул --", None)
        for item in self.catalog.items:
            self.combo_article.addItem(
                f"{item.name} (Prefire: {item.prefire:.2f}с)", item
            )
        self.combo_article.setCurrentIndex(0)
        self.combo_article.blockSignals(False)

    def on_article_selected(self, idx):
        item = self.combo_article.itemData(idx)
        if isinstance(item, CatalogItem):
            self.spin_prefire.setValue(item.prefire)

    def open_catalog(self):
        dlg = CatalogDialog(self.catalog, self)
        dlg.exec()
        self.reload_catalog_combo()

    # ------------------------------------------------------------------
    # Audio / playback + visualization data
    # ------------------------------------------------------------------
    def load_audio(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Избери аудио", "", "Audio (*.mp3 *.wav *.ogg)"
        )
        if not path:
            return
        try:
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            self.current_waveform, self.duration = self.processor.load_audio(path)
            self.audio_path = path
            self.media_player.setSource(QUrl.fromLocalFile(path))
            self.timeline.set_audio(self.current_waveform, self.duration)
            self._sync_timeline_duration()
            self._compute_visualizations(path, self.current_waveform)
        except Exception as e:
            QMessageBox.critical(self, "Грешка", str(e))
        finally:
            QApplication.restoreOverrideCursor()

    def _compute_visualizations(self, path, y):
        try:
            print("[VIZ] Изчисляване на beats...")
            beats = self.processor.detect_beats(y)
            self.timeline.set_beats(beats)
            print(f"[VIZ] {len(beats)} beats")

            print("[VIZ] Изчисляване на onsets...")
            onsets = self.processor.detect_onsets(y)
            self.timeline.set_onsets(onsets)
            print(f"[VIZ] {len(onsets)} onsets")

            print("[VIZ] Изчисляване на стерео peaks...")
            y_stereo = self.processor.load_audio_stereo(path)
            left, right = self.processor.compute_stereo_peaks(y_stereo)
            self.timeline.set_stereo_peaks(left, right)

            print("[VIZ] Изчисляване на спектрограма...")
            img = self.processor.compute_spectrogram_image(y, 2000, 256)
            self.timeline.set_spectrogram_image(img)

            print("[VIZ] Изчисляване на freq colors...")
            n_peaks = self.timeline.canvas.get_num_peaks()
            if n_peaks > 0:
                colors = self.processor.compute_freq_colors(y, n_peaks)
                self.timeline.set_freq_colors(colors)

            print("[VIZ] Готово.")
        except Exception as e:
            print(f"[VIZ] Грешка при изчисление: {e}")

    def auto_sync(self):
        if self.current_waveform is None:
            QMessageBox.information(self, "Няма аудио",
                                    "Заредете аудио, за да използвате авто-синхронизация.")
            return
        beats = self.processor.detect_beats(self.current_waveform)
        selected = self.combo_article.currentData()
        art_name = selected.name if isinstance(selected, CatalogItem) else "Авто-ритъм"
        color = (
            self.catalog.get_color_for_article(art_name)
            if isinstance(selected, CatalogItem) else DEFAULT_GROUP_COLOR
        )
        self.show_manager.auto_sync_to_beats(
            beats, self.spin_prefire.value(), art_name, color
        )
        canvas = self.timeline.canvas
        canvas.selected_event_idx = -1
        canvas.selected_event_indices = set()
        canvas.hovered_event_idx = -1
        self._sync_timeline_duration()
        self.refresh_events()

    def on_time_selected(self, t):
        if self.audio_path and self.duration > 0:
            self.media_player.setPosition(int(t * 1000))
        else:
            self._manual_time = t
            self.timeline.canvas.current_time = t
            self.timeline.canvas.update()
        self.spin_time.setValue(t)

    def on_quick_add(self, t):
        self.spin_time.setValue(t)
        self.open_quick_article_popup(round(t, 2))

    def on_timeline_event_moved(self):
        canvas = self.timeline.canvas
        dragged_obj = None
        if 0 <= canvas.selected_event_idx < len(canvas.events):
            dragged_obj = canvas.events[canvas.selected_event_idx]
        self.show_manager.events.sort(key=lambda x: x.time)
        self.show_manager.time_markers.sort()
        if dragged_obj is not None:
            new_idx = next(
                (i for i, e in enumerate(self.show_manager.events) if e is dragged_obj), -1
            )
            canvas.selected_event_idx = new_idx
            canvas.selected_event_indices = {new_idx} if new_idx >= 0 else set()
        self._sync_timeline_duration()
        self.refresh_events()

    def on_timeline_event_deleted(self, index):
        self.show_manager.remove_event(index)
        canvas = self.timeline.canvas
        canvas.selected_event_idx = -1
        canvas.selected_event_indices = set()
        canvas.hovered_event_idx = -1
        self.refresh_events()

    def add_manual_event(self):
        selected = self.combo_article.currentData()
        if selected is None:
            self.open_quick_article_popup(round(self.spin_time.value(), 2))
            return
        mod = self.spin_mod.value()
        chan = self.spin_chan.value()
        existing = self.show_manager.find_duplicate_channel(mod, chan)
        if existing is not None:
            reply = QMessageBox.warning(
                self, "Дублиран канал!",
                f"ВНИМАНИЕ: Модул {mod}, Канал {chan} вече е използван "
                f"на {existing.time:.2f} сек.!\n\n"
                f"Сигурни ли сте, че искате да го използвате повторно?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return
        art_name = selected.name
        color = self.catalog.get_color_for_article(art_name)
        self.show_manager.add_event(
            mod, chan, self.spin_time.value(),
            self.spin_prefire.value(), art_name, color,
        )
        self.combo_article.blockSignals(True)
        self.combo_article.setCurrentIndex(0)
        self.combo_article.blockSignals(False)
        self._sync_timeline_duration()
        self.refresh_events()
        if self.chk_auto_next.isChecked():
            next_slot = self.show_manager.get_next_free_channel(mod, chan)
            if next_slot is not None:
                self.spin_mod.setValue(next_slot[0])
                self.spin_chan.setValue(next_slot[1])
            else:
                QMessageBox.information(self, "Край на каналите",
                                        "Всички канали на всички модули са заети!")

    def on_table_item_changed(self, item):
        row, col = item.row(), item.column()
        if row < 0 or row >= len(self.show_manager.events) or col == 6:
            return
        ev = self.show_manager.events[row]
        text = item.text().strip().replace(",", ".")
        try:
            if col == 0:
                ev.time = round(max(0.0, float(text)), 3)
            elif col == 1:
                old_effect = ev.effect_time
                new_prefire = round(max(0.0, float(text)), 3)
                if new_prefire > old_effect:
                    new_prefire = round(old_effect, 3)
                ev.prefire = new_prefire
                ev.time = max(0.0, round(old_effect - new_prefire, 3))
            elif col == 2:
                effect = max(ev.prefire, float(text))
                ev.time = max(0.0, round(effect - ev.prefire, 3))
            elif col == 3:
                if text:
                    ev.article = text
                    ev.color = self.catalog.get_color_for_article(text)
            elif col == 4:
                val = int(text)
                if not (1 <= val <= MODULES_COUNT):
                    raise ValueError("Модулът трябва да е 1..15")
                dup = self.show_manager.find_duplicate_channel(val, ev.channel, ignore_index=row)
                if dup is not None:
                    QMessageBox.warning(self, "Дублиран канал!",
                                        f"Модул {val}, Канал {ev.channel} е зает на {dup.time:.2f} сек.!")
                ev.module = val
            elif col == 5:
                val = int(text)
                if not (1 <= val <= CHANNELS_PER_MODULE):
                    raise ValueError("Каналът трябва да е 1..192")
                dup = self.show_manager.find_duplicate_channel(ev.module, val, ignore_index=row)
                if dup is not None:
                    QMessageBox.warning(self, "Дублиран канал!",
                                        f"Модул {ev.module}, Канал {val} е зает на {dup.time:.2f} сек.!")
                ev.channel = val
            self.show_manager.events.sort(key=lambda x: x.time)
            canvas = self.timeline.canvas
            new_idx = next(
                (i for i, e in enumerate(self.show_manager.events) if e is ev), -1
            )
            if canvas.selected_event_idx == row:
                canvas.selected_event_idx = new_idx
            if row in canvas.selected_event_indices:
                canvas.selected_event_indices.discard(row)
                if new_idx >= 0:
                    canvas.selected_event_indices.add(new_idx)
        except ValueError as err:
            QMessageBox.warning(self, "Невалидна стойност",
                                f"Моля, въведете коректно число.\n({err})")
        self._sync_timeline_duration()
        self.refresh_events()

    def delete_event(self):
        canvas = self.timeline.canvas
        indices = sorted(canvas.selected_event_indices, reverse=True)
        if not indices:
            indices = sorted({idx.row() for idx in self.table.selectedIndexes()}, reverse=True)
        if not indices:
            return
        n = len(indices)
        if n > 1:
            reply = QMessageBox.question(self, "Изтриване",
                                         f"Да изтрия ли {n} събития?",
                                         QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
            if reply != QMessageBox.StandardButton.Yes:
                return
        for row in indices:
            if 0 <= row < len(self.show_manager.events):
                self.show_manager.events.pop(row)
        canvas.selected_event_idx = -1
        canvas.selected_event_indices = set()
        canvas.hovered_event_idx = -1
        self.refresh_events()

    def clear_all_events(self):
        if not self.show_manager.events and not self.show_manager.time_markers:
            return
        n_ev = len(self.show_manager.events)
        n_mk = len(self.show_manager.time_markers)
        reply = QMessageBox.question(
            self, "Потвърждение",
            f"Изтриване на {n_ev} събития и {n_mk} маркера?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self.show_manager.clear_all()
            self.show_manager.clear_markers()
            canvas = self.timeline.canvas
            canvas.selected_event_idx = -1
            canvas.selected_event_indices = set()
            canvas.hovered_event_idx = -1
            self.spin_mod.setValue(1)
            self.spin_chan.setValue(1)
            self._sync_timeline_duration()
            self.refresh_events()

    def refresh_events(self):
        canvas = self.timeline.canvas
        valid = set(range(len(self.show_manager.events)))
        canvas.selected_event_indices &= valid
        if canvas.selected_event_idx not in valid:
            canvas.selected_event_idx = -1
        if canvas.hovered_event_idx not in valid:
            canvas.hovered_event_idx = -1

        self.table.blockSignals(True)
        evs = self.show_manager.events
        self.timeline.set_events(evs)
        self._sync_time_markers()
        counts = Counter((e.module, e.channel) for e in evs)
        dupes = {k for k, v in counts.items() if v > 1}
        self.table.setRowCount(len(evs))
        for r, e in enumerate(evs):
            is_dup = (e.module, e.channel) in dupes
            status_text = "Изстрелян" if e.fired else (
                "ДУБЛИРАН КАНАЛ!" if is_dup else "Готов"
            )
            status_item = QTableWidgetItem(status_text)
            status_item.setFlags(status_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            items = [
                QTableWidgetItem(f"{e.time:.2f}"),
                QTableWidgetItem(f"{e.prefire:.2f}"),
                QTableWidgetItem(f"{e.effect_time:.2f}"),
                QTableWidgetItem(e.article),
                QTableWidgetItem(str(e.module)),
                QTableWidgetItem(str(e.channel)),
                status_item,
            ]
            items[3].setBackground(QColor(e.color))
            c = QColor(e.color)
            lum = (c.red() * 299 + c.green() * 587 + c.blue() * 114) / 1000
            items[3].setForeground(QColor("#000") if lum > 128 else QColor("#fff"))
            for cc, it in enumerate(items):
                if is_dup and cc != 3:
                    it.setBackground(QColor("#551111"))
                    it.setForeground(QColor("#ffaaaa"))
                self.table.setItem(r, cc, it)
        self.table.blockSignals(False)
        self._on_selection_changed()
        canvas.update()

    def play(self):
        self._manual_time = self.timeline.canvas.current_time
        if self.audio_path and self.duration > 0:
            pos = self.media_player.position() / 1000.0
            for e in self.show_manager.events:
                if not e.fired and e.time < pos - MAX_LATE_FIRE_SECONDS:
                    e.fired = True
            self.media_player.play()
        else:
            self._manual_playing = True
            self._manual_elapsed.restart()
        self.timer.start()

    def pause(self):
        if self.audio_path and self.duration > 0:
            self.media_player.pause()
        else:
            self._manual_playing = False
        self.timer.stop()

    def stop(self):
        if self.audio_path and self.duration > 0:
            self.media_player.stop()
        self._manual_playing = False
        self._manual_time = 0.0
        self.timer.stop()
        self.hardware.emergency_stop()
        self.show_manager.reset_events()
        self.timeline.update_time(0.0, 0, len(self.show_manager.events),
                                  len(self.show_manager.time_markers))
        self.refresh_events()

    def reset_zoom(self):
        self.timeline.reset_zoom()

    def emergency_stop(self):
        self.pause()
        self.hardware.emergency_stop()
        QMessageBox.critical(self, "EMERGENCY STOP",
                             "Авариен стоп към всички модули!")

    def update_playback(self):
        if self.audio_path and self.duration > 0:
            cur = self.media_player.position() / 1000.0
        else:
            if self._manual_playing:
                self._manual_time += self.timer.interval() / 1000.0
            cur = self._manual_time
            self.timeline.canvas.current_time = cur
            if cur > self.timeline.canvas.duration:
                self._sync_timeline_duration()

        fired_cnt = 0
        changed = False
        for e in self.show_manager.events:
            if not e.fired and cur >= e.time:
                e.fired = True
                changed = True
                if cur - e.time > MAX_LATE_FIRE_SECONDS:
                    print(f"[SKIP] Пропуснато M{e.module}:C{e.channel} "
                          f"(закъснение {cur - e.time:.2f}s)")
                    continue
                status = self.hardware.send_fire_command(
                    e.module, e.channel, DURATION_CONSTANT
                )
                if status == "failed":
                    self._queue_error(f"Неуспешна команда към Модул {e.module}! "
                                      f"Шоуто е спряно.")
                    self.timeline.update_time(
                        cur, fired_cnt, len(self.show_manager.events),
                        len(self.show_manager.time_markers)
                    )
                    self.refresh_events()
                    self.pause()
                    return
            if e.fired:
                fired_cnt += 1
        self.timeline.update_time(
            cur, fired_cnt, len(self.show_manager.events),
            len(self.show_manager.time_markers)
        )
        if changed:
            self.refresh_events()

    def save_show(self):
        p, _ = QFileDialog.getSaveFileName(self, "Запази шоу", "", "JSON (*.json)")
        if p:
            p = self._ensure_extension(p, ".json")
            self.show_manager.save_show(p)

    def load_show(self):
        p, _ = QFileDialog.getOpenFileName(self, "Зареди шоу", "", "JSON (*.json)")
        if p:
            try:
                self.show_manager.load_show(p)
                canvas = self.timeline.canvas
                canvas.selected_event_idx = -1
                canvas.selected_event_indices = set()
                canvas.hovered_event_idx = -1
                self._sync_timeline_duration()
                self.refresh_events()
            except Exception as e:
                QMessageBox.critical(self, "Грешка", f"Не може да се зареди: {e}")

    def export_csv_file(self):
        if not self.show_manager.events:
            QMessageBox.warning(self, "Няма данни", "Списъкът със събития е празен.")
            return
        p, _ = QFileDialog.getSaveFileName(
            self, "Експортирай за Excel", "pyro_show.csv", "CSV (*.csv)"
        )
        if p:
            p = self._ensure_extension(p, ".csv")
            self.show_manager.export_csv(p)
            QMessageBox.information(self, "Готово", "Схемата е експортирана успешно!")

    def closeEvent(self, event):
        try:
            self.hardware.emergency_stop()
        except Exception:
            pass
        self.hardware.close()
        event.accept()


if __name__ == "__main__":
    qt_app = QApplication(sys.argv)
    window = MainWindow(PyroAppInfo())
    window.show()
    sys.exit(qt_app.exec())
