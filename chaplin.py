import cv2
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
import os
from pynput import keyboard
import asyncio
import sounddevice as sd
from kokoro import KPipeline
from ollama import AsyncClient as OllamaClient

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget,
    QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QComboBox,
    QScrollArea, QFrame, QTextEdit, QSizePolicy,
)
from PyQt6.QtGui import QImage, QPixmap, QFont
from PyQt6.QtCore import Qt, QThread, QObject, pyqtSignal, QTimer, QSettings


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_CONTRACTIONS = {
    "dont": "don't", "cant": "can't", "wont": "won't", "didnt": "didn't",
    "isnt": "isn't", "arent": "aren't", "wasnt": "wasn't", "werent": "weren't",
    "hasnt": "hasn't", "havent": "haven't", "hadnt": "hadn't",
    "wouldnt": "wouldn't", "couldnt": "couldn't", "shouldnt": "shouldn't",
    "mustnt": "mustn't", "neednt": "needn't",
    "im": "I'm", "ive": "I've", "id": "I'd",
    "youre": "you're", "youve": "you've", "youll": "you'll", "youd": "you'd",
    "hes": "he's", "shes": "she's", "theyre": "they're",
    "theyve": "they've", "theyll": "they'll", "theyd": "they'd",
    "were": "we're", "weve": "we've", "well": "we'll", "wed": "we'd",
    "thats": "that's", "whats": "what's", "whos": "who's",
    "theres": "there's", "heres": "here's", "wheres": "where's",
    "its": "it's", "lets": "let's",
}

_VOICES = [
    ("American Female – Heart (default)", "af_heart"),
    ("American Female – Bella",           "af_bella"),
    ("American Female – Nicole",          "af_nicole"),
    ("American Female – Sky",             "af_sky"),
    ("American Male – Adam",              "am_adam"),
    ("American Male – Michael",           "am_michael"),
    ("British Female – Emma",             "bf_emma"),
    ("British Female – Isabella",         "bf_isabella"),
    ("British Male – George",             "bm_george"),
    ("British Male – Lewis",              "bm_lewis"),
]


def _rule_based(raw: str) -> str:
    text = raw.lower().strip()

    def fix_word(m):
        return _CONTRACTIONS.get(m.group(0), m.group(0))

    text = re.sub(r"\b[a-z']+\b", fix_word, text)
    if text and text[-1] not in '.!?':
        text += '.'
    return text


# ---------------------------------------------------------------------------
# Auto-sizing text editor for confirm bar
# ---------------------------------------------------------------------------

def _camera_name(index: int) -> str:
    try:
        with open(f"/sys/class/video4linux/video{index}/name") as f:
            return f"{f.read().strip()} ({index})"
    except OSError:
        return f"Camera {index}"


def _enumerate_cameras() -> list[tuple[int, str]]:
    """Return [(index, display_name), ...] for cameras that can deliver frames."""
    import glob
    results = []
    devices = sorted(glob.glob("/dev/video*"))
    indices = []
    for dev in devices:
        try:
            indices.append(int(dev.replace("/dev/video", "")))
        except ValueError:
            pass
    if not indices:
        indices = list(range(4))
    for idx in indices:
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            ret, _ = cap.read()
            cap.release()
            if ret:
                results.append((idx, _camera_name(idx)))
    return results or [(0, "Camera 0")]


class _ConfirmEdit(QTextEdit):
    """QTextEdit that emits enter_pressed on bare Enter (Shift+Enter = newline)
    and resizes itself to fit its content automatically."""

    enter_pressed = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptRichText(False)
        self.setLineWrapMode(QTextEdit.LineWrapMode.WidgetWidth)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.document().contentsChanged.connect(self._fit_to_content)

    def keyPressEvent(self, event):
        if (event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
                and not (event.modifiers() & Qt.KeyboardModifier.ShiftModifier)):
            self.enter_pressed.emit()
        else:
            super().keyPressEvent(event)

    def _fit_to_content(self):
        vw = self.viewport().width()
        if vw > 0:
            self.document().setTextWidth(vw)
        doc_h = int(self.document().size().height())
        margins = self.contentsMargins()
        fw = self.frameWidth()
        total = doc_h + margins.top() + margins.bottom() + 2 * fw + 4
        self.setFixedHeight(max(40, total))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_to_content()


# ---------------------------------------------------------------------------
# Signal bridge — lets Chaplin (non-Qt threads) talk to the UI safely
# ---------------------------------------------------------------------------

class SignalBridge(QObject):
    status_changed    = pyqtSignal(str)
    raw_ready         = pyqtSignal(int, str)
    clean_ready       = pyqtSignal(int, str)
    voice_started     = pyqtSignal(int, str)
    confirm_requested = pyqtSignal(int, str)   # Phase 5


# ---------------------------------------------------------------------------
# Webcam thread
# ---------------------------------------------------------------------------

class WebcamThread(QThread):
    frame_ready       = pyqtSignal(QImage)
    clip_ready        = pyqtSignal(str)
    recording_changed = pyqtSignal(bool)

    THUMB_W = 160
    THUMB_H = 120

    def __init__(self, chaplin):
        super().__init__()
        self.chaplin = chaplin
        self._running = True
        self._last_recording = False

    def run(self):
        cap = cv2.VideoCapture(self.chaplin.camera_index)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640 // self.chaplin.res_factor)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480 // self.chaplin.res_factor)
        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        record_interval  = 1.0 / self.chaplin.fps
        display_interval = 1.0 / self.chaplin.display_fps

        last_record_time  = time.time()
        last_display_time = 0.0   # emit first frame immediately
        out = None
        output_path = ""
        frame_count = 0

        while self._running:
            now = time.time()
            if now - last_record_time < record_interval:
                self.msleep(5)
                continue

            ret, frame = cap.read()
            if not ret:
                self.msleep(5)
                continue

            last_record_time = now
            recording = self.chaplin.recording

            if recording != self._last_recording:
                self._last_recording = recording
                self.recording_changed.emit(recording)

            # Thumbnail — colour, mirrored, throttled to display_fps
            if now - last_display_time >= display_interval:
                last_display_time = now
                display = cv2.flip(frame, 1)
                if recording:
                    cv2.circle(display, (display.shape[1] - 15, 15), 8, (0, 0, 255), -1)
                thumb = cv2.resize(display, (self.THUMB_W, self.THUMB_H))
                rgb   = cv2.cvtColor(thumb, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb.shape
                qimg  = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
                self.frame_ready.emit(qimg.copy())

            # Grayscale encode only needed when recording
            if recording:
                enc = [int(cv2.IMWRITE_JPEG_QUALITY), self.chaplin.frame_compression]
                _, buf = cv2.imencode('.jpg', frame, enc)
                compressed = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
                if out is None:
                    output_path = (self.chaplin.output_prefix
                                   + str(time.time_ns() // 1_000_000) + '.mp4')
                    out = cv2.VideoWriter(
                        output_path, cv2.VideoWriter_fourcc(*'mp4v'),
                        self.chaplin.fps, (frame_w, frame_h), False)
                out.write(compressed)
                frame_count += 1

            elif out is not None:
                out.release()
                out = None
                if frame_count >= self.chaplin.fps * 2:
                    self.clip_ready.emit(output_path)
                else:
                    if os.path.exists(output_path):
                        os.remove(output_path)
                frame_count = 0

        if out is not None:
            out.release()
            if os.path.exists(output_path):
                os.remove(output_path)
        cap.release()

    def stop(self):
        self._running = False


# ---------------------------------------------------------------------------
# Utterance block  (one per recording session)
# ---------------------------------------------------------------------------

class UtteranceBlock(QWidget):
    _ROW_META = {
        'raw':   ('RAW',   'background:#3a3a3a;color:#888;',  'color:#666;'),
        'clean': ('CLEAN', 'background:#1e4020;color:#7cbb7c;', 'color:#ccc;'),
        'voice': ('VOICE', 'background:#0e3a4a;color:#4ec9b0;', 'color:#4ec9b0;'),
    }

    _FONT_SIZES = [11, 13, 15, 18, 22]

    def __init__(self, seq_num: int, raw_text: str):
        super().__init__()
        self.seq_num = seq_num
        self._row_widgets: dict[str, QWidget] = {}
        self._text_labels: dict[str, QLabel]  = {}
        self._row_visible  = {'raw': True, 'clean': True, 'voice': True}
        self._voice_set    = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 4)
        layout.setSpacing(3)

        for name in ('raw', 'clean', 'voice'):
            badge_text, badge_style, text_style = self._ROW_META[name]

            row = QWidget()
            h = QHBoxLayout(row)
            h.setContentsMargins(0, 0, 0, 0)
            h.setSpacing(8)

            badge = QLabel(badge_text)
            badge.setFixedWidth(46)
            badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
            badge.setStyleSheet(
                f"{badge_style} font-size:10px; font-weight:bold;"
                " padding:2px 0; border-radius:3px;"
            )

            lbl = QLabel()
            lbl.setWordWrap(True)
            lbl.setStyleSheet(text_style)
            lbl.setFont(QFont("Ubuntu Sans",13))
            lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            lbl.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)

            h.addWidget(badge)
            h.addWidget(lbl, stretch=1)

            self._row_widgets[name] = row
            self._text_labels[name] = lbl
            layout.addWidget(row)

        self._text_labels['raw'].setText(raw_text)
        self._text_labels['clean'].setText('⟳ correcting…')
        self._row_widgets['voice'].setVisible(False)   # hidden until set_voice

        # Confirm bar (Phase 5)
        self._confirm_bar = self._build_confirm_bar()
        layout.addWidget(self._confirm_bar)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet("color:#2a2a2a; margin-top:4px;")
        layout.addWidget(sep)

        self.setStyleSheet("background:transparent;")

    # ------------------------------------------------------------------
    # Row content updates
    # ------------------------------------------------------------------

    def set_font_size(self, size: int):
        f = QFont("Ubuntu Sans",size)
        for lbl in self._text_labels.values():
            lbl.setFont(f)
        if hasattr(self, '_confirm_edit'):
            self._confirm_edit.setFont(f)
            self._confirm_edit._fit_to_content()

    def set_clean(self, text: str):
        self._text_labels['clean'].setText(text)

    def set_voice(self, text: str):
        self._voice_set = True
        self._text_labels['voice'].setText(text)
        self._row_widgets['voice'].setVisible(
            bool(text) and self._row_visible['voice']
        )

    # ------------------------------------------------------------------
    # Phase 4 — visibility
    # ------------------------------------------------------------------

    def set_row_visible(self, name: str, visible: bool):
        self._row_visible[name] = visible
        if name == 'voice':
            # Only show voice row if it has content AND toggle is on
            self._row_widgets['voice'].setVisible(visible and self._voice_set)
        elif name in self._row_widgets:
            self._row_widgets[name].setVisible(visible)

    # ------------------------------------------------------------------
    # Phase 5 — confirm bar
    # ------------------------------------------------------------------

    def _build_confirm_bar(self):
        bar = QWidget()
        bar.setStyleSheet("background:#1a2530; border-radius:4px;")
        v = QVBoxLayout(bar)
        v.setContentsMargins(8, 6, 8, 6)
        v.setSpacing(4)

        # Top row: label + buttons
        top = QWidget()
        top.setStyleSheet("background:transparent;")
        h = QHBoxLayout(top)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(6)

        hint = QLabel("confirm before speaking  ·  Enter to speak, Shift+Enter for newline")
        hint.setStyleSheet("color:#557; font-size:10px;")
        h.addWidget(hint)
        h.addStretch()

        speak_btn = QPushButton("Speak ↵")
        speak_btn.setStyleSheet(
            "QPushButton{background:#2a6ea5;color:#fff;font-weight:bold;"
            "border:none;padding:4px 12px;border-radius:4px;}"
            "QPushButton:hover{background:#3a7eb5;}"
        )
        speak_btn.clicked.connect(self._do_confirm)
        h.addWidget(speak_btn)

        cancel_btn = QPushButton("Cancel")
        cancel_btn.setStyleSheet(
            "QPushButton{background:#4a2020;color:#e05050;font-weight:bold;"
            "border:none;padding:4px 10px;border-radius:4px;}"
            "QPushButton:hover{background:#5a3030;}"
        )
        cancel_btn.clicked.connect(self._do_dismiss)
        h.addWidget(cancel_btn)

        v.addWidget(top)

        # Editable text area
        self._confirm_edit = _ConfirmEdit()
        self._confirm_edit.setStyleSheet(
            "QTextEdit{background:#111;color:#ddd;border:1px solid #445;"
            "border-radius:3px;padding:4px 6px;}"
        )
        self._confirm_edit.setFont(QFont("Ubuntu Sans",13))
        self._confirm_edit.enter_pressed.connect(self._do_confirm)
        v.addWidget(self._confirm_edit)

        bar.setVisible(False)
        return bar

    def show_confirm(self, text: str, on_confirm, on_dismiss):
        self._on_confirm_cb = on_confirm
        self._on_dismiss_cb = on_dismiss
        self._confirm_edit.setPlainText(text)
        self._confirm_bar.setVisible(True)
        self._confirm_edit.setFocus()
        self._confirm_edit.selectAll()
        # Defer fit until layout has resolved the viewport width
        QTimer.singleShot(0, self._confirm_edit._fit_to_content)

    def _do_confirm(self):
        text = self._confirm_edit.toPlainText().strip()
        self._confirm_bar.setVisible(False)
        self._on_confirm_cb(text)

    def _do_dismiss(self):
        self._confirm_bar.setVisible(False)
        self._on_dismiss_cb()


# ---------------------------------------------------------------------------
# Conversation widget  (scrollable container of UtteranceBlocks)
# ---------------------------------------------------------------------------

class ConversationWidget(QScrollArea):
    def __init__(self, chaplin, parent=None):
        super().__init__(parent)
        self.chaplin = chaplin
        self.setWidgetResizable(True)
        self.setStyleSheet("QScrollArea{background:#1a1a1a; border:none;}")
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        self._container = QWidget()
        self._container.setStyleSheet("background:#1a1a1a;")
        self._layout = QVBoxLayout(self._container)
        self._layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self._layout.setContentsMargins(4, 8, 4, 16)
        self._layout.setSpacing(0)

        self.setWidget(self._container)
        self._blocks: dict[int, UtteranceBlock] = {}
        self.row_visible = {'raw': True, 'clean': True, 'voice': True}
        self._font_size = 13

    def add_utterance(self, seq_num: int, raw_text: str):
        block = UtteranceBlock(seq_num, raw_text)
        for name, visible in self.row_visible.items():
            block.set_row_visible(name, visible)
        block.set_font_size(self._font_size)
        self._blocks[seq_num] = block
        self._layout.addWidget(block)
        QTimer.singleShot(60, self._scroll_to_bottom)

    def update_clean(self, seq_num: int, text: str):
        if seq_num in self._blocks:
            self._blocks[seq_num].set_clean(text)

    def show_confirm(self, seq_num: int, text: str):
        if seq_num in self._blocks:
            self._blocks[seq_num].show_confirm(
                text,
                on_confirm=lambda t: self.chaplin.confirm(seq_num, t),
                on_dismiss=lambda:   self.chaplin.dismiss(seq_num),
            )
            QTimer.singleShot(60, self._scroll_to_bottom)

    def show_manual_confirm(self, seq_num: int):
        if seq_num in self._blocks:
            self._blocks[seq_num].show_confirm(
                "",
                on_confirm=lambda t: (
                    self.chaplin.speak_manual(seq_num, t)
                    if t.strip()
                    else self.chaplin.dismiss_manual(seq_num)
                ),
                on_dismiss=lambda: self.chaplin.dismiss_manual(seq_num),
            )
            QTimer.singleShot(60, self._scroll_to_bottom)

    def update_voice(self, seq_num: int, text: str):
        if seq_num in self._blocks:
            self._blocks[seq_num].set_voice(text)

    def set_font_size(self, size: int):
        self._font_size = size
        for block in self._blocks.values():
            block.set_font_size(size)

    def set_all_row_visible(self, name: str, visible: bool):
        self.row_visible[name] = visible
        for block in self._blocks.values():
            block.set_row_visible(name, visible)

    def _scroll_to_bottom(self):
        sb = self.verticalScrollBar()
        sb.setValue(sb.maximum())


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------

class MainWindow(QMainWindow):

    def __init__(self, chaplin):
        super().__init__()
        self.chaplin = chaplin
        self.setWindowTitle('Chaplin')
        self.setMinimumSize(560, 480)
        self.resize(720, 600)
        self.setStyleSheet("background:#1a1a1a; color:#eee;")
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        root.addWidget(self._build_header())
        root.addWidget(self._build_toggle_strip())

        self.conversation = ConversationWidget(chaplin)
        root.addWidget(self.conversation, stretch=1)

        self._start_webcam_thread()
        self._restore_settings()

    # ------------------------------------------------------------------
    # Header
    # ------------------------------------------------------------------

    def _build_header(self):
        # Enumerate cameras first so the indicator can show the right initial state
        self._cameras = _enumerate_cameras()

        header = QWidget()
        header.setFixedHeight(178)
        header.setStyleSheet("background:#111; border-bottom:1px solid #2a2a2a;")
        h = QHBoxLayout(header)
        h.setContentsMargins(10, 10, 10, 10)
        h.setSpacing(14)

        # Thumbnail
        self.thumbnail = QLabel()
        self.thumbnail.setFixedSize(WebcamThread.THUMB_W, WebcamThread.THUMB_H)
        self.thumbnail.setStyleSheet("background:#000; border:1px solid #444;")
        h.addWidget(self.thumbnail)

        # Middle: indicator (clickable) + status line
        mid = QVBoxLayout()
        mid.setSpacing(6)

        self.rec_indicator = QPushButton()
        self.rec_indicator.setFlat(True)
        self.rec_indicator.setCursor(Qt.CursorShape.PointingHandCursor)
        self.rec_indicator.clicked.connect(self.chaplin.toggle_recording)
        mid.addWidget(self.rec_indicator)

        self.status_label = QLabel()
        self.status_label.setStyleSheet("color:#555;")
        mid.addWidget(self.status_label)

        mid.addStretch()
        h.addLayout(mid)
        h.addStretch()

        # Right: three labelled rows — labels right-aligned, controls left-aligned
        right = QVBoxLayout()
        right.setSpacing(8)
        right.setAlignment(Qt.AlignmentFlag.AlignVCenter)

        LABEL_W   = 64
        COMBO_W   = 260
        lbl_ss    = "color:#777;"
        combo_ss  = (
            "QComboBox{background:#2a2a2a;color:#eee;border:1px solid #444;"
            "padding:4px 8px;border-radius:4px;}"
            "QComboBox QAbstractItemView{background:#2a2a2a;color:#eee;}"
        )

        def _row(text):
            w = QWidget(); w.setStyleSheet("background:transparent;")
            hl = QHBoxLayout(w); hl.setContentsMargins(0, 0, 0, 0); hl.setSpacing(8)
            lbl = QLabel(text)
            lbl.setFixedWidth(LABEL_W)
            lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            lbl.setStyleSheet(lbl_ss)
            hl.addWidget(lbl)
            return w, hl

        # Mode
        mode_row, mr = _row("Mode:")
        self.mode_btn = QPushButton("Auto")
        self.mode_btn.setCheckable(True)
        self.mode_btn.setChecked(False)
        self.mode_btn.setFixedWidth(COMBO_W)
        self.mode_btn.setStyleSheet(self._mode_btn_style(False))
        self.mode_btn.toggled.connect(self._on_mode_toggled)
        mr.addWidget(self.mode_btn)
        right.addWidget(mode_row)

        # Voice
        voice_row, vr = _row("Voice:")
        self.voice_combo = QComboBox()
        self.voice_combo.setFixedWidth(COMBO_W)
        for lbl_text, voice_id in _VOICES:
            self.voice_combo.addItem(lbl_text, userData=voice_id)
        self.voice_combo.setCurrentIndex(0)
        self.voice_combo.currentIndexChanged.connect(self._on_voice_changed)
        self.voice_combo.setStyleSheet(combo_ss)
        vr.addWidget(self.voice_combo)
        right.addWidget(voice_row)

        # Camera
        camera_row, cr = _row("Camera:")
        self.camera_combo = QComboBox()
        self.camera_combo.setFixedWidth(COMBO_W)
        for idx, name in self._cameras:
            self.camera_combo.addItem(name, userData=idx)
        self.camera_combo.currentIndexChanged.connect(self._on_camera_changed)
        self.camera_combo.setStyleSheet(combo_ss)
        self.camera_combo.setEnabled(len(self._cameras) > 1)
        cr.addWidget(self.camera_combo)
        right.addWidget(camera_row)

        h.addLayout(right)

        self._update_indicator(recording=False)
        return header

    def _update_indicator(self, recording: bool):
        if recording:
            color, hover = "#e05050", "#ff6060"
            text, status = "●  Recording", "Click or press Alt to stop"
        elif not self._cameras:
            color, hover = "#c8b400", "#d8c400"
            text, status = "●  No Camera", "No camera detected"
        else:
            color, hover = "#50c850", "#60d860"
            text, status = "●  Ready", "Click or press Alt to start recording"
        self.rec_indicator.setText(text)
        self.rec_indicator.setStyleSheet(
            f"QPushButton{{color:{color};font-size:15px;font-weight:bold;"
            "background:transparent;border:none;text-align:left;padding:0;}"
            f"QPushButton:hover{{color:{hover};}}")
        self.status_label.setText(status)

    # ------------------------------------------------------------------
    # Toggle strip  (Phase 4)
    # ------------------------------------------------------------------

    def _build_toggle_strip(self):
        strip = QWidget()
        strip.setFixedHeight(36)
        strip.setStyleSheet("background:#151515; border-bottom:1px solid #252525;")
        h = QHBoxLayout(strip)
        h.setContentsMargins(12, 4, 12, 4)
        h.setSpacing(6)

        type_btn = QPushButton("✎ Type")
        type_btn.setFixedHeight(24)
        type_btn.setStyleSheet(
            "QPushButton{background:#2a3a4a;color:#7ab;font-size:11px;"
            "font-weight:bold;border:none;padding:2px 10px;border-radius:3px;}"
            "QPushButton:hover{background:#3a4a5a;}"
        )
        type_btn.clicked.connect(self._on_type_clicked)
        h.addWidget(type_btn)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.VLine)
        sep.setStyleSheet("color:#333; margin:4px 4px;")
        h.addWidget(sep)

        lbl = QLabel("Show:")
        lbl.setStyleSheet("color:#555; font-size:11px;")
        h.addWidget(lbl)

        self._row_btns: dict[str, QPushButton] = {}
        for name in ('raw', 'clean', 'voice'):
            btn = QPushButton(name.upper())
            btn.setCheckable(True)
            btn.setChecked(True)
            btn.setFixedHeight(24)
            btn.setStyleSheet(self._toggle_btn_style(True))
            btn.toggled.connect(
                lambda checked, n=name, b=btn: self._on_row_toggle(n, checked, b))
            h.addWidget(btn)
            self._row_btns[name] = btn

        h.addStretch()

        # Font size controls
        font_lbl = QLabel("A")
        font_lbl.setStyleSheet("color:#555; font-size:10px; margin-right:2px;")
        h.addWidget(font_lbl)

        self._font_dec_btn = QPushButton("−")
        self._font_dec_btn.setFixedSize(24, 24)
        self._font_dec_btn.setStyleSheet(self._toggle_btn_style(True))
        self._font_dec_btn.clicked.connect(self._on_font_decrease)
        h.addWidget(self._font_dec_btn)

        self._font_size_label = QLabel("13")
        self._font_size_label.setFixedWidth(24)
        self._font_size_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._font_size_label.setStyleSheet("color:#777; font-size:11px;")
        h.addWidget(self._font_size_label)

        self._font_inc_btn = QPushButton("+")
        self._font_inc_btn.setFixedSize(24, 24)
        self._font_inc_btn.setStyleSheet(self._toggle_btn_style(True))
        self._font_inc_btn.clicked.connect(self._on_font_increase)
        h.addWidget(self._font_inc_btn)

        return strip

    # ------------------------------------------------------------------
    # Webcam thread + signal wiring
    # ------------------------------------------------------------------

    def _start_webcam_thread(self):
        self.webcam_thread = WebcamThread(self.chaplin)
        self.webcam_thread.frame_ready.connect(self._on_frame)
        self.webcam_thread.clip_ready.connect(self._on_clip_ready)
        self.webcam_thread.recording_changed.connect(self._on_recording_changed)

        sigs = self.chaplin.signals
        sigs.status_changed.connect(self._on_status_changed)
        sigs.raw_ready.connect(self.conversation.add_utterance)
        sigs.clean_ready.connect(self.conversation.update_clean)
        sigs.voice_started.connect(self.conversation.update_voice)
        sigs.confirm_requested.connect(self.conversation.show_confirm)

        self.webcam_thread.start()

    def _on_frame(self, image: QImage):
        self.thumbnail.setPixmap(QPixmap.fromImage(image))

    def _on_clip_ready(self, path: str):
        self.chaplin.executor.submit(self.chaplin.perform_inference, path)

    def _on_recording_changed(self, recording: bool):
        self._update_indicator(recording)

    def _on_status_changed(self, msg: str):
        # Only update status text; don't touch the indicator dot/color
        self.status_label.setText(msg)

    # ------------------------------------------------------------------
    # Controls
    # ------------------------------------------------------------------

    def _on_mode_toggled(self, checked: bool):
        self.chaplin.confirm_mode = checked
        self.mode_btn.setText("Confirm" if checked else "Auto")
        self.mode_btn.setStyleSheet(self._mode_btn_style(checked))

    def _on_voice_changed(self, index: int):
        self.chaplin.tts_voice = self.voice_combo.itemData(index)

    def _on_row_toggle(self, name: str, checked: bool, btn: QPushButton):
        btn.setStyleSheet(self._toggle_btn_style(checked))
        self.conversation.set_all_row_visible(name, checked)

    def _on_font_increase(self):
        sizes = UtteranceBlock._FONT_SIZES
        cur = self.conversation._font_size
        idx = sizes.index(cur) if cur in sizes else 1
        if idx < len(sizes) - 1:
            new_size = sizes[idx + 1]
            self.conversation.set_font_size(new_size)
            self._font_size_label.setText(str(new_size))
        self._font_dec_btn.setEnabled(self.conversation._font_size > sizes[0])
        self._font_inc_btn.setEnabled(self.conversation._font_size < sizes[-1])

    def _on_font_decrease(self):
        sizes = UtteranceBlock._FONT_SIZES
        cur = self.conversation._font_size
        idx = sizes.index(cur) if cur in sizes else 1
        if idx > 0:
            new_size = sizes[idx - 1]
            self.conversation.set_font_size(new_size)
            self._font_size_label.setText(str(new_size))
        self._font_dec_btn.setEnabled(self.conversation._font_size > sizes[0])
        self._font_inc_btn.setEnabled(self.conversation._font_size < sizes[-1])

    def _on_camera_changed(self, combo_index: int):
        idx = self.camera_combo.itemData(combo_index)
        if idx == self.chaplin.camera_index:
            return
        was_recording = self.chaplin.recording
        self.chaplin.recording = False
        self.chaplin.camera_index = idx
        self._restart_webcam_thread()
        if was_recording:
            self.chaplin.recording = True

    def _restart_webcam_thread(self):
        self.webcam_thread.stop()
        self.webcam_thread.wait(3000)
        self.webcam_thread = WebcamThread(self.chaplin)
        self.webcam_thread.frame_ready.connect(self._on_frame)
        self.webcam_thread.clip_ready.connect(self._on_clip_ready)
        self.webcam_thread.recording_changed.connect(self._on_recording_changed)
        self.webcam_thread.start()

    def _on_type_clicked(self):
        seq_num = self.chaplin.current_sequence
        self.chaplin.current_sequence += 1
        # raw_ready uses a direct connection on the main thread, so the block
        # exists before show_manual_confirm is called.
        self.chaplin.signals.raw_ready.emit(seq_num, "✎ manual entry")
        self.conversation.show_manual_confirm(seq_num)

    def keyPressEvent(self, event):
        if (event.key() == Qt.Key.Key_Alt and not event.isAutoRepeat()):
            self.chaplin.toggle_recording()
            event.accept()
        else:
            super().keyPressEvent(event)

    # ------------------------------------------------------------------
    # Styles
    # ------------------------------------------------------------------

    @staticmethod
    def _mode_btn_style(active: bool) -> str:
        if active:
            return ("QPushButton{background:#3a6ea5;color:#fff;font-weight:bold;"
                    "border:none;padding:5px 10px;border-radius:4px;}"
                    "QPushButton:hover{background:#4a7eb5;}")
        return ("QPushButton{background:#2a2a2a;color:#aaa;font-weight:bold;"
                "border:1px solid #444;padding:5px 10px;border-radius:4px;}"
                "QPushButton:hover{background:#333;}")

    @staticmethod
    def _toggle_btn_style(active: bool) -> str:
        if active:
            return ("QPushButton{background:#1e3a1e;color:#7cbb7c;font-size:11px;"
                    "font-weight:bold;border:none;padding:2px 10px;border-radius:3px;}"
                    "QPushButton:hover{background:#2a4a2a;}")
        return ("QPushButton{background:#222;color:#555;font-size:11px;"
                "font-weight:bold;border:1px solid #2a2a2a;padding:2px 10px;border-radius:3px;}"
                "QPushButton:hover{background:#2a2a2a;}")

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Settings persistence
    # ------------------------------------------------------------------

    _SETTINGS_ORG = "TrionicLabs"
    _SETTINGS_APP = "Chaplin"

    def _restore_settings(self):
        s = QSettings(self._SETTINGS_ORG, self._SETTINGS_APP)

        # Window geometry
        if s.contains("window/size"):
            self.resize(s.value("window/size"))
        if s.contains("window/pos"):
            self.move(s.value("window/pos"))

        # Confirm mode toggle
        if s.value("confirm_mode", False, type=bool):
            self.mode_btn.setChecked(True)

        # Voice selector
        voice = s.value("tts_voice", "af_heart", type=str)
        for i, (_, vid) in enumerate(_VOICES):
            if vid == voice:
                self.voice_combo.setCurrentIndex(i)
                break

        # Row visibility toggles
        for name, btn in self._row_btns.items():
            visible = s.value(f"row_visible/{name}", True, type=bool)
            if not visible:
                btn.setChecked(False)   # triggers _on_row_toggle → hides rows

        # Camera
        saved_cam = s.value("camera_index", 0, type=int)
        for i, (idx, _) in enumerate(self._cameras):
            if idx == saved_cam:
                self.camera_combo.setCurrentIndex(i)
                self.chaplin.camera_index = idx
                break

        # Font size
        size = s.value("font_size", 13, type=int)
        if size != 13:
            sizes = UtteranceBlock._FONT_SIZES
            if size not in sizes:
                size = min(sizes, key=lambda x: abs(x - size))
            self.conversation.set_font_size(size)
            self._font_size_label.setText(str(size))
            self._font_dec_btn.setEnabled(size > sizes[0])
            self._font_inc_btn.setEnabled(size < sizes[-1])

    def _save_settings(self):
        s = QSettings(self._SETTINGS_ORG, self._SETTINGS_APP)
        s.setValue("window/size", self.size())
        s.setValue("window/pos", self.pos())
        s.setValue("confirm_mode", self.chaplin.confirm_mode)
        s.setValue("tts_voice", self.chaplin.tts_voice)
        for name, visible in self.conversation.row_visible.items():
            s.setValue(f"row_visible/{name}", visible)
        s.setValue("font_size", self.conversation._font_size)
        s.setValue("camera_index", self.chaplin.camera_index)

    def closeEvent(self, event):
        self.chaplin.recording = False
        self._save_settings()
        self.webcam_thread.stop()
        self.webcam_thread.wait(3000)
        self.chaplin._listener.stop()
        self.chaplin.loop.call_soon_threadsafe(self.chaplin.loop.stop)
        self.chaplin.async_thread.shutdown(wait=False)
        self.chaplin.executor.shutdown(wait=False)
        event.accept()


# ---------------------------------------------------------------------------
# Chaplin controller
# ---------------------------------------------------------------------------

class Chaplin:
    def __init__(self):
        self.vsr_model    = None
        self.recording    = False
        self.confirm_mode = False

        self.executor = ThreadPoolExecutor(max_workers=1)

        self.output_prefix    = "webcam"
        self.camera_index     = 0
        self.res_factor       = 3
        self.fps              = 16
        self.display_fps      = 6
        self.frame_interval   = 1 / self.fps
        self.frame_compression = 25

        self.tts_pipeline = KPipeline(lang_code='a')
        self.tts_voice    = 'af_heart'

        self.ollama_client = OllamaClient()
        self.llm_model     = 'llama3.2:3b'
        self.llm_timeout   = 8.0

        # SignalBridge must be created AFTER QApplication — set in launch_app()
        self.signals = None

        self.loop         = asyncio.new_event_loop()
        self.async_thread = ThreadPoolExecutor(max_workers=1)
        self.async_thread.submit(self._run_event_loop)

        self.next_sequence_to_speak = 0
        self.current_sequence       = 0
        self.speaking_lock          = None
        self._pending_confirms: dict[int, tuple[asyncio.Event, list]] = {}
        self._init_async_resources()

        self._last_toggle = 0.0
        self._alt_held = False
        self._combo_while_alt = False
        self._listener = keyboard.Listener(
            on_press=self._on_key_press,
            on_release=self._on_key_release,
        )
        self._listener.start()

    def _run_event_loop(self):
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()

    def _init_async_resources(self):
        asyncio.run_coroutine_threadsafe(
            self._create_async_lock(), self.loop).result()

    async def _create_async_lock(self):
        self.speaking_lock      = asyncio.Lock()
        self.speaking_condition = asyncio.Condition(self.speaking_lock)

    _ALT_KEYS = frozenset([
        keyboard.Key.alt, keyboard.Key.alt_l,
        keyboard.Key.alt_r, keyboard.Key.alt_gr,
    ])

    def _on_key_press(self, key):
        if key in self._ALT_KEYS:
            self._alt_held = True
            self._combo_while_alt = False
        elif self._alt_held:
            # Another key pressed while Alt is held — this is a combo (Alt+Tab etc.)
            self._combo_while_alt = True

    def _on_key_release(self, key):
        if key in self._ALT_KEYS:
            if self._alt_held and not self._combo_while_alt:
                # Bare Alt press+release — toggle recording
                self.toggle_recording()
            self._alt_held = False
            self._combo_while_alt = False

    def toggle_recording(self):
        # Debounce: ignore rapid duplicate triggers (pynput + Qt can both fire)
        now = time.time()
        if now - self._last_toggle < 0.3:
            return
        self._last_toggle = now
        self.recording = not self.recording

    # ------------------------------------------------------------------
    # Confirm / dismiss  (called from Qt main thread via ConversationWidget)
    # ------------------------------------------------------------------

    def confirm(self, seq_num: int, text: str):
        if seq_num in self._pending_confirms:
            event, result = self._pending_confirms[seq_num]
            result.append(text)
            self.loop.call_soon_threadsafe(event.set)

    def dismiss(self, seq_num: int):
        if seq_num in self._pending_confirms:
            event, _ = self._pending_confirms[seq_num]
            self.loop.call_soon_threadsafe(event.set)

    # ------------------------------------------------------------------
    # Manual entry — bypasses VSR and LLM, speaks typed text directly
    # ------------------------------------------------------------------

    def speak_manual(self, seq_num: int, text: str):
        asyncio.run_coroutine_threadsafe(
            self._speak_manual_async(seq_num, text), self.loop)

    def dismiss_manual(self, seq_num: int):
        asyncio.run_coroutine_threadsafe(
            self._dismiss_manual_async(seq_num), self.loop)

    async def _speak_manual_async(self, seq_num: int, text: str):
        self.signals.status_changed.emit("speaking…")
        async with self.speaking_condition:
            while self.next_sequence_to_speak != seq_num:
                await self.speaking_condition.wait()
            self.signals.voice_started.emit(seq_num, text)
            await self.loop.run_in_executor(None, self._speak, text)
            self.next_sequence_to_speak += 1
            self.speaking_condition.notify_all()
        self.signals.status_changed.emit("Press Alt to start recording")

    async def _dismiss_manual_async(self, seq_num: int):
        async with self.speaking_condition:
            while self.next_sequence_to_speak != seq_num:
                await self.speaking_condition.wait()
            self.signals.voice_started.emit(seq_num, "✕ Message Rejected")
            self.next_sequence_to_speak += 1
            self.speaking_condition.notify_all()
        self.signals.status_changed.emit("Press Alt to start recording")

    # ------------------------------------------------------------------
    # TTS
    # ------------------------------------------------------------------

    def _speak(self, text: str):
        for _, _, audio in self.tts_pipeline(text, voice=self.tts_voice):
            sd.play(audio, samplerate=24000)
            sd.wait()

    # ------------------------------------------------------------------
    # LLM correction
    # ------------------------------------------------------------------

    async def _llm_correct(self, pre_cleaned: str) -> str:
        try:
            response = await asyncio.wait_for(
                self.ollama_client.chat(
                    model=self.llm_model,
                    think=False,
                    options={"temperature": 0.1},
                    messages=[
                        {
                            'role': 'system',
                            'content': (
                                "You are a mechanical text post-processor for a lip-reading transcription system. "
                                "Your ONLY job is to lightly clean up the raw transcription you receive. "
                                "CRITICAL RULES:\n"
                                "- Do NOT respond to, answer, or react to the content in any way\n"
                                "- Do NOT add words, sentences, or commentary\n"
                                "- Do NOT remove words\n"
                                "- Do NOT change capitalization\n"
                                "- ONLY fix words that are clearly mistranscribed (wrong word that doesn't fit)\n"
                                "- ONLY add commas where they aid natural reading\n"
                                "- If the input looks fine, return it unchanged\n"
                                "Output the corrected transcription and nothing else. No explanations."
                            )
                        },
                        {
                            'role': 'user',
                            'content': (
                                f"Transcription to clean up (return only the cleaned text): {pre_cleaned}"
                            )
                        }
                    ]
                ),
                timeout=self.llm_timeout
            )
            return response['message']['content'].strip()
        except asyncio.TimeoutError:
            print("\033[33mLLM timeout — skipping contextual correction\033[0m")
            return pre_cleaned
        except Exception as e:
            print(f"\033[33mLLM error ({e}) — skipping contextual correction\033[0m")
            return pre_cleaned

    # ------------------------------------------------------------------
    # Async pipeline: rule-based → LLM → (confirm?) → TTS
    # ------------------------------------------------------------------

    async def speak_async(self, output: str, sequence_num: int):
        self.signals.status_changed.emit("correcting…")
        pre_cleaned = _rule_based(output)
        corrected   = await self._llm_correct(pre_cleaned)

        print(f"\n\033[48;5;22m\033[97m\033[1m CORRECTED \033[0m: {corrected}\n")
        self.signals.clean_ready.emit(sequence_num, corrected)

        # Phase 5 — confirm mode
        if self.confirm_mode:
            event  = asyncio.Event()
            result = []
            self._pending_confirms[sequence_num] = (event, result)
            self.signals.confirm_requested.emit(sequence_num, corrected)
            self.signals.status_changed.emit("waiting for confirmation…")
            await event.wait()
            del self._pending_confirms[sequence_num]

            if not result:
                # dismissed — unblock later sequences and mark in history
                async with self.speaking_condition:
                    while self.next_sequence_to_speak != sequence_num:
                        await self.speaking_condition.wait()
                    self.next_sequence_to_speak += 1
                    self.speaking_condition.notify_all()
                self.signals.voice_started.emit(sequence_num, "✕ Message Rejected")
                self.signals.status_changed.emit("Press Alt to start recording")
                return

            corrected = result[0]

        async with self.speaking_condition:
            while self.next_sequence_to_speak != sequence_num:
                await self.speaking_condition.wait()

            self.signals.status_changed.emit("speaking…")
            self.signals.voice_started.emit(sequence_num, corrected)
            await self.loop.run_in_executor(None, self._speak, corrected)

            self.next_sequence_to_speak += 1
            self.speaking_condition.notify_all()

        self.signals.status_changed.emit("Press Alt to start recording")
        return corrected

    # ------------------------------------------------------------------
    # VSR inference (runs in ThreadPoolExecutor)
    # ------------------------------------------------------------------

    def perform_inference(self, video_path: str):
        self.signals.status_changed.emit("processing…")
        try:
            output = self.vsr_model(video_path)
        finally:
            if os.path.exists(video_path):
                os.remove(video_path)

        print(f"\n\033[48;5;21m\033[97m\033[1m RAW OUTPUT \033[0m: {output}\n")

        sequence_num = self.current_sequence
        self.current_sequence += 1

        self.signals.raw_ready.emit(sequence_num, output)

        asyncio.run_coroutine_threadsafe(
            self.speak_async(output, sequence_num), self.loop)

        return {"output": output}

    # ------------------------------------------------------------------
    # Entry point
    # ------------------------------------------------------------------

    def launch_app(self):
        app = QApplication(sys.argv)
        app.setStyle('Fusion')
        app.setFont(QFont("Ubuntu Sans", 13))
        # QObject must be created after QApplication
        self.signals = SignalBridge()
        window = MainWindow(self)
        window.show()
        app.exec()
