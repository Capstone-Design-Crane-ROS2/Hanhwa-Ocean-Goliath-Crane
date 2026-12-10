"""Start screen of the demo window: the goliath crane turning on its
platform (frames from make_hero.py in assets/hero/) with "Goliath Crane"
in the middle. The title comes in over the first 3 s each time the screen
is shown: the letters close in from wide spacing while fading up and
rising a little.

Shown beside the controls while the window is idle; the frames stop (no
CPU) while a run is prepared or plays. Missing frames: still.jpg, else
plain black with the title.
"""
import time
from pathlib import Path

from PyQt5.QtCore import QByteArray, QRectF, Qt, QTimer
from PyQt5.QtGui import (QColor, QFont, QFontDatabase, QImage,
                         QLinearGradient, QPainter)
from PyQt5.QtWidgets import QWidget

HERO_DIR = Path(__file__).resolve().parent / "assets" / "hero"
FPS = 15
TITLE = "GOLIATH CRANE"
# Michroma (SIL OFL, assets/fonts): a wide geometric display face
FONT_FILE = Path(__file__).resolve().parent / "assets" / "fonts" \
    / "Michroma-Regular.ttf"
STRETCH = 1.0             # the face is already extended
SPAN = 0.84               # title spans this share of the width
INTRO_S = 3.0


def _ease(x):
    x = max(0.0, min(1.0, x))
    return 1 - (1 - x) ** 3


class HeroView(QWidget):

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WA_OpaquePaintEvent)
        self.setMinimumWidth(320)
        # JPEG bytes kept compressed; one frame decoded per tick
        self.frames = [QByteArray(p.read_bytes())
                       for p in sorted(HERO_DIR.glob("frame_*.jpg"))]
        still = HERO_DIR / "still.jpg"
        self.still = QImage(str(still)) if still.exists() else QImage()
        self.k = 0
        self.image = self.still
        self.intro_t0 = None
        fid = QFontDatabase.addApplicationFont(str(FONT_FILE))
        fams = QFontDatabase.applicationFontFamilies(fid) if fid >= 0 else []
        self.title_family = fams[0] if fams else "Pretendard"
        self.timer = QTimer(self, interval=1000 // FPS)
        self.timer.timeout.connect(self.tick)

    def start(self):
        if not self.timer.isActive():
            self.timer.start()

    def stop(self):
        self.timer.stop()

    def hideEvent(self, event):
        self.intro_t0 = None          # play the intro again when shown
        super().hideEvent(event)

    def set_scene(self, title, note=""):
        pass                          # the start screen shows no scene text

    def tick(self):
        if self.frames:
            self.k = (self.k + 1) % len(self.frames)
            img = QImage.fromData(self.frames[self.k])
            if not img.isNull():
                self.image = img
        self.update()

    # ---- drawing -----------------------------------------------------------
    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        p.setRenderHint(QPainter.TextAntialiasing)
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), Qt.black)
        if not self.image.isNull():
            iw, ih = self.image.width(), self.image.height()
            s = max(w / iw, h / ih)            # cover the widget
            dw, dh = iw * s, ih * s
            p.drawImage(QRectF((w - dw) / 2, (h - dh) / 2, dw, dh), self.image)
        # soft dark band behind the title
        g = QLinearGradient(0, h * 0.30, 0, h * 0.70)
        g.setColorAt(0, QColor(0, 0, 0, 0))
        g.setColorAt(0.5, QColor(0, 0, 0, 120))
        g.setColorAt(1, QColor(0, 0, 0, 0))
        p.fillRect(self.rect(), g)

        if self.intro_t0 is None:     # first paint after being shown
            self.intro_t0 = time.monotonic()
        t = (time.monotonic() - self.intro_t0) / INTRO_S
        if t < 1 and not self.timer.isActive():
            QTimer.singleShot(1000 // FPS, self.update)   # finish the intro
        self.draw_title(p, w, h, t)
        p.end()

    def draw_title(self, p, w, h, t):
        """Wide extended capitals spread across the screen; in the intro
        each letter fades and slides in, from the middle outwards."""
        size = max(40, min(120, int(w * 0.052)))
        f = QFont(self.title_family)
        f.setPixelSize(size)
        p.setFont(f)
        fm = p.fontMetrics()
        chars = list(TITLE)
        widths = [fm.horizontalAdvance(c) * STRETCH for c in chars]
        gap = (w * SPAN - sum(widths)) / max(1, len(chars) - 1)
        gap = max(gap, size * 0.15)
        total = sum(widths) + gap * (len(chars) - 1)
        x = (w - total) / 2
        base = h / 2 + fm.capHeight() / 2
        mid = (len(chars) - 1) / 2
        for k, (c, cw) in enumerate(zip(chars, widths)):
            order = abs(k - mid) / max(1, mid)          # 0 middle .. 1 ends
            a = _ease((t - 0.45 * order) / 0.55)
            if c != " " and a > 0:
                col = QColor(255, 255, 255)
                col.setAlphaF(a)
                p.setPen(col)
                shift = (k - mid) * size * 0.12 * (1 - a)   # close in
                p.save()
                p.translate(x + shift, base)
                p.scale(STRETCH, 1.0)
                p.drawText(0, 0, c)
                p.restore()
            x += cw + gap
