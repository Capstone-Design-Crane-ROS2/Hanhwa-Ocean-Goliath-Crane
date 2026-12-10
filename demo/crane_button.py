"""Start button that becomes a small crane yard while the run is preparing.

Purely decorative: it is a QPushButton with the same text, signals and
enabled state as before. While set_busy(True) (preread / launching) the pill
draws, instead of its label, a goliath crane that rolls in on its rails,
brakes, lowers its spreader onto a container, locks, hoists it, and drives
off with it; then the next container is set down and the cycle repeats.

Every moving part reads one clock (elapsed ms in the cycle), so the wheels
turn by exactly the distance the crane travelled and the load hangs from the
trolley it belongs to.
"""
import math
import time

from PyQt5.QtCore import QPointF, QRectF, Qt, QTimer
from PyQt5.QtGui import QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen
from PyQt5.QtWidgets import QPushButton

# ---- the yard, in scene units (the pill is drawn 332 x 62) -------------------
W, H = 332.0, 62.0
RAIL_Y = 52.0            # top of the rail
OFF_LEFT, PARKED, OFF_RIGHT = -70.0, 166.0, 410.0
SPAN = 30.0              # half distance between the legs
GIRDER_Y = 8.0
HOOK_UP = 22.0           # spreader height when travelling
BOX_W, BOX_H = 30.0, 13.0
WHEEL_R = 2.6
CYCLE = 4200.0           # ms

# colours (overridable): black yard, light steel crane, one green accent
BG_TOP, BG_BOTTOM = "#1a1a1a", "#050505"
CRANE = "#e6e6e6"        # girder and legs
CRANE_DARK = "#9a9a9a"
STEEL = "#ffffff"
LAMP = "#76b900"         # spreader lock lamps, lamp pool
BOXES = ("#76b900", "#5e5e5e", "#d9d9d9", "#3a3a3a")


def _bezier(x1, y1, x2, y2):
    """CSS cubic-bezier easing."""
    cx, cy = 3 * x1, 3 * y1
    bx, by = 3 * (x2 - x1) - cx, 3 * (y2 - y1) - cy
    ax, ay = 1 - cx - bx, 1 - cy - by

    def ease(x):
        if x <= 0:
            return 0.0
        if x >= 1:
            return 1.0
        lo, hi, t = 0.0, 1.0, x
        for _ in range(24):
            v = ((ax * t + bx) * t + cx) * t
            if abs(v - x) < 1e-5:
                break
            lo, hi = (t, hi) if v < x else (lo, t)
            t = (lo + hi) / 2
        return ((ay * t + by) * t + cy) * t
    return ease


BRAKE = _bezier(0.24, 0.62, 0.3, 1)
LAUNCH = _bezier(0.5, 0, 0.74, 0.52)
HOIST = _bezier(0.45, 0, 0.4, 1)
SETTLE = _bezier(0.22, 1, 0.36, 1)


def _seg(t, a, b, ease):
    """0..1 progress of t through [a, b] with easing."""
    if t <= a:
        return 0.0
    if t >= b:
        return 1.0
    return ease((t - a) / (b - a))


def yard_state(ms):
    """Where everything is at ms into the cycle (pure function, testable)."""
    t = ms % CYCLE
    box_top = RAIL_Y - BOX_H - 2     # container resting on the ground pad
    # crane travel
    if t < 1300:
        x = OFF_LEFT + (PARKED - OFF_LEFT) * _seg(t, 200, 1300, BRAKE)
    elif t < 3000:
        x = PARKED
    else:
        x = PARKED + (OFF_RIGHT - PARKED) * _seg(t, 3000, 3900, LAUNCH)
    # spreader height (top of the spreader bar)
    down = box_top - 3
    if t < 1500:
        hook = HOOK_UP
    elif t < 2100:
        hook = HOOK_UP + (down - HOOK_UP) * _seg(t, 1500, 2100, HOIST)
    elif t < 2350:
        hook = down
    else:
        hook = down + (HOOK_UP - down) * _seg(t, 2350, 2950, HOIST)
    locked = 2200 <= t
    # load sway: a damped swing after braking and on launch
    sway = 0.0
    if 1300 <= t < 1500 + 900:
        k = (t - 1300) / 1000
        sway = 2.4 * math.exp(-3 * k) * math.sin(2 * math.pi * 1.6 * k)
    if t >= 3000:
        k = (t - 3000) / 1000
        sway = -2.2 * math.sin(math.pi * min(k, 1)) * (1 - 0.4 * k)
    # brake dip of the girder (pitch) on arrival
    pitch = 0.0
    if 1150 <= t < 1700:
        pitch = 1.2 * (1 - _seg(t, 1150, 1700, SETTLE)) * \
            math.sin(math.pi * min(1, (t - 1150) / 300))
    # the next container drops onto the pad once the crane has left
    if locked:
        box_x, box_y = x + sway, hook + 3
    else:
        box_x, box_y = PARKED, box_top
    new_box = _seg(t, 3600, 4100, SETTLE) if t >= 3600 else None
    return {"x": x, "hook": hook, "locked": locked, "sway": sway,
            "pitch": pitch, "box_x": box_x, "box_y": box_y,
            "box_top": box_top, "new_box": new_box, "t": t,
            "cycle": int(ms // CYCLE)}


class CraneStartButton(QPushButton):
    """QPushButton; set_busy(True) plays the crane yard instead of the label."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._busy = False
        self._t0 = 0.0
        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self.update)
        self.radius = None      # None: half the height (pill)

    def set_busy(self, on):
        if on == self._busy:
            return
        self._busy = on
        self._t0 = time.monotonic()
        if on:
            self._timer.start()
        else:
            self._timer.stop()
        self.update()

    def busy(self):
        return self._busy

    def paintEvent(self, event):
        if not self._busy:
            super().paintEvent(event)
            return
        ms = (time.monotonic() - self._t0) * 1000.0
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect())
        radius = self.radius if self.radius is not None else r.height() / 2
        clip = QPainterPath()
        clip.addRoundedRect(r, radius, radius)
        p.setClipPath(clip)
        grad = QLinearGradient(0, 0, 0, r.height())
        grad.setColorAt(0, QColor(BG_TOP))
        grad.setColorAt(1, QColor(BG_BOTTOM))
        p.fillRect(r, grad)
        # scene units -> pixels: fit the height, centre horizontally (slice)
        s = r.height() / H
        p.translate((r.width() - W * s) / 2, 0)
        p.scale(s, s)
        draw_yard(p, yard_state(ms))
        p.end()


def _box(p, x, y, color, alpha=255):
    c = QColor(color)
    c.setAlpha(alpha)
    p.setPen(Qt.NoPen)
    p.setBrush(c)
    p.drawRoundedRect(QRectF(x - BOX_W / 2, y, BOX_W, BOX_H), 0.8, 0.8)
    rib = QColor(0, 0, 0, int(40 * alpha / 255))
    p.setPen(QPen(rib, 0.7))
    for i in range(1, 7):
        xi = x - BOX_W / 2 + i * BOX_W / 7
        p.drawLine(QPointF(xi, y + 1.6), QPointF(xi, y + BOX_H - 1.6))


def draw_yard(p, st):
    # ground: rails with sleepers, lamp pool under the pad
    pool = QColor(LAMP)
    pool.setAlpha(26)
    p.setPen(Qt.NoPen)
    p.setBrush(pool)
    p.drawEllipse(QPointF(PARKED, RAIL_Y + 2), 70, 9)
    p.setPen(QPen(QColor(255, 255, 255, 60), 1.0))
    p.drawLine(QPointF(-20, RAIL_Y + 0.5), QPointF(W + 20, RAIL_Y + 0.5))
    p.setPen(QPen(QColor(255, 255, 255, 28), 1.4, cap=Qt.RoundCap))
    for i in range(-2, 40):
        x = i * 10 + 3
        p.drawLine(QPointF(x, RAIL_Y + 3.5), QPointF(x + 5, RAIL_Y + 3.5))
    # the container waiting on the pad (and the next one arriving)
    colors = BOXES
    cyc = st["cycle"]
    if not st["locked"]:
        _box(p, st["box_x"], st["box_y"], colors[cyc % len(colors)])
    if st["new_box"] is not None:
        a = st["new_box"]
        _box(p, PARKED, st["box_top"] - 6 * (1 - a),
             colors[(cyc + 1) % len(colors)], int(255 * a))
    # the crane
    x = st["x"]
    p.save()
    p.translate(x, 0)
    dip = st["pitch"]
    legs = QColor(CRANE)
    dark = QColor(CRANE_DARK)
    # legs: A-frames from the girder ends down to the bogies
    p.setPen(Qt.NoPen)
    p.setBrush(dark)
    for side in (-1, 1):
        leg = QPainterPath()
        top_x = side * (SPAN + 4)
        leg.moveTo(top_x - 2.2, GIRDER_Y + 5 + dip)
        leg.lineTo(top_x + 2.2, GIRDER_Y + 5 + dip)
        leg.lineTo(side * SPAN + 3.2, RAIL_Y - 4)
        leg.lineTo(side * SPAN - 3.2, RAIL_Y - 4)
        leg.closeSubpath()
        p.drawPath(leg)
    # girder (box girder with a lighter top) and the operator cab
    p.setBrush(legs)
    p.drawRoundedRect(QRectF(-SPAN - 10, GIRDER_Y + dip, 2 * SPAN + 20, 5.4),
                      1.0, 1.0)
    p.setBrush(QColor(255, 255, 255, 70))
    p.drawRect(QRectF(-SPAN - 10, GIRDER_Y + dip, 2 * SPAN + 20, 1.2))
    p.setBrush(dark)
    p.drawRoundedRect(QRectF(SPAN - 4, GIRDER_Y + 5.4 + dip, 8, 6), 1, 1)
    p.setBrush(QColor("#2a3b35"))
    p.drawRect(QRectF(SPAN - 2.8, GIRDER_Y + 6.6 + dip, 5.6, 2.6))
    # bogies and wheels; wheels turn by the distance travelled
    for side in (-1, 1):
        p.setBrush(dark)
        p.drawRoundedRect(QRectF(side * SPAN - 6, RAIL_Y - 5, 12, 3), 1, 1)
        for dx in (-3.4, 3.4):
            cx = side * SPAN + dx
            p.setBrush(QColor("#1b1f1d"))
            p.drawEllipse(QPointF(cx, RAIL_Y - WHEEL_R + 0.2), WHEEL_R, WHEEL_R)
            ang = x / WHEEL_R
            p.setPen(QPen(QColor(STEEL), 0.6))
            p.drawLine(QPointF(cx, RAIL_Y - WHEEL_R + 0.2),
                       QPointF(cx + math.cos(ang) * WHEEL_R * 0.8,
                               RAIL_Y - WHEEL_R + 0.2 + math.sin(ang) * WHEEL_R * 0.8))
            p.setPen(Qt.NoPen)
    # trolley on the girder, hoist ropes, spreader
    p.setBrush(QColor(STEEL))
    p.drawRoundedRect(QRectF(-5, GIRDER_Y - 2.6 + dip, 10, 3), 0.8, 0.8)
    hook = st["hook"]
    sway = st["sway"]
    p.setPen(QPen(QColor(STEEL), 0.6))
    for dx in (-3, 3):
        p.drawLine(QPointF(dx, GIRDER_Y + 5.4 + dip),
                   QPointF(dx + sway, hook))
    p.setPen(Qt.NoPen)
    p.setBrush(QColor("#d9dfdb"))
    p.drawRoundedRect(QRectF(sway - BOX_W / 2 - 1, hook, BOX_W + 2, 2.6),
                      0.6, 0.6)
    lamp = QColor(LAMP if st["locked"] else "#7a8a83")
    p.setBrush(lamp)
    for dx in (-BOX_W / 2 + 1.5, BOX_W / 2 - 1.5):
        p.drawEllipse(QPointF(sway + dx, hook + 1.3), 0.9, 0.9)
    p.restore()
    # the container on the spreader (drawn in world coordinates)
    if st["locked"]:
        _box(p, st["box_x"], st["box_y"], BOXES[cyc % len(BOXES)])
