#!/usr/bin/env python3
"""Draw the demo app icon (demo/assets/crane_icon.png, 512 px): a goliath
(gantry) crane over a ship block on a dark navy tile. Re-run to redraw."""
import sys
from pathlib import Path

from PyQt5.QtCore import QPointF, QRectF, Qt
from PyQt5.QtGui import QColor, QImage, QLinearGradient, QPainter, QPainterPath, QPen
from PyQt5.QtWidgets import QApplication

OUT = Path(__file__).resolve().parent / "assets" / "crane_icon.png"


def draw(p, s):
    p.scale(s / 512, s / 512)
    tile = QPainterPath()
    tile.addRoundedRect(QRectF(16, 16, 480, 480), 96, 96)
    g = QLinearGradient(0, 16, 0, 496)
    g.setColorAt(0, QColor("#12325a"))
    g.setColorAt(1, QColor("#061529"))
    p.fillPath(tile, g)
    p.setClipPath(tile)
    # sea and dock
    p.fillRect(QRectF(16, 392, 480, 104), QColor("#0b2442"))
    p.setPen(QPen(QColor(255, 255, 255, 40), 4))
    for y in (420, 448, 476):
        p.drawLine(QPointF(40, y), QPointF(472, y))
    p.setPen(Qt.NoPen)
    # ship block under the crane
    hull = QPainterPath()
    hull.moveTo(150, 330)
    hull.lineTo(362, 330)
    hull.lineTo(340, 392)
    hull.lineTo(172, 392)
    hull.closeSubpath()
    p.setBrush(QColor("#d9dee6"))
    p.drawPath(hull)
    p.setBrush(QColor("#9aa6b6"))
    p.drawRect(QRectF(150, 330, 212, 12))
    # rails
    p.setBrush(QColor("#3c5578"))
    p.drawRect(QRectF(40, 386, 432, 10))
    orange, dark = QColor("#f37321"), QColor("#c2560f")
    # legs (A-frames)
    for x0, x1 in ((96, 120), (392, 416)):
        leg = QPainterPath()
        leg.moveTo(x0 + 6, 150)
        leg.lineTo(x1 - 6, 150)
        leg.lineTo(x1 + 18, 386)
        leg.lineTo(x0 - 18, 386)
        leg.closeSubpath()
        p.setBrush(dark)
        p.drawPath(leg)
        p.setBrush(QColor("#061529"))
        inner = QPainterPath()
        inner.moveTo(x0 + 10, 210)
        inner.lineTo(x1 - 10, 210)
        inner.lineTo(x1 + 4, 370)
        inner.lineTo(x0 - 4, 370)
        inner.closeSubpath()
        p.drawPath(inner)
    # girder with truss marks
    p.setBrush(orange)
    p.drawRoundedRect(QRectF(56, 112, 400, 46), 6, 6)
    p.setPen(QPen(QColor(0, 0, 0, 70), 5))
    for i in range(9):
        x = 80 + i * 44
        p.drawLine(QPointF(x, 118), QPointF(x + 22, 152))
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(255, 255, 255, 90))
    p.drawRect(QRectF(56, 112, 400, 6))
    # trolley, ropes, load block
    p.setBrush(QColor("#ffffff"))
    p.drawRoundedRect(QRectF(226, 94, 60, 22), 4, 4)
    p.setPen(QPen(QColor("#ffffff"), 5))
    p.drawLine(QPointF(242, 158), QPointF(242, 236))
    p.drawLine(QPointF(270, 158), QPointF(270, 236))
    p.setPen(Qt.NoPen)
    p.setBrush(QColor("#ffffff"))
    p.drawRect(QRectF(214, 232, 84, 10))
    p.setBrush(QColor("#76b900"))
    p.drawRoundedRect(QRectF(206, 244, 100, 58), 4, 4)
    p.setPen(QPen(QColor(0, 0, 0, 60), 4))
    for i in range(1, 6):
        x = 206 + i * 100 / 6
        p.drawLine(QPointF(x, 252), QPointF(x, 294))


if __name__ == "__main__":
    app = QApplication(sys.argv)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    for size, path in ((512, OUT), (128, OUT.with_name("crane_icon_128.png"))):
        img = QImage(size, size, QImage.Format_ARGB32)
        img.fill(0)
        p = QPainter(img)
        p.setRenderHint(QPainter.Antialiasing)
        draw(p, size)
        p.end()
        img.save(str(path))
        print(path)
