"""Scene list look for the control panel: one thin line icon per scene, and
the selected scene drawn as a tab cut out of the panel that opens to the
left, into the page (black, where the crane picture or RViz is), with
rounded outer corners and concave corners where it meets the panel edge.

Only drawing: the list, its items and their data are unchanged.
"""
import math

from PyQt5.QtCore import QPointF, QRectF, QSize, Qt
from PyQt5.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PyQt5.QtWidgets import QStyle, QStyledItemDelegate

PANEL = QColor("#111111")     # panel surface
PAGE = QColor("#000000")      # the page left of the panel = the tab
GREEN = QColor("#76b900")
ROW_H = 52
KIND_ROLE = Qt.UserRole + 2   # item data: icon kind (see ICONS)


# ---- line icons, drawn in a 24 x 24 box ---------------------------------------
def _truck(p):
    p.drawRect(QRectF(2, 7, 12, 9))
    path = QPainterPath(QPointF(14, 10))
    for x, y in ((18, 10), (21, 13), (21, 16), (14, 16)):
        path.lineTo(x, y)
    p.drawPath(path)
    p.drawEllipse(QPointF(6.5, 18), 2, 2)
    p.drawEllipse(QPointF(17, 18), 2, 2)


def _bus(p):
    p.drawRoundedRect(QRectF(2.5, 5, 19, 12), 2, 2)
    p.drawLine(QPointF(2.5, 10.5), QPointF(21.5, 10.5))
    p.drawEllipse(QPointF(7, 19), 1.8, 1.8)
    p.drawEllipse(QPointF(17, 19), 1.8, 1.8)


def _forklift(p):
    p.drawLine(QPointF(17.5, 3), QPointF(17.5, 19.5))
    p.drawLine(QPointF(17.5, 19.5), QPointF(22.5, 19.5))
    p.drawRect(QRectF(3, 11, 11, 6))
    path = QPainterPath(QPointF(5, 11))
    for x, y in ((7, 5), (12, 5), (12, 11)):
        path.lineTo(x, y)
    p.drawPath(path)
    p.drawEllipse(QPointF(6.5, 19), 2, 2)
    p.drawEllipse(QPointF(12.5, 19), 1.6, 1.6)


def _worker(p):
    p.drawEllipse(QPointF(12, 5), 2.4, 2.4)
    p.drawLine(QPointF(12, 8.5), QPointF(12, 15))
    p.drawLine(QPointF(7, 11.5), QPointF(17, 11.5))
    p.drawLine(QPointF(12, 15), QPointF(8.5, 21))
    p.drawLine(QPointF(12, 15), QPointF(15.5, 21))


def _crane(p):
    p.drawLine(QPointF(2, 5), QPointF(22, 5))
    p.drawLine(QPointF(5.5, 5), QPointF(4, 21))
    p.drawLine(QPointF(18.5, 5), QPointF(20, 21))
    p.drawLine(QPointF(12, 5), QPointF(12, 11))
    p.drawArc(QRectF(10, 10, 4, 4), 180 * 16, 180 * 16)


def _warning(p):
    path = QPainterPath(QPointF(12, 3))
    path.lineTo(22, 20)
    path.lineTo(2, 20)
    path.closeSubpath()
    p.drawPath(path)
    p.drawLine(QPointF(12, 9), QPointF(12, 14))
    p.drawPoint(QPointF(12, 17))


def _lidar(p):
    p.drawEllipse(QPointF(12, 15), 2.6, 2.6)
    for r in (6.5, 10.5):
        p.drawArc(QRectF(12 - r, 15 - r, 2 * r, 2 * r), 35 * 16, 110 * 16)


def _cone(p):
    path = QPainterPath(QPointF(12, 3))
    path.lineTo(17.5, 19)
    path.lineTo(6.5, 19)
    path.closeSubpath()
    p.drawPath(path)
    p.drawLine(QPointF(3, 21), QPointF(21, 21))
    p.drawLine(QPointF(9.2, 11), QPointF(14.8, 11))


def _folder(p):
    path = QPainterPath(QPointF(2.5, 7))
    for x, y in ((9, 7), (11, 9), (21.5, 9), (21.5, 19), (2.5, 19)):
        path.lineTo(x, y)
    path.closeSubpath()
    p.drawPath(path)


ICONS = {"truck": _truck, "bus": _bus, "forklift": _forklift,
         "worker": _worker, "crane": _crane, "warning": _warning,
         "lidar": _lidar, "cone": _cone, "folder": _folder}
HEADER_H = 46


def draw_icon(p, kind, x, y, size, colour):
    p.save()
    p.translate(x, y)
    p.scale(size / 24, size / 24)
    pen = QPen(colour, 1.7)
    pen.setCapStyle(Qt.RoundCap)
    pen.setJoinStyle(Qt.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)
    ICONS.get(kind, _folder)(p)
    p.restore()


class SceneDelegate(QStyledItemDelegate):
    """Paints the scene rows (see the module docstring)."""

    def __init__(self, parent=None, radius=10, inset=6):
        super().__init__(parent)
        self.radius = radius
        self.inset = inset

    def sizeHint(self, option, index):
        if index.data(KIND_ROLE) == "header":
            return QSize(option.rect.width(), HEADER_H)
        return QSize(option.rect.width(), ROW_H)

    def _header(self, p, option, index):
        r = QRectF(option.rect)
        f = QFont(option.font)
        f.setPixelSize(15)
        f.setWeight(QFont.Bold)
        f.setLetterSpacing(QFont.AbsoluteSpacing, 1.0)
        p.setFont(f)
        p.setPen(QColor("#898989"))
        p.drawText(r.adjusted(20, 0, -12, -6), Qt.AlignLeft | Qt.AlignBottom,
                   index.data(Qt.DisplayRole) or "")

    def paint(self, p, option, index):
        p.save()
        p.setRenderHint(QPainter.Antialiasing)
        if index.data(KIND_ROLE) == "header":
            self._header(p, option, index)
            p.restore()
            return
        r = QRectF(option.rect)
        selected = bool(option.state & QStyle.State_Selected)
        hover = bool(option.state & QStyle.State_MouseOver)
        enabled = bool(option.state & QStyle.State_Enabled)
        if selected:
            self._tab(p, r)
        elif hover and enabled:
            p.fillRect(r.adjusted(0, self.inset, 0, -self.inset),
                       QColor("#181818"))
        if selected:
            icon_c, text_c = (GREEN if enabled else QColor("#4f7a00"),
                              QColor("#ffffff" if enabled else "#a7a7a7"))
        elif not enabled:
            icon_c = text_c = QColor("#4a4a4a")
        elif hover:
            icon_c = text_c = QColor("#ffffff")
        else:
            icon_c, text_c = QColor("#7a7a7a"), QColor("#cfcfcf")
        size = 22
        x0 = r.left() + 22
        draw_icon(p, index.data(KIND_ROLE) or "folder", x0,
                  r.center().y() - size / 2, size, icon_c)
        f = QFont(option.font)
        f.setPixelSize(19)
        f.setWeight(QFont.Bold if selected else QFont.Medium)
        p.setFont(f)
        p.setPen(text_c)
        text_r = r.adjusted(x0 - r.left() + size + 16, 0, -12, 0)
        text = p.fontMetrics().elidedText(index.data(Qt.DisplayRole) or "",
                                          Qt.ElideRight, int(text_r.width()))
        p.drawText(text_r, Qt.AlignVCenter | Qt.AlignLeft, text)
        p.restore()

    def _tab(self, p, r):
        """Black tab from the panel's left edge, rounded on the right, with
        concave corners joining the edge above and below."""
        R, top, bot = self.radius, r.top() + self.inset, r.bottom() - self.inset + 1
        tab = QPainterPath()
        tab.moveTo(r.left(), top)
        tab.lineTo(r.right() - R, top)
        tab.arcTo(QRectF(r.right() - 2 * R, top, 2 * R, 2 * R), 90, -90)
        tab.lineTo(r.right(), bot - R)
        tab.arcTo(QRectF(r.right() - 2 * R, bot - 2 * R, 2 * R, 2 * R), 0, -90)
        tab.lineTo(r.left(), bot)
        tab.closeSubpath()
        p.fillPath(tab, PAGE)
        k = min(R, self.inset)
        for y, start in ((top - k, 180), (bot, 90)):
            corner = QPainterPath()
            if start == 180:      # above: square minus quarter disc
                corner.moveTo(r.left(), y)
                corner.lineTo(r.left(), y + k)
                corner.lineTo(r.left() + k, y + k)
                corner.arcTo(QRectF(r.left(), y - k, 2 * k, 2 * k), 270, -90)
            else:                 # below
                corner.moveTo(r.left(), y)
                corner.lineTo(r.left() + k, y)
                corner.arcTo(QRectF(r.left(), y, 2 * k, 2 * k), 90, 90)
                corner.lineTo(r.left(), y + k)
            corner.closeSubpath()
            p.fillPath(corner, PAGE)


def kinds_for(titles):
    """Icon kind per scene title (falls back to 'folder')."""
    rules = (("실측", "lidar"), ("트럭", "truck"), ("대형", "bus"),
             ("지게차", "forklift"), ("크레인", "crane"),
             ("바로 앞", "warning"), ("소품", "cone"), ("작업자", "worker"),
             ("사람", "worker"), ("명", "worker"), ("차량", "truck"),
             ("승용차", "truck"))
    out = []
    for t in titles:
        out.append(next((k for key, k in rules if key in t), "folder"))
    return out


_ = math  # (kept for icon tweaks)
