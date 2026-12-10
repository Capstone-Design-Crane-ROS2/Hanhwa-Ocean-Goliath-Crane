"""Loading animation for the RViz camera panel while a run starts.

RViz shows "No Image" until the first camera frame; the bag starts 8-15 s
after launch. Meanwhile the demo window publishes this animation on the
same image topic (/fusion/overlay, or /rgb for real recordings): a circle
with green waves rolling inside it, on black, with
"LOADING" under it. It stops by itself at the first image from anyone else
(header.frame_id != FRAME_ID), and when the run ends.
"""
import math
import time

from PyQt5.QtCore import QObject, QPointF, QRectF, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import (QColor, QFont, QImage, QPainter, QPainterPath, QPen,
                         QRadialGradient)

FRAME_ID = "crane_demo_loading"
W, H = 960, 540
FPS = 15
GREEN = QColor("#76b900")


def draw_loading(t, w=W, h=H):
    """One frame (QImage RGB888) at time t in seconds."""
    img = QImage(w, h, QImage.Format_RGB888)
    img.fill(QColor("#000000"))
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing)
    cx, cy = w / 2, h * 0.44
    r = h * 0.2
    # the orb: dark inside, waves filling the lower part
    orb = QPainterPath()
    orb.addEllipse(QPointF(cx, cy), r, r)
    glow = QRadialGradient(QPointF(cx, cy - r * 0.3), r * 1.2)
    glow.setColorAt(0, QColor("#1a1a1a"))
    glow.setColorAt(1, QColor("#050505"))
    p.fillPath(orb, glow)
    p.setClipPath(orb)
    level = cy + r * (0.05 + 0.12 * math.sin(t * 0.9))     # breathing
    layers = ((QColor(118, 185, 0, 90), 1.3, 0.0, 0.16),
              (QColor(164, 224, 0, 120), -1.7, 1.9, 0.11),
              (QColor(118, 185, 0, 230), 2.2, 3.7, 0.07))
    for colour, speed, off, amp in layers:
        path = QPainterPath()
        path.moveTo(cx - r, cy + r)
        steps = 64
        for i in range(steps + 1):
            x = cx - r + 2 * r * i / steps
            u = (x - cx) / r
            y = level - r * amp * (math.sin(u * 2.6 + t * speed + off)
                                   + 0.5 * math.sin(u * 5.1 - t * speed * 1.3))
            path.lineTo(x, y)
        path.lineTo(cx + r, cy + r)
        path.closeSubpath()
        p.fillPath(path, colour)
        level += r * 0.12
    p.setClipping(False)
    # label
    f = QFont("Pretendard")
    f.setPixelSize(max(14, h // 26))
    f.setWeight(QFont.Bold)
    f.setLetterSpacing(QFont.AbsoluteSpacing, 4)
    p.setFont(f)
    p.setPen(QColor("#ffffff"))
    dots = "." * (int(t * 2) % 4)
    p.drawText(QRectF(0, cy + r * 1.6, w, h // 14), Qt.AlignCenter,
               "LOADING" + dots.ljust(3))
    p.end()
    return img


class LoadingFeed(QObject):
    done = pyqtSignal()

    def __init__(self, node, parent=None):
        super().__init__(parent)
        self.node = node
        self.pub = self.sub = None
        self.topic = None
        self.t0 = 0.0
        self.timer = QTimer(self, interval=1000 // FPS)
        self.timer.timeout.connect(self.tick)
        self.done.connect(self.stop)

    def start(self, topic):
        from sensor_msgs.msg import Image
        self.stop()
        if self.node is None:          # no ROS (tests)
            return
        self.topic = topic
        self.pub = self.node.create_publisher(Image, topic, 2)
        self.sub = self.node.create_subscription(Image, topic, self._on_image,
                                                 2)
        self.t0 = time.monotonic()
        self.timer.start()

    def running(self):
        return self.timer.isActive()

    def _on_image(self, msg):          # executor thread
        if msg.header.frame_id != FRAME_ID:
            self.done.emit()           # stop in the GUI thread

    def tick(self):
        if self.pub is None:
            return
        from sensor_msgs.msg import Image
        img = draw_loading(time.monotonic() - self.t0)
        msg = Image()
        msg.header.frame_id = FRAME_ID
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.height, msg.width = img.height(), img.width()
        msg.encoding = "rgb8"
        msg.step = img.bytesPerLine()
        msg.data = bytes(img.constBits().asarray(img.byteCount()))
        self.pub.publish(msg)

    def stop(self):
        self.timer.stop()
        if self.node is None:
            return
        for ent, destroy in ((self.pub, self.node.destroy_publisher),
                             (self.sub, self.node.destroy_subscription)):
            if ent is not None:
                try:
                    destroy(ent)
                except Exception:
                    pass
        self.pub = self.sub = None
