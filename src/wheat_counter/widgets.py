from __future__ import annotations


from PIL import Image
from PySide6.QtCore import Qt, QRectF, Signal
from PySide6.QtGui import QColor, QBrush, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QGraphicsScene, QGraphicsView

from .inference import Report


def pixmap_from_image(image: Image.Image) -> QPixmap:
    raw = image.tobytes("raw", "RGB")
    qimage = QImage(raw, image.width, image.height, image.width * 3, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(qimage.copy())


class ImageViewer(QGraphicsView):
    file_dropped = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setAcceptDrops(True)
        self.items_boxes = []
        self.image_rect = QRectF()
        self.auto_fit = True
        self.base_scale = 1.0

    def display(self, image: Image.Image, report: Report | None = None, boxes=True):
        self.scene().clear()
        self.items_boxes.clear()
        self.scene().addPixmap(pixmap_from_image(image))
        self.image_rect = QRectF(0, 0, image.width, image.height)
        self.scene().setSceneRect(self.image_rect)
        if report:
            pen = QPen(QColor("#20b987"), 2)
            pen.setCosmetic(True)
            size = max(12, round(min(image.size) / 75))
            for index, detection in enumerate(report.detections, 1):
                item = self.scene().addRect(detection.x1, detection.y1,
                                           detection.x2 - detection.x1,
                                           detection.y2 - detection.y1, pen)
                item.setToolTip(f"麦穗 #{index} · 置信度 {detection.confidence:.1%}")
                self.items_boxes.append(item)
                label = self.scene().addSimpleText(str(index))
                font = label.font()
                font.setPixelSize(size)
                font.setBold(True)
                label.setFont(font)
                label.setBrush(QBrush(QColor("white")))
                bounds = label.boundingRect()
                x = min(max(0, detection.x1), max(0, image.width - bounds.width() - 6))
                y = max(0, detection.y1 - bounds.height() - 2)
                background = self.scene().addRect(x, y, bounds.width() + 6, bounds.height(),
                                                 QPen(Qt.PenStyle.NoPen), QBrush(QColor("#17634e")))
                label.setPos(x + 3, y)
                label.setZValue(2)
                background.setZValue(1)
                self.items_boxes.extend([background, label])
        self.show_boxes(boxes)
        self.fit_image()

    def show_boxes(self, visible: bool):
        for item in self.items_boxes:
            item.setVisible(visible)

    def fit_image(self):
        if not self.image_rect.isEmpty():
            self.fitInView(self.image_rect, Qt.AspectRatioMode.KeepAspectRatio)
            self.base_scale = self.transform().m11()
            self.auto_fit = True

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.auto_fit:
            self.fit_image()

    def wheelEvent(self, event):
        if self.image_rect.isEmpty():
            return
        factor = 1.18 if event.angleDelta().y() > 0 else 1 / 1.18
        ratio = self.transform().m11() * factor / max(self.base_scale, 0.0001)
        if 0.4 <= ratio <= 20:
            self.scale(factor, factor)
            self.auto_fit = False
        event.accept()

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls() and event.mimeData().urls()[0].isLocalFile():
            event.acceptProposedAction()

    def dragMoveEvent(self, event):
        self.dragEnterEvent(event)

    def dropEvent(self, event):
        urls = event.mimeData().urls()
        if urls and urls[0].isLocalFile():
            self.file_dropped.emit(urls[0].toLocalFile())
            event.acceptProposedAction()

    def mouseDoubleClickEvent(self, event):
        self.fit_image()
        event.accept()
