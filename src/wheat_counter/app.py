"""A local, Chinese desktop UI for wheat head detection."""
from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import QThread, Qt, Signal, QTimer
from PySide6.QtGui import QAction, QColor, QFontDatabase, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QFileDialog, QFrame, QHBoxLayout, QLabel,
    QMainWindow, QMessageBox, QProgressBar, QPushButton, QSlider,
    QStackedWidget, QVBoxLayout, QWidget,
)

from .inference import Detector, Report, annotated_image, export_csv, read_image
from .theme import STYLE
from .widgets import ImageViewer


def label(text, name=None, wrap=False):
    widget = QLabel(text)
    if name:
        widget.setObjectName(name)
    widget.setWordWrap(wrap)
    return widget


def button(text, callback, name=None):
    widget = QPushButton(text)
    if name:
        widget.setObjectName(name)
    widget.setCursor(Qt.CursorShape.PointingHandCursor)
    widget.clicked.connect(callback)
    return widget


def wheat_icon():
    pixmap = QPixmap(64, 64)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(QPen(QColor("#257454"), 3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    painter.drawLine(32, 56, 32, 12)
    painter.setBrush(QColor("#76a77f"))
    for y in (20, 30, 40):
        painter.drawEllipse(19, y - 7, 11, 16)
        painter.drawEllipse(34, y - 7, 11, 16)
    painter.drawEllipse(28, 5, 8, 14)
    painter.end()
    return QIcon(pixmap)


class DetectionJob(QThread):
    completed = Signal(object)
    failed = Signal(str)
    status = Signal(str)

    def __init__(self, detector, image, threshold, parent=None):
        super().__init__(parent)
        self.detector, self.image, self.threshold = detector, image, threshold

    def run(self):
        try:
            report = self.detector.predict(self.image, self.threshold, self.status.emit)
            self.completed.emit(report)
        except Exception as error:
            self.failed.emit(f"{type(error).__name__}: {error}")


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        # Explicit font loading also supports Qt's offscreen renderer on Windows.
        for font_name in ('msyh.ttc', 'msyhbd.ttc', 'segoeui.ttf'):
            font_path = Path('C:/Windows/Fonts') / font_name
            if font_path.exists():
                QFontDatabase.addApplicationFont(str(font_path))
        self.detector = Detector()
        self.image = None
        self.source = None
        self.report = None
        self.worker = None
        self.busy = False
        self.close_after_job = False
        self.setWindowTitle("穗见 · 麦穗检测与计数")
        self.setWindowIcon(wheat_icon())
        self.resize(1280, 860)
        self.setMinimumSize(1020, 760)
        self.setAcceptDrops(True)
        self.setStyleSheet(STYLE)
        root = QWidget()
        self.setCentralWidget(root)
        layout = QHBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.build_sidebar())
        layout.addWidget(self.build_workspace(), 1)
        open_action = QAction(self)
        open_action.setShortcut("Ctrl+O")
        open_action.triggered.connect(self.choose_image)
        self.addAction(open_action)
        self.refresh_controls()

    def build_sidebar(self):
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(276)
        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(24, 30, 24, 24)
        layout.setSpacing(14)
        brand_row = QHBoxLayout()
        icon = QLabel()
        icon.setPixmap(wheat_icon().pixmap(35, 35))
        brand_row.addWidget(icon)
        brand_row.addWidget(label("穗见", "brand"))
        brand_row.addStretch()
        layout.addLayout(brand_row)
        layout.addWidget(label("W H E A T   V I S I O N", "eyebrow"))
        layout.addSpacing(24)
        layout.addWidget(label("01   选择图片", "step"))
        upload = QFrame()
        upload.setObjectName("upload")
        upload_layout = QVBoxLayout(upload)
        upload_layout.setContentsMargins(14, 20, 14, 20)
        upload_layout.setSpacing(12)
        text = label("把麦田带到这里", "filename")
        text.setAlignment(Qt.AlignmentFlag.AlignCenter)
        upload_layout.addWidget(text)
        self.open_button = button("＋  选择图片", self.choose_image)
        upload_layout.addWidget(self.open_button)
        tip = label("或将图片拖入窗口\nJPG · PNG · WEBP · BMP · TIFF", "muted")
        tip.setAlignment(Qt.AlignmentFlag.AlignCenter)
        upload_layout.addWidget(tip)
        layout.addWidget(upload)
        self.filename_label = label("尚未选择图片", "filename")
        self.filename_label.setMaximumWidth(226)
        self.filename_label.setWordWrap(True)
        layout.addWidget(self.filename_label)
        self.dimensions_label = label("选择一张清晰的麦田图片开始", "muted")
        layout.addWidget(self.dimensions_label)
        layout.addSpacing(14)
        layout.addWidget(label("02   检测设置", "step"))
        row = QHBoxLayout()
        row.addWidget(label("置信度阈值", "section"))
        row.addStretch()
        self.confidence_label = label("25%", "filename")
        row.addWidget(self.confidence_label)
        layout.addLayout(row)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(5, 90)
        self.slider.setValue(25)
        self.slider.setToolTip("调低可检出更多麦穗；调高可减少误检。修改后重新检测。")
        self.slider.valueChanged.connect(self.threshold_changed)
        layout.addWidget(self.slider)
        layout.addWidget(label("调低检出更多，调高筛选更严格", "muted"))
        self.detect_button = button("开始检测  →", self.run_detection, "primary")
        layout.addWidget(self.detect_button)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.hide()
        layout.addWidget(self.progress)
        layout.addSpacing(10)
        layout.addWidget(label("03   导出结果", "step"))
        self.export_image_button = button("↓  保存标注图片", self.save_image)
        self.export_csv_button = button("↓  导出计数与坐标 CSV", self.save_csv)
        layout.addWidget(self.export_image_button)
        layout.addWidget(self.export_csv_button)
        layout.addStretch(1)
        tip = QFrame()
        tip.setObjectName("tip")
        tip_layout = QVBoxLayout(tip)
        tip_layout.setContentsMargins(13, 13, 13, 13)
        tip_layout.addWidget(label("拍摄小提示", "filename"))
        tip_layout.addWidget(label("尽量从上方拍摄，让麦穗清晰可见。密集遮挡可能造成漏检，计数可结合原图复核。", "muted", True))
        layout.addWidget(tip)
        layout.addWidget(label("GWHD · YOLOv8s  /  CPU 本地推理", "eyebrow"))
        return sidebar

    def build_workspace(self):
        workspace = QWidget()
        layout = QVBoxLayout(workspace)
        layout.setContentsMargins(30, 28, 30, 20)
        layout.setSpacing(20)
        header = QHBoxLayout()
        titles = QVBoxLayout()
        titles.setSpacing(8)
        titles.addWidget(label("看清每一穗", "title"))
        titles.addWidget(label("从一张图片开始，让麦穗数量一目了然。", "subtitle"))
        header.addLayout(titles)
        header.addStretch()
        header.addWidget(label("●  本地运行", "badge"), 0, Qt.AlignmentFlag.AlignTop)
        layout.addLayout(header)
        metrics = QHBoxLayout()
        metrics.setSpacing(16)
        self.count_label = self.add_metric(metrics, "检测到的麦穗", "—", "穗 · 当前图片")
        self.average_label = self.add_metric(metrics, "平均置信度", "—", "已检出目标的平均分数")
        self.time_label = self.add_metric(metrics, "推理用时", "—", "秒 · 不含模型下载与加载")
        layout.addLayout(metrics)
        viewer_card = QFrame()
        viewer_card.setObjectName("viewer")
        viewer_layout = QVBoxLayout(viewer_card)
        viewer_layout.setContentsMargins(15, 14, 15, 12)
        viewer_layout.setSpacing(12)
        toolbar = QHBoxLayout()
        toolbar.addWidget(label("图像工作台", "filename"))
        toolbar.addStretch()
        self.tab_group = QButtonGroup(self)
        self.original_button = button("原图", lambda: self.viewer.show_boxes(False), "tab")
        self.marked_button = button("检测标注", lambda: self.viewer.show_boxes(True), "tab")
        for widget in (self.original_button, self.marked_button):
            widget.setCheckable(True)
            self.tab_group.addButton(widget)
            toolbar.addWidget(widget)
        self.marked_button.setChecked(True)
        self.fit_button = button("适应窗口", lambda: self.viewer.fit_image(), "small")
        toolbar.addWidget(self.fit_button)
        viewer_layout.addLayout(toolbar)
        self.stack = QStackedWidget()
        empty = QWidget()
        empty_layout = QVBoxLayout(empty)
        empty_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_layout.setSpacing(16)
        icon = QLabel()
        icon.setPixmap(wheat_icon().pixmap(90, 90))
        icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_layout.addWidget(icon)
        for text, name in (("你的麦田，等你来探索", "emptyTitle"),
                           ("选择或拖入一张图片，开始麦穗检测与计数", "muted"),
                           ("无需标注 · 使用已训练的麦穗模型", "muted")):
            item = label(text, name)
            item.setAlignment(Qt.AlignmentFlag.AlignCenter)
            empty_layout.addWidget(item)
        self.stack.addWidget(empty)
        self.viewer = ImageViewer()
        self.viewer.file_dropped.connect(self.load_image)
        self.stack.addWidget(self.viewer)
        viewer_layout.addWidget(self.stack, 1)
        viewer_layout.addWidget(label("滚轮缩放  ·  拖动平移  ·  双击恢复全图  ·  悬停检测框查看置信度", "muted"),
                                0, Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(viewer_card, 1)
        self.status_label = label("就绪 · 选择图片后点击「开始检测」", "status", True)
        layout.addWidget(self.status_label)
        return workspace

    def add_metric(self, row, title, value, unit):
        card = QFrame()
        card.setObjectName("metric")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(20, 17, 20, 17)
        layout.setSpacing(5)
        layout.addWidget(label(title, "metricLabel"))
        number = label(value, "metricValue")
        layout.addWidget(number)
        layout.addWidget(label(unit, "metricUnit"))
        row.addWidget(card, 1)
        return number

    def refresh_controls(self):
        self.open_button.setEnabled(not self.busy)
        self.detect_button.setEnabled(self.image is not None and not self.busy)
        self.detect_button.setText("正在检测…" if self.busy else "重新检测  →" if self.report else "开始检测  →")
        self.slider.setEnabled(not self.busy)
        self.export_image_button.setEnabled(self.report is not None and not self.busy)
        self.export_csv_button.setEnabled(self.report is not None and not self.busy)
        self.original_button.setEnabled(self.image is not None)
        self.marked_button.setEnabled(self.report is not None)
        self.fit_button.setEnabled(self.image is not None)
        self.progress.setVisible(self.busy)

    def threshold_changed(self, value):
        self.confidence_label.setText(f"{value}%")
        if self.report:
            self.status_label.setText(f"阈值已调整为 {value}%，点击「重新检测」应用；当前结果仍使用 {self.report.threshold:.0%}。")

    def choose_image(self):
        if self.busy:
            return
        path, _ = QFileDialog.getOpenFileName(self, "选择麦田图片", str(Path.home()),
                                              "图片 (*.jpg *.jpeg *.png *.webp *.bmp *.tif *.tiff);;所有文件 (*)")
        if path:
            self.load_image(path)

    def load_image(self, path):
        if self.busy:
            return
        try:
            image = read_image(path)
        except Exception as error:
            QMessageBox.warning(self, "无法打开图片", f"请选择有效的图片文件。\n\n{error}")
            return
        self.source, self.image, self.report = str(path), image, None
        name = Path(path).name
        self.filename_label.setText(name if len(name) <= 46 else name[:30] + "…" + name[-12:])
        self.filename_label.setToolTip(str(path))
        self.dimensions_label.setText(f"{image.width:,} × {image.height:,} px")
        for widget in (self.count_label, self.average_label, self.time_label):
            widget.setText("—")
        self.viewer.display(image)
        self.stack.setCurrentWidget(self.viewer)
        self.marked_button.setChecked(True)
        self.status_label.setText("图片已准备好 · 点击「开始检测」寻找麦穗")
        self.refresh_controls()

    def run_detection(self):
        if self.image is None or self.busy:
            return
        self.busy = True
        self.status_label.setText("准备检测…")
        self.refresh_controls()
        self.worker = DetectionJob(self.detector, self.image, self.slider.value() / 100, self)
        self.worker.status.connect(self.status_label.setText)
        self.worker.completed.connect(self.detection_completed)
        self.worker.failed.connect(self.detection_failed)
        self.worker.finished.connect(self.job_finished)
        self.worker.start()

    def detection_completed(self, report: Report):
        self.report = report
        count = len(report.detections)
        self.count_label.setText(f"{count:,}")
        self.average_label.setText(f"{sum(d.confidence for d in report.detections) / count:.1%}" if count else "—")
        self.time_label.setText(f"{report.seconds:.2f}")
        self.viewer.display(self.image, report)
        self.marked_button.setChecked(True)
        self.status_label.setText(f"检测完成 · 共 {count} 穗 · 阈值 {report.threshold:.0%} · 坐标基于已校正方向的原图")

    def detection_failed(self, error):
        self.status_label.setText("检测未完成 · 可检查网络或模型后重试")
        QMessageBox.warning(self, "检测失败", "无法完成麦穗检测。首次使用需要联网下载权重，之后可离线运行。\n\n" + error)

    def job_finished(self):
        self.busy = False
        self.worker.deleteLater()
        self.worker = None
        self.refresh_controls()
        if self.close_after_job:
            QTimer.singleShot(0, self.close)

    def save_image(self):
        if self.report is None:
            return
        destination = str(Path(self.source).with_name(Path(self.source).stem + "_标注.png"))
        path, _ = QFileDialog.getSaveFileName(self, "保存标注图片", destination, "PNG 图片 (*.png)")
        if path:
            try:
                annotated_image(self.image, self.report).save(path, format="PNG")
                self.status_label.setText(f"标注图片已保存 · {path}")
            except Exception as error:
                QMessageBox.warning(self, "保存失败", str(error))

    def save_csv(self):
        if self.report is None:
            return
        destination = str(Path(self.source).with_name(Path(self.source).stem + "_计数.csv"))
        path, _ = QFileDialog.getSaveFileName(self, "导出计数与坐标", destination, "CSV 表格 (*.csv)")
        if path:
            try:
                export_csv(path, self.source, self.image, self.report)
                self.status_label.setText(f"计数与坐标已导出 · {path}")
            except Exception as error:
                QMessageBox.warning(self, "导出失败", str(error))

    def dragEnterEvent(self, event):
        if not self.busy and event.mimeData().hasUrls() and event.mimeData().urls()[0].isLocalFile():
            event.acceptProposedAction()

    def dropEvent(self, event):
        if not self.busy and event.mimeData().hasUrls():
            self.load_image(event.mimeData().urls()[0].toLocalFile())
            event.acceptProposedAction()

    def closeEvent(self, event):
        if self.busy:
            self.close_after_job = True
            self.status_label.setText("正在完成当前任务，结束后将自动关闭…")
            event.ignore()
        else:
            event.accept()


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("穗见")
    app.setOrganizationName("WheatVision")
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
