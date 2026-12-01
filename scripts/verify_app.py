"""End-to-end Qt checks using a real wheat image and the real detector."""
import csv
import faulthandler
import json
import os
import sys
import time
import urllib.request
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image
from PySide6.QtCore import Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from wheat_counter.app import MainWindow
from wheat_counter.inference import ROOT

outputs = ROOT / "outputs"
outputs.mkdir(exist_ok=True)
source = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else outputs / "sample_wheat.png"
if not source.exists():
    url = "https://datasets-server.huggingface.co/first-rows?dataset=dronefreak%2FGWHD&config=default&split=test"
    with urllib.request.urlopen(url, timeout=45) as response:
        dataset = json.load(response)
    sample = dataset["rows"][0]["row"]
    with urllib.request.urlopen(sample["image"]["src"], timeout=60) as response:
        source.write_bytes(response.read())
    (outputs / "sample_source.json").write_text(json.dumps({
        "dataset": "https://huggingface.co/datasets/dronefreak/GWHD",
        "image": sample["image"]["src"],
        "license": "CC-BY-4.0",
        "ground_truth_count": len(sample["objects"]["bbox"]),
    }, indent=2), encoding="utf-8")

faulthandler.dump_traceback_later(45, repeat=True)
app = QApplication([])
window = MainWindow()
window.show()
QTest.qWait(200)
assert not window.detect_button.isEnabled()
window.grab().save(str(outputs / "ui_empty.png"))
with patch("wheat_counter.app.QFileDialog.getOpenFileName", return_value=(str(source), "")):
    QTest.mouseClick(window.open_button, Qt.MouseButton.LeftButton)
assert window.image is not None
assert window.report is None
assert window.detect_button.isEnabled()

heartbeat = []
timer = QTimer()
timer.setInterval(50)
timer.timeout.connect(lambda: heartbeat.append(1))
timer.start()
errors = []
with patch("wheat_counter.app.QMessageBox.warning", side_effect=lambda *args: errors.append(str(args))):
    QTest.mouseClick(window.detect_button, Qt.MouseButton.LeftButton)
    assert window.busy
    assert not window.open_button.isEnabled()
    assert not window.detect_button.isEnabled()
    window.worker.status.connect(lambda message: print(message, flush=True))
    deadline = time.monotonic() + 180
    while window.busy and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(.02)
    assert not window.busy, "Detection exceeded 180 seconds"
    assert not errors, errors
    assert window.report is not None
    assert heartbeat, "UI event loop stopped responding"
    count = len(window.report.detections)
    assert count > 0, "No wheat heads detected in the public wheat photograph"
    assert window.count_label.text() == f"{count:,}"
    assert window.export_image_button.isEnabled()
    for box in window.report.detections:
        assert 0 <= box.x1 < box.x2 <= window.image.width
        assert 0 <= box.y1 < box.y2 <= window.image.height
        assert .25 <= box.confidence <= 1
    window.grab().save(str(outputs / "ui_detection.png"))
    QTest.mouseClick(window.original_button, Qt.MouseButton.LeftButton)
    assert all(not item.isVisible() for item in window.viewer.items_boxes)
    QTest.mouseClick(window.marked_button, Qt.MouseButton.LeftButton)
    assert all(item.isVisible() for item in window.viewer.items_boxes)
    marked_path = outputs / "sample_annotated.png"
    with patch("wheat_counter.app.QFileDialog.getSaveFileName", return_value=(str(marked_path), "")):
        QTest.mouseClick(window.export_image_button, Qt.MouseButton.LeftButton)
    csv_path = outputs / "sample_count.csv"
    with patch("wheat_counter.app.QFileDialog.getSaveFileName", return_value=(str(csv_path), "")):
        QTest.mouseClick(window.export_csv_button, Qt.MouseButton.LeftButton)
    assert Image.open(marked_path).size == window.image.size
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert int(rows[0]["count"]) == count
    assert len(rows) == count + 1
    window.slider.setValue(35)
    assert "35%" in window.status_label.text()
    assert window.report.threshold == .25
    with patch("wheat_counter.app.QMessageBox.warning") as warning:
        window.load_image(str(outputs / "nonexistent.png"))
        warning.assert_called_once()
    assert window.report is not None
    # Selecting another picture clears the previous image's metrics and exports.
    window.load_image(str(source))
    assert window.report is None
    assert window.count_label.text() == "—"
    assert not window.export_csv_button.isEnabled()
timer.stop()
window.close()
faulthandler.cancel_dump_traceback_later()
print(json.dumps({"status": "passed", "count": count, "ui_heartbeat_ticks": len(heartbeat),
                  "exports": [str(marked_path), str(csv_path)],
                  "screenshots": [str(outputs / "ui_empty.png"), str(outputs / "ui_detection.png")]}, indent=2))
