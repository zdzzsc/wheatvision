import csv
import tempfile
import unittest
from pathlib import Path
from PIL import Image
from wheat_counter.inference import Detection, Report, annotated_image, export_csv, read_image


class ImageAndExportTests(unittest.TestCase):
    def test_exif_orientation_is_applied_before_coordinates(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rotated.jpg"
            image = Image.new("RGB", (40, 20), "white")
            exif = Image.Exif()
            exif[274] = 6
            image.save(path, exif=exif)
            loaded = read_image(path)
            self.assertEqual(loaded.size, (20, 40))
            self.assertEqual(loaded.mode, "RGB")

    def test_empty_detection_still_exports_zero_count(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "empty.csv"
            export_csv(path, "empty.png", Image.new("RGB", (100, 80)), Report([], .5, .25))
            with path.open(encoding='utf-8-sig', newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["count"], "0")
            self.assertEqual(rows[0]["record_type"], "summary")

    def test_annotation_preserves_original_and_exports_pixel_coordinates(self):
        image = Image.new("RGB", (200, 120), "white")
        report = Report([Detection(10, 30, 80, 100, .875)], .7, .25)
        marked = annotated_image(image, report)
        self.assertEqual(marked.size, image.size)
        self.assertEqual(image.getpixel((10, 70)), (255, 255, 255))
        self.assertNotEqual(marked.getpixel((10, 70)), image.getpixel((10, 70)))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.csv"
            export_csv(path, "=example.png", image, report)
            with path.open(encoding='utf-8-sig', newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(rows[1]["x1"], "10")
            self.assertEqual(rows[1]["y2"], "100")
            self.assertEqual(rows[1]["confidence"], "0.875")
            self.assertEqual(rows[0]["image"], "'=example.png")


if __name__ == "__main__":
    unittest.main()
