import csv
import io
import re
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

from PIL import Image

VALIDATOR = Path(__file__).parent.parent / "scripts" / "validate_dataset.py"
GOOD_BOX = "0 0.5 0.5 0.4 0.6"


def make_jpeg(color):
    buffer = io.BytesIO()
    Image.new("RGB", (64, 48), color).save(buffer, format="JPEG")
    return buffer.getvalue()


class ValidateDatasetTest(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.raw_dir = Path(temp_dir.name) / "raw"
        self.dataset_dir = Path(temp_dir.name) / "processed"

    def build_dataset(self, samples):
        # Each sample is a dict with image_id, split, label and optionally image bytes.
        # The same image and label are written to both the fake raw data and the
        # processed dataset, so the validator's raw comparison passes by default.
        for folder in ["images/train", "images/val", "labels/train", "labels/val"]:
            (self.dataset_dir / folder).mkdir(parents=True)
        (self.raw_dir / "annotations").mkdir(parents=True)

        (self.dataset_dir / "dataset.yaml").write_text(
            "train: images/train\nval: images/val\n\nnc: 1\nnames:\n  0: gas_cylinder\n"
        )

        rows = []
        zip_path = self.raw_dir / "annotations" / "gas_cylinder_annotations_v1.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            for i, sample in enumerate(samples):
                image_id = sample["image_id"]
                split = sample["split"]
                label = sample["label"]
                image = sample.get("image") or make_jpeg((40 * i % 256, 100, 200))
                num_boxes = len([line for line in label.splitlines() if line.strip()])
                category = "clear_cylinders" if num_boxes else "negative_samples"

                raw_image = self.raw_dir / "images" / category / f"{image_id}.jpg"
                raw_image.parent.mkdir(parents=True, exist_ok=True)
                raw_image.write_bytes(image)
                (self.dataset_dir / "images" / split / f"{image_id}.jpg").write_bytes(image)
                (self.dataset_dir / "labels" / split / f"{image_id}.txt").write_text(label)

                zip_name = f"labels/train/{image_id}.txt"
                if num_boxes and zip_name not in zf.namelist():
                    zf.writestr(zip_name, label)

                rows.append({
                    "image_id": image_id,
                    "split": split,
                    "category": category,
                    "is_negative": "false" if num_boxes else "true",
                    "num_boxes": num_boxes,
                    "image_path": f"images/{split}/{image_id}.jpg",
                    "label_path": f"labels/{split}/{image_id}.txt",
                    "source_image": f"images/{category}/{image_id}.jpg",
                })

        with open(self.dataset_dir / "split_manifest.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    def run_validator(self):
        return subprocess.run(
            [sys.executable, str(VALIDATOR), "--dataset", str(self.dataset_dir), "--raw-dir", str(self.raw_dir)],
            capture_output=True,
            text=True,
        )

    def summary(self, result, name):
        match = re.search(rf"{name}:\s+(\d+)", result.stdout)
        self.assertIsNotNone(match, f"'{name}' missing from validator output:\n{result.stdout}\n{result.stderr}")
        return int(match.group(1))

    def assert_passes(self, result):
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.summary(result, "errors"), 0)
        self.assertIn("Dataset is valid.", result.stdout)

    def assert_fails_with(self, result, message, errors=None):
        self.assertEqual(result.returncode, 1)
        self.assertIn(message, result.stderr)
        self.assertNotIn("Dataset is valid.", result.stdout)
        if errors is not None:
            self.assertEqual(self.summary(result, "errors"), errors, result.stderr)

    # 1
    def test_valid_image_and_label_passes(self):
        self.build_dataset([
            {"image_id": "A", "split": "train", "label": GOOD_BOX + "\n"},
            {"image_id": "B", "split": "val", "label": GOOD_BOX + "\n"},
        ])
        result = self.run_validator()

        self.assert_passes(result)
        self.assertEqual(self.summary(result, "warnings"), 0)
        self.assertEqual(self.summary(result, "boxes"), 2)
        self.assertEqual(self.summary(result, "positives"), 2)
        self.assertEqual(self.summary(result, "negatives"), 0)

    # 2
    def test_missing_label_file_is_an_error(self):
        self.build_dataset([{"image_id": "A", "split": "train", "label": GOOD_BOX + "\n"}])
        (self.dataset_dir / "labels" / "train" / "A.txt").unlink()

        result = self.run_validator()

        self.assert_fails_with(result, "train/A: image has no label file", errors=1)

    # 3
    def test_coordinate_outside_0_1_is_an_error(self):
        self.build_dataset([{"image_id": "A", "split": "train", "label": "0 1.2 0.5 0.2 0.2\n"}])

        result = self.run_validator()

        # x = 1.2 is out of range, and the box therefore also leaves the image
        self.assert_fails_with(result, "A.txt line 1: coordinates must be between 0 and 1", errors=2)
        self.assertIn("A.txt line 1: box goes outside the image", result.stderr)

    # 4
    def test_zero_width_is_an_error(self):
        self.build_dataset([{"image_id": "A", "split": "train", "label": "0 0.5 0.5 0 0.2\n"}])

        result = self.run_validator()

        self.assert_fails_with(result, "A.txt line 1: width and height must be positive", errors=1)
        # A zero-area box is also below the 0.1% size threshold
        self.assertEqual(self.summary(result, "warnings"), 1)

    def test_negative_height_is_an_error(self):
        self.build_dataset([{"image_id": "A", "split": "train", "label": "0 0.5 0.5 0.2 -0.2\n"}])

        result = self.run_validator()

        self.assert_fails_with(result, "A.txt line 1: width and height must be positive")
        self.assertIn("A.txt line 1: coordinates must be between 0 and 1", result.stderr)

    # 5
    def test_box_beyond_image_boundary_is_an_error(self):
        # All values are inside [0, 1], but the right edge is at 0.95 + 0.1 = 1.05
        self.build_dataset([{"image_id": "A", "split": "train", "label": "0 0.95 0.5 0.2 0.2\n"}])

        result = self.run_validator()

        self.assert_fails_with(result, "A.txt line 1: box goes outside the image", errors=1)

    def test_rounding_at_image_edge_is_tolerated(self):
        # Same case as the real export: the bottom edge is at 1.0000005 because of rounding
        self.build_dataset([{"image_id": "A", "split": "train", "label": "0 0.543229 0.572266 0.165625 0.855469\n"}])

        result = self.run_validator()

        self.assert_passes(result)

    # 6
    def test_invalid_class_id_is_an_error(self):
        self.build_dataset([{"image_id": "A", "split": "train", "label": "1 0.5 0.5 0.4 0.6\n"}])

        result = self.run_validator()

        self.assert_fails_with(result, "A.txt line 1: class id is 1, expected 0", errors=1)

    # 7
    def test_duplicate_box_is_a_warning(self):
        self.build_dataset([{"image_id": "A", "split": "train", "label": f"{GOOD_BOX}\n{GOOD_BOX}\n"}])

        result = self.run_validator()

        # The guidelines ask for duplicates to be reviewed, so the validator warns but does not fail
        self.assert_passes(result)
        self.assertEqual(self.summary(result, "warnings"), 1)
        self.assertIn("A.txt line 2: duplicate box", result.stdout)

    def test_duplicate_box_written_differently_is_a_warning(self):
        self.build_dataset([{"image_id": "A", "split": "train", "label": f"{GOOD_BOX}\n0  0.50 0.5 0.400 0.6\n"}])

        result = self.run_validator()

        self.assert_passes(result)
        self.assertEqual(self.summary(result, "warnings"), 1)
        self.assertIn("A.txt line 2: duplicate box", result.stdout)

    def test_close_but_different_boxes_are_not_duplicates(self):
        self.build_dataset([{"image_id": "A", "split": "train", "label": f"{GOOD_BOX}\n0 0.5 0.5 0.4 0.61\n"}])

        result = self.run_validator()

        self.assert_passes(result)
        self.assertEqual(self.summary(result, "warnings"), 0)

    # 8
    def test_corrupt_image_is_an_error(self):
        corrupt = make_jpeg((255, 0, 0))[:100]
        self.build_dataset([{"image_id": "A", "split": "train", "label": GOOD_BOX + "\n", "image": corrupt}])

        result = self.run_validator()

        self.assertEqual(result.returncode, 1, "corrupt image was accepted:\n" + result.stdout)
        self.assertIn("A", result.stderr)

    def test_image_changed_after_copy_is_an_error(self):
        self.build_dataset([{"image_id": "A", "split": "train", "label": GOOD_BOX + "\n"}])
        (self.dataset_dir / "images" / "train" / "A.jpg").write_bytes(b"not a jpeg")

        result = self.run_validator()

        # The replaced file is both different from the original and not a valid image
        self.assert_fails_with(result, "A: image differs from the original", errors=2)
        self.assertIn("train/A.jpg: image cannot be decoded", result.stderr)

    # 9
    def test_negative_image_with_empty_label_passes(self):
        self.build_dataset([
            {"image_id": "A", "split": "train", "label": GOOD_BOX + "\n"},
            {"image_id": "N", "split": "train", "label": ""},
        ])

        result = self.run_validator()

        self.assert_passes(result)
        self.assertEqual(self.summary(result, "positives"), 1)
        self.assertEqual(self.summary(result, "negatives"), 1)
        self.assertEqual((self.dataset_dir / "labels" / "train" / "N.txt").read_text(), "")

    # 10
    def test_same_image_file_in_train_and_val_is_an_error(self):
        image = make_jpeg((0, 255, 0))
        self.build_dataset([
            {"image_id": "A", "split": "train", "label": GOOD_BOX + "\n", "image": image},
            {"image_id": "A", "split": "val", "label": GOOD_BOX + "\n", "image": image},
        ])

        result = self.run_validator()

        self.assert_fails_with(result, "A: in both train and val")

    def test_same_image_content_under_different_names_is_an_error(self):
        image = make_jpeg((0, 255, 0))
        self.build_dataset([
            {"image_id": "A", "split": "train", "label": GOOD_BOX + "\n", "image": image},
            {"image_id": "B", "split": "val", "label": GOOD_BOX + "\n", "image": image},
        ])

        result = self.run_validator()

        self.assertEqual(result.returncode, 1, "identical image in train and val was accepted:\n" + result.stdout)


    def assert_no_traceback(self, result):
        self.assertNotIn("Traceback", result.stderr)

    def test_missing_dataset_folder_is_reported(self):
        self.build_dataset([{"image_id": "A", "split": "train", "label": GOOD_BOX + "\n"}])
        self.dataset_dir = self.dataset_dir.parent / "does_not_exist"

        result = self.run_validator()

        self.assert_fails_with(result, "missing dataset.yaml")
        self.assert_no_traceback(result)

    def test_missing_annotation_export_is_reported(self):
        self.build_dataset([{"image_id": "A", "split": "train", "label": GOOD_BOX + "\n"}])
        (self.raw_dir / "annotations" / "gas_cylinder_annotations_v1.zip").unlink()

        result = self.run_validator()

        self.assert_fails_with(result, "annotation export not found", errors=1)
        self.assert_no_traceback(result)

    def test_broken_annotation_export_is_reported(self):
        self.build_dataset([{"image_id": "A", "split": "train", "label": GOOD_BOX + "\n"}])
        (self.raw_dir / "annotations" / "gas_cylinder_annotations_v1.zip").write_text("not a zip")

        result = self.run_validator()

        self.assert_fails_with(result, "annotation export is not a valid zip file", errors=1)
        self.assert_no_traceback(result)

    def test_manifest_with_missing_column_is_reported(self):
        self.build_dataset([{"image_id": "A", "split": "train", "label": GOOD_BOX + "\n"}])
        manifest = self.dataset_dir / "split_manifest.csv"
        manifest.write_text(manifest.read_text().replace(",num_boxes", ",boxes"))

        result = self.run_validator()

        self.assert_fails_with(result, "split_manifest.csv line 2: missing value for 'num_boxes'")
        self.assert_no_traceback(result)

    def test_manifest_with_non_numeric_box_count_is_reported(self):
        self.build_dataset([{"image_id": "A", "split": "train", "label": GOOD_BOX + "\n"}])
        manifest = self.dataset_dir / "split_manifest.csv"
        manifest.write_text(manifest.read_text().replace(",false,1,", ",false,one,"))

        result = self.run_validator()

        self.assert_fails_with(result, "A: num_boxes is not a number (one)", errors=1)
        self.assert_no_traceback(result)

    def test_binary_label_file_is_reported(self):
        self.build_dataset([{"image_id": "A", "split": "train", "label": GOOD_BOX + "\n"}])
        (self.dataset_dir / "labels" / "train" / "A.txt").write_bytes(b"\xff\xfe\x00")

        result = self.run_validator()

        self.assert_fails_with(result, "train/A.txt: not a text file")
        self.assert_no_traceback(result)


if __name__ == "__main__":
    unittest.main()
