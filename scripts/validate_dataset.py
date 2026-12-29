import argparse
import csv
import hashlib
import math
import sys
import zipfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).parent.parent


def check_structure(dataset_dir):
    errors = []

    for name in ["dataset.yaml", "split_manifest.csv", "images/train", "images/val", "labels/train", "labels/val"]:
        if not (dataset_dir / name).exists():
            errors.append(f"missing {name}")

    yaml_path = dataset_dir / "dataset.yaml"
    if yaml_path.is_file():
        try:
            lines = [line.strip() for line in yaml_path.read_text().splitlines()]
        except UnicodeDecodeError:
            errors.append("dataset.yaml: not a text file")
            return errors
        for expected in ["train: images/train", "val: images/val", "nc: 1", "0: gas_cylinder"]:
            if expected not in lines:
                errors.append(f"dataset.yaml: missing '{expected}'")

    return errors


def check_label_file(label_path):
    errors = []
    warnings = []
    num_boxes = 0
    seen = set()

    try:
        text = label_path.read_text()
    except UnicodeDecodeError:
        errors.append(f"{label_path.name}: not a text file")
        return errors, warnings, num_boxes

    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        num_boxes += 1
        where = f"{label_path.name} line {line_number}"

        parts = line.split()
        if len(parts) != 5:
            errors.append(f"{where}: expected 5 values, got {len(parts)}")
            continue
        if parts[0] != "0":
            errors.append(f"{where}: class id is {parts[0]}, expected 0")

        try:
            x, y, w, h = [float(value) for value in parts[1:]]
        except ValueError:
            errors.append(f"{where}: coordinates are not numbers")
            continue

        if not all(math.isfinite(value) for value in (x, y, w, h)):
            errors.append(f"{where}: coordinates are not finite")
            continue
        if not all(0 <= value <= 1 for value in (x, y, w, h)):
            errors.append(f"{where}: coordinates must be between 0 and 1")
        if w <= 0 or h <= 0:
            errors.append(f"{where}: width and height must be positive")

        # The export rounds to 6 decimals, so edges can be off by 0.0000005
        tolerance = 1e-6
        left, top, right, bottom = x - w / 2, y - h / 2, x + w / 2, y + h / 2
        if left < -tolerance or top < -tolerance or right > 1 + tolerance or bottom > 1 + tolerance:
            errors.append(f"{where}: box goes outside the image")

        if w * h < 0.001:
            warnings.append(f"{where}: box covers less than 0.1% of the image, review it")
        box = (parts[0], x, y, w, h)
        if box in seen:
            warnings.append(f"{where}: duplicate box")
        seen.add(box)

    return errors, warnings, num_boxes


def check_labels(dataset_dir):
    errors = []
    warnings = []
    box_counts = {}
    splits = {}

    for split in ["train", "val"]:
        image_ids = {path.stem for path in (dataset_dir / "images" / split).glob("*.jpg")}
        label_ids = {path.stem for path in (dataset_dir / "labels" / split).glob("*.txt")}

        for image_id in sorted(image_ids - label_ids):
            errors.append(f"{split}/{image_id}: image has no label file")
        for image_id in sorted(label_ids - image_ids):
            errors.append(f"{split}/{image_id}: label file has no image")

        for image_id in sorted(image_ids):
            if image_id in splits:
                errors.append(f"{image_id}: in both {splits[image_id]} and {split}")
            splits[image_id] = split

        for label_path in sorted((dataset_dir / "labels" / split).glob("*.txt")):
            file_errors, file_warnings, num_boxes = check_label_file(label_path)
            errors += [f"{split}/{e}" for e in file_errors]
            warnings += [f"{split}/{w}" for w in file_warnings]
            box_counts[label_path.stem] = num_boxes

    return errors, warnings, box_counts, splits


def check_images(dataset_dir):
    errors = []
    images_by_hash = {}

    for split in ["train", "val"]:
        for image_path in sorted((dataset_dir / "images" / split).glob("*.jpg")):
            try:
                with Image.open(image_path) as image:
                    image.load()
            except Exception as e:
                errors.append(f"{split}/{image_path.name}: image cannot be decoded ({e})")

            image_hash = hashlib.sha256(image_path.read_bytes()).hexdigest()
            images_by_hash.setdefault(image_hash, []).append(f"{split}/{image_path.name}")

    for paths in images_by_hash.values():
        splits_found = {path.split("/")[0] for path in paths}
        if len(splits_found) > 1:
            errors.append(f"identical image in train and val: {', '.join(paths)}")

    return errors


def check_manifest(dataset_dir, box_counts, splits):
    errors = []

    try:
        with open(dataset_dir / "split_manifest.csv", newline="") as f:
            rows = list(csv.DictReader(f))
    except (UnicodeDecodeError, csv.Error) as e:
        errors.append(f"split_manifest.csv cannot be read ({e})")
        return errors, []

    columns = ["image_id", "split", "category", "is_negative", "num_boxes", "image_path", "label_path", "source_image"]
    for line_number, row in enumerate(rows, start=2):
        for column in columns:
            if not row.get(column):
                errors.append(f"split_manifest.csv line {line_number}: missing value for '{column}'")
    if errors:
        return errors, []

    manifest_ids = [row["image_id"] for row in rows]
    for image_id in sorted(set(splits) - set(manifest_ids)):
        errors.append(f"{image_id}: image is not in split_manifest.csv")

    for row in rows:
        image_id = row["image_id"]
        if manifest_ids.count(image_id) > 1:
            errors.append(f"{image_id}: listed more than once in split_manifest.csv")
        if image_id not in splits:
            errors.append(f"{image_id}: in split_manifest.csv but image not found")
            continue

        if row["split"] != splits[image_id]:
            errors.append(f"{image_id}: manifest says {row['split']}, file is in {splits[image_id]}")
        if image_id not in box_counts:
            continue

        num_boxes = box_counts[image_id]
        if not row["num_boxes"].isdigit():
            errors.append(f"{image_id}: num_boxes is not a number ({row['num_boxes']})")
        elif int(row["num_boxes"]) != num_boxes:
            errors.append(f"{image_id}: manifest says {row['num_boxes']} boxes, label file has {num_boxes}")

        is_negative = row["category"] == "negative_samples"
        if is_negative and num_boxes > 0:
            errors.append(f"{image_id}: negative sample but label file has boxes")
        if not is_negative and num_boxes == 0:
            errors.append(f"{image_id}: label file is empty but image is not a negative sample")
        if row["is_negative"] != ("true" if is_negative else "false"):
            errors.append(f"{image_id}: is_negative is {row['is_negative']} for category {row['category']}")

    return errors, rows


def check_against_raw(dataset_dir, raw_dir, rows):
    errors = []

    zip_path = raw_dir / "annotations" / "gas_cylinder_annotations_v1.zip"
    if not zip_path.is_file():
        errors.append(f"annotation export not found: {zip_path}")
        return errors

    raw_labels = {}
    try:
        with zipfile.ZipFile(zip_path) as zf:
            for name in zf.namelist():
                if name.startswith("labels/") and name.endswith(".txt"):
                    raw_labels[Path(name).stem] = zf.read(name)
    except zipfile.BadZipFile:
        errors.append(f"annotation export is not a valid zip file: {zip_path}")
        return errors

    for row in rows:
        image_id = row["image_id"]
        image_path = dataset_dir / row["image_path"]
        label_path = dataset_dir / row["label_path"]
        raw_image = raw_dir / row["source_image"]

        if not raw_image.exists():
            errors.append(f"{image_id}: original image {row['source_image']} not found")
        elif image_path.exists() and image_path.read_bytes() != raw_image.read_bytes():
            errors.append(f"{image_id}: image differs from the original")

        if label_path.exists() and label_path.read_bytes() != raw_labels.get(image_id, b""):
            errors.append(f"{image_id}: label differs from the annotation export")

    return errors


def main():
    parser = argparse.ArgumentParser(description="Validate the YOLO dataset created by prepare_dataset.py.")
    parser.add_argument("--dataset", type=Path, default=ROOT / "dataset" / "processed")
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "dataset" / "raw")
    args = parser.parse_args()

    dataset_dir = args.dataset.resolve()
    raw_dir = args.raw_dir.resolve()

    errors = check_structure(dataset_dir)
    if errors:
        print("\n".join(f"error: {e}" for e in errors), file=sys.stderr)
        return 1

    label_errors, warnings, box_counts, splits = check_labels(dataset_dir)
    image_errors = check_images(dataset_dir)
    manifest_errors, rows = check_manifest(dataset_dir, box_counts, splits)
    raw_errors = check_against_raw(dataset_dir, raw_dir, rows)
    errors = label_errors + image_errors + manifest_errors + raw_errors

    for warning in warnings:
        print(f"warning: {warning}")
    for error in errors:
        print(f"error: {error}", file=sys.stderr)

    train_ids = [i for i in splits if splits[i] == "train"]
    val_ids = [i for i in splits if splits[i] == "val"]
    positives = [i for i in box_counts if box_counts[i] > 0]
    negatives = [i for i in box_counts if box_counts[i] == 0]

    print(f"Checked {dataset_dir}")
    print(f"  images:      {len(splits)}  (train {len(train_ids)}, val {len(val_ids)})")
    print(f"  boxes:       {sum(box_counts.values())}")
    print(f"  positives:   {len(positives)}")
    print(f"  negatives:   {len(negatives)}")
    print(f"  warnings:    {len(warnings)}")
    print(f"  errors:      {len(errors)}")

    if errors:
        return 1
    print("Dataset is valid.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
