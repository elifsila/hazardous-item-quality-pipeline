import argparse
import csv
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).parent.parent
VAL_IDS = ["GC002", "GC007", "GC010", "GC019", "GC023"]


def read_sources(csv_path):
    sources = {}
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            image_id = row["image_id"]
            if Path(row["filename"]).stem != image_id:
                raise ValueError(f"sources.csv: filename {row['filename']} does not match id {image_id}")
            if image_id in sources:
                raise ValueError(f"sources.csv: duplicate image id {image_id}")
            sources[image_id] = row
    return sources


def find_images(images_dir):
    images = {}
    for path in images_dir.rglob("*.jpg"):
        if path.stem in images:
            raise ValueError(f"duplicate image {path.stem}: {images[path.stem]} and {path}")
        images[path.stem] = path
    return images


def read_labels(zip_path):
    labels = {}
    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            if name.startswith("labels/") and name.endswith(".txt"):
                image_id = Path(name).stem
                if image_id in labels:
                    raise ValueError(f"annotation zip: duplicate label for {image_id}")
                labels[image_id] = zf.read(name)
    return labels


def build_samples(sources, images, labels, val_ids):
    errors = []

    for image_id in sources:
        if image_id not in images:
            errors.append(f"{image_id}: in sources.csv but image not found")
    for image_id in images:
        if image_id not in sources:
            errors.append(f"{image_id}: image has no row in sources.csv")
    for image_id in labels:
        if image_id not in images:
            errors.append(f"{image_id}: annotation has no matching image")
    for image_id in val_ids:
        if image_id not in sources:
            errors.append(f"{image_id}: validation id not in dataset")

    samples = []
    for image_id in sorted(images):
        if image_id not in sources:
            continue

        image_path = images[image_id]
        category = sources[image_id]["category"]
        label = labels.get(image_id, b"")

        if image_path.parent.name != category:
            errors.append(f"{image_id}: in folder {image_path.parent.name} but sources.csv says {category}")

        num_boxes = 0
        for line in label.decode().splitlines():
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) != 5 or parts[0] != "0":
                errors.append(f"{image_id}.txt: unexpected line '{line}'")
            num_boxes += 1

        if category == "negative_samples" and num_boxes > 0:
            errors.append(f"{image_id}: confirmed negative but annotation has boxes")
        if category != "negative_samples" and num_boxes == 0:
            errors.append(f"{image_id}: no annotation and not a confirmed negative ({category})")

        samples.append({
            "image_id": image_id,
            "category": category,
            "image_path": image_path,
            "label": label,
            "num_boxes": num_boxes,
            "split": "val" if image_id in val_ids else "train",
        })

    if errors:
        raise ValueError("raw dataset is inconsistent:\n  - " + "\n  - ".join(errors))
    return samples


def write_dataset(samples, raw_dir, out_dir):
    if out_dir == raw_dir or raw_dir in out_dir.parents or out_dir in raw_dir.parents:
        raise ValueError(f"output directory {out_dir} overlaps the raw dataset {raw_dir}")
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError(f"output directory {out_dir} is not empty; refusing to overwrite")

    for folder in ["images/train", "images/val", "labels/train", "labels/val"]:
        (out_dir / folder).mkdir(parents=True, exist_ok=True)

    rows = []
    for sample in samples:
        image_id = sample["image_id"]
        split = sample["split"]
        image_path = f"images/{split}/{sample['image_path'].name}"
        label_path = f"labels/{split}/{image_id}.txt"

        shutil.copyfile(sample["image_path"], out_dir / image_path)
        (out_dir / label_path).write_bytes(sample["label"])

        rows.append({
            "image_id": image_id,
            "split": split,
            "category": sample["category"],
            "is_negative": "true" if sample["num_boxes"] == 0 else "false",
            "num_boxes": sample["num_boxes"],
            "image_path": image_path,
            "label_path": label_path,
            "source_image": sample["image_path"].relative_to(raw_dir).as_posix(),
        })

    with open(out_dir / "split_manifest.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    (out_dir / "dataset.yaml").write_text(
        "# Generated by prepare_dataset.py\n"
        "train: images/train\n"
        "val: images/val\n"
        "\n"
        "nc: 1\n"
        "names:\n"
        "  0: gas_cylinder\n"
    )


def print_summary(samples, out_dir):
    train = [s for s in samples if s["split"] == "train"]
    val = [s for s in samples if s["split"] == "val"]
    train_boxes = sum(s["num_boxes"] for s in train)
    val_boxes = sum(s["num_boxes"] for s in val)
    train_negatives = len([s for s in train if s["num_boxes"] == 0])
    val_negatives = len([s for s in val if s["num_boxes"] == 0])

    print(f"Wrote YOLO dataset to {out_dir}")
    print(f"  images:      {len(samples)}  (train {len(train)}, val {len(val)})")
    print(f"  boxes:       {train_boxes + val_boxes}  (train {train_boxes}, val {val_boxes})")
    print(f"  negatives:   {train_negatives + val_negatives}  (train {train_negatives}, val {val_negatives})")
    print(f"  val ids:     {', '.join(s['image_id'] for s in val)}")


def main():
    parser = argparse.ArgumentParser(description="Build the YOLO train/val dataset from the raw data.")
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "dataset" / "raw")
    parser.add_argument("--output", type=Path, default=ROOT / "dataset" / "processed")
    parser.add_argument("--val-ids", nargs="+", default=VAL_IDS)
    args = parser.parse_args()

    raw_dir = args.raw_dir.resolve()
    out_dir = args.output.resolve()

    try:
        sources = read_sources(raw_dir / "sources.csv")
        images = find_images(raw_dir / "images")
        labels = read_labels(raw_dir / "annotations" / "gas_cylinder_annotations_v1.zip")
        samples = build_samples(sources, images, labels, args.val_ids)
        write_dataset(samples, raw_dir, out_dir)
    except (ValueError, OSError, KeyError, zipfile.BadZipFile) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    print_summary(samples, out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
