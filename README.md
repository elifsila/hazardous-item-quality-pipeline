# Hazardous Item Quality Pipeline

A small, reproducible data-quality pipeline for a single-class object detection dataset of **gas cylinders** (`gas_cylinder`, class ID `0`), prepared in YOLO format.

## Objective and scope

This case study covers the data side of a hazardous-item detection prototype:

- sourcing a small, openly licensed image set with documented provenance,
- annotating it according to written guidelines,
- converting it into a YOLO train/validation dataset,
- validating the result automatically, with unit tests for the validator.

No model was trained or evaluated as part of this work.

## Dataset

| | Images | Bounding boxes | Positive | Negative |
| --- | ---: | ---: | ---: | ---: |
| Train | 20 | 129 | 16 | 4 |
| Validation | 5 | 14 | 4 | 1 |
| **Total** | **25** | **143** | **20** | **5** |

Images were selected to cover six scenario categories so that the set includes difficult cases rather than only clean examples:

| Category | Images |
| --- | ---: |
| `clear_cylinders` | 4 |
| `horizontal_tilted` | 4 |
| `partial_occlusion` | 4 |
| `industrial_clutter` | 4 |
| `damaged_distant` | 4 |
| `negative_samples` (hard negatives: scrap metal, pipes, racks) | 5 |

The validation split is fixed to five images (`GC002`, `GC007`, `GC010`, `GC019`, `GC023`), one each from `clear_cylinders`, `horizontal_tilted`, `partial_occlusion`, `damaged_distant` and `negative_samples`. The `industrial_clutter` category has no validation image.

**Sourcing.** 20 images come from Wikimedia Commons and 5 are panels extracted from Figure 1 of the CylinDeRS paper (*Sensors* 2025, [doi:10.3390/s25041016](https://doi.org/10.3390/s25041016)), published under CC BY 4.0. Images were resized proportionally where needed, EXIF orientation was applied and they were re-encoded as JPEG. They were not cropped, except that the CylinDeRS panels were extracted from the composite figure. Every image is listed with its source URL, author, license, date and notes in [`dataset/raw/sources.csv`](dataset/raw/sources.csv).

## Repository structure

```text
dataset/
  raw/
    images/<category>/GCxxx.jpg          source images, grouped by category
    annotations/gas_cylinder_annotations_v1.zip   YOLO annotation export
    sources.csv                          source and license metadata
  processed/                             generated YOLO dataset
    images/{train,val}/
    labels/{train,val}/
    dataset.yaml
    split_manifest.csv                   per-image split, category and box count
docs/
  labeling_guidelines.md                 annotation rules
scripts/
  prepare_dataset.py                     raw data -> YOLO dataset
  validate_dataset.py                    dataset validation
tests/
  test_validate_dataset.py               unit tests for the validator
```

## Installation

Tested with Python 3.13.3.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Preparing the dataset

```bash
python3 scripts/prepare_dataset.py --output /path/to/new_folder
```

The script reads `sources.csv`, the raw images and the annotation export, checks that they are consistent, and writes the images, labels, `dataset.yaml` and `split_manifest.csv`. It does not overwrite a non-empty folder, so always pass a new, empty `--output` folder; the committed `dataset/processed/` is left unchanged. Rebuilding from the raw data produces output identical to the committed `dataset/processed/`.

## Validating the dataset

```bash
python3 scripts/validate_dataset.py
```

By default the validator checks `dataset/processed/` against `dataset/raw/`. Use `--dataset` and `--raw-dir` to point it elsewhere. It checks:

- folder layout and `dataset.yaml`;
- label format: 5 values per line, class `0`, finite coordinates in [0, 1], positive width and height, and boxes inside the image;
- matching image and label files, and decodable images;
- no image in both splits, by file name or by identical content;
- consistency of `split_manifest.csv` with the files, including box counts and negative flags;
- processed images and labels match the raw source images and annotation export byte for byte.

Boxes smaller than 0.1% of the image and duplicate boxes are reported as warnings for review, as the guidelines require. The script exits with code `1` if any error is found.

Current result:

```text
images:      25  (train 20, val 5)
boxes:       143
positives:   20
negatives:   5
warnings:    0
errors:      0
Dataset is valid.
```

## Tests

```bash
python3 -m unittest discover -s tests
```

All 22 tests pass. Each test builds a small synthetic dataset and checks that the validator accepts valid data and reports each type of defect, including corrupt or missing files.

## Annotation

Annotation follows [`docs/labeling_guidelines.md`](docs/labeling_guidelines.md), which defines the class scope, box rules, edge cases (occlusion, truncation, small or damaged objects, negatives) and the QA process.

Annotation was done in [CVAT](https://www.cvat.ai/). Labels were produced with AI-assisted pre-annotation and then **manually reviewed and corrected** in CVAT image by image against the guidelines. The reviewed result was exported from CVAT in YOLO format and is stored as `dataset/raw/annotations/gas_cylinder_annotations_v1.zip`. Negative images have empty label files.

## Limitations

- With 25 images, the dataset demonstrates the pipeline but is not large enough to train or benchmark a production detector.
- The validation split has only 5 images and 14 boxes, so any metric computed on it would have high variance.
- The `industrial_clutter` category is not represented in the validation split, so performance in cluttered industrial scenes could not be checked on held-out data.
- Each image was labelled by a single annotator with AI assistance; there was no independent second review and no inter-annotator agreement measurement.
- The images come from public sources and may not represent the target deployment environment (camera, viewpoint, lighting).
- Some source images are derived from the same upstream datasets (for example, `GC004` and `GC020` both come from the same Roboflow source), which reduces diversity.

## Licensing and attribution

The code and documentation in this repository are released under the [MIT License](LICENSE).

**The images are not covered by the MIT License.** Each image keeps its original license: CC BY-SA 4.0 (11), CC BY 4.0 (7), CC BY 2.0 (3), CC0 (2), public domain (1) and CC BY-SA 2.0 (1). Author, source URL and license for every image are listed in [`dataset/raw/sources.csv`](dataset/raw/sources.csv), which serves as the attribution record. Images under CC BY-SA licenses were modified as described above and remain under their respective share-alike terms. If you reuse the images, keep their attribution and follow their licenses.
