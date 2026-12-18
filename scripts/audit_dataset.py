"""
PPE-Compliance-AI
Raw Dataset Audit

Performs read-only validation of the original
Ultralytics Construction-PPE dataset.
"""

import hashlib
import json
import math

from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import yaml

from PIL import Image
from tqdm import tqdm


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "data" / "raw" / "construction-ppe"

RESULTS = ROOT / "results" / "dataset"

SPLITS = ["train", "val"]

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}

TARGET_CLASSES = {0, 2, 5, 6, 11}

EXPECTED_IMAGES = 1000
EXPECTED_BOXES = 14863

BOUNDARY_TOLERANCE = 1e-5


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def calculate_sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def load_classes():

    with (DATASET / "data.yaml").open(
        encoding="utf-8"
    ) as file:

        config = yaml.safe_load(file)

    return {
        int(key): value
        for key, value in config["names"].items()
    }


def load_manifest():

    records = {}

    duplicates = []

    path = DATASET / "manifest.jsonl"

    with path.open(encoding="utf-8") as file:

        for line in file:

            if not line.strip():
                continue

            record = json.loads(line)

            key = (
                record["split"],
                record["file"]
            )

            if key in records:
                duplicates.append(key)

            records[key] = record

    return records, duplicates


def save_json(data, filename):

    path = RESULTS / filename

    with path.open("w", encoding="utf-8") as file:

        json.dump(data, file, indent=4)

    print("Saved:", path.relative_to(ROOT))


# ============================================================
# MAIN AUDIT
# ============================================================

def main():

    RESULTS.mkdir(parents=True, exist_ok=True)

    classes = load_classes()

    manifest, manifest_duplicates = load_manifest()

    image_rows = []

    annotation_rows = []

    issues = []

    class_counts = Counter()

    split_class_counts = defaultdict(Counter)

    hash_groups = defaultdict(list)

    seen_manifest = set()

    split_summary = {}

    total_annotation_rows = 0

    print("=" * 65)
    print("PPE-COMPLIANCE-AI")
    print("RAW DATASET AUDIT")
    print("=" * 65)

    print("\nDataset:", DATASET)

    print("Classes:", len(classes))

    print("Unique manifest records:", len(manifest))

    for key in manifest_duplicates:

        issues.append({
            "type": "duplicate_manifest_record",
            "split": key[0],
            "file": key[1]
        })

    # ========================================================
    # SCAN EACH SPLIT
    # ========================================================

    for split in SPLITS:

        image_dir = DATASET / "images" / split

        label_dir = DATASET / "labels" / split

        images = sorted([
            path for path in image_dir.iterdir()
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        ])

        labels = sorted(label_dir.glob("*.txt"))

        image_stems = {path.stem for path in images}

        label_stems = {path.stem for path in labels}

        missing_labels = image_stems - label_stems

        orphan_labels = label_stems - image_stems

        split_summary[split] = {
            "images": len(images),
            "label_files": len(labels),
            "missing_labels": len(missing_labels),
            "orphan_labels": len(orphan_labels),
            "corrupted_images": 0,
            "annotation_rows": 0,
            "valid_annotations": 0,
            "empty_labels": 0
        }

        for stem in sorted(missing_labels):

            issues.append({
                "type": "missing_label",
                "split": split,
                "file": stem
            })

        for stem in sorted(orphan_labels):

            issues.append({
                "type": "orphan_label",
                "split": split,
                "file": stem
            })

        # ====================================================
        # PROCESS IMAGES
        # ====================================================

        for image_path in tqdm(
            images,
            desc=f"Auditing {split}"
        ):

            filename = image_path.name

            label_path = label_dir / (
                image_path.stem + ".txt"
            )

            key = (split, filename)

            seen_manifest.add(key)

            checksum = calculate_sha256(image_path)

            hash_groups[checksum].append({
                "split": split,
                "file": filename
            })

            width = None
            height = None
            orientation = "unknown"
            image_valid = True

            try:

                with Image.open(image_path) as image:

                    image.verify()

                with Image.open(image_path) as image:

                    image.load()

                    width, height = image.size

                if width > height:
                    orientation = "landscape"

                elif height > width:
                    orientation = "portrait"

                else:
                    orientation = "square"

            except Exception as error:

                image_valid = False

                split_summary[split][
                    "corrupted_images"
                ] += 1

                issues.append({
                    "type": "corrupted_image",
                    "split": split,
                    "file": filename,
                    "error": str(error)
                })

            # =================================================
            # MANIFEST VERIFICATION
            # =================================================

            record = manifest.get(key)

            if record is None:

                issues.append({
                    "type": "missing_manifest_record",
                    "split": split,
                    "file": filename
                })

            else:

                if record.get("sha256") != checksum:

                    issues.append({
                        "type": "checksum_mismatch",
                        "split": split,
                        "file": filename
                    })

                if image_valid:

                    for field, actual in [
                        ("width", width),
                        ("height", height)
                    ]:

                        expected = record.get(field)

                        if (
                            expected is not None
                            and expected != actual
                        ):

                            issues.append({
                                "type": "dimension_mismatch",
                                "split": split,
                                "file": filename,
                                "field": field,
                                "expected": expected,
                                "actual": actual
                            })

            # =================================================
            # ANNOTATION VALIDATION
            # =================================================

            valid_boxes = 0

            target_boxes = 0

            raw_boxes = 0

            present_classes = set()

            seen_boxes = set()

            if label_path.exists():

                lines = [
                    line.strip()
                    for line in label_path.read_text(
                        encoding="utf-8"
                    ).splitlines()
                    if line.strip()
                ]

                raw_boxes = len(lines)

                total_annotation_rows += raw_boxes

                split_summary[split][
                    "annotation_rows"
                ] += raw_boxes

                if not lines:

                    split_summary[split][
                        "empty_labels"
                    ] += 1

                for line_number, line in enumerate(
                    lines, start=1
                ):

                    parts = line.split()

                    try:

                        if len(parts) != 5:

                            raise ValueError(
                                "Expected five columns"
                            )

                        class_id = int(parts[0])

                        x, y, w, h = map(
                            float, parts[1:]
                        )

                        if class_id not in classes:

                            raise ValueError(
                                "Invalid class ID"
                            )

                        if not all(
                            math.isfinite(value)
                            for value in (x, y, w, h)
                        ):

                            raise ValueError(
                                "Non-finite coordinate"
                            )

                        if not (
                            0 <= x <= 1
                            and 0 <= y <= 1
                            and 0 < w <= 1
                            and 0 < h <= 1
                        ):

                            raise ValueError(
                                "Invalid normalized coordinates"
                            )

                    except ValueError as error:

                        issues.append({
                            "type": "invalid_annotation",
                            "split": split,
                            "file": filename,
                            "line": line_number,
                            "error": str(error),
                            "annotation": line
                        })

                        continue

                    # Bounding-box corner validation

                    x_min = x - w / 2

                    y_min = y - h / 2

                    x_max = x + w / 2

                    y_max = y + h / 2

                    outside_image = (
                        x_min < -BOUNDARY_TOLERANCE
                        or y_min < -BOUNDARY_TOLERANCE
                        or x_max > 1 + BOUNDARY_TOLERANCE
                        or y_max > 1 + BOUNDARY_TOLERANCE
                    )

                    if outside_image:

                        issues.append({
                            "type": "box_outside_image",
                            "split": split,
                            "file": filename,
                            "line": line_number,
                            "annotation": line
                        })

                    box_key = (class_id, x, y, w, h)

                    if box_key in seen_boxes:

                        issues.append({
                            "type": "duplicate_annotation",
                            "split": split,
                            "file": filename,
                            "line": line_number
                        })

                    seen_boxes.add(box_key)

                    valid_boxes += 1

                    class_counts[class_id] += 1

                    split_class_counts[split][class_id] += 1

                    present_classes.add(class_id)

                    if class_id in TARGET_CLASSES:

                        target_boxes += 1

                    annotation_rows.append({
                        "split": split,
                        "image": filename,
                        "class_id": class_id,
                        "class_name": classes[class_id],
                        "x_center": x,
                        "y_center": y,
                        "width_normalized": w,
                        "height_normalized": h,
                        "area_normalized": w * h,
                        "width_pixels": (
                            w * width if width else None
                        ),
                        "height_pixels": (
                            h * height if height else None
                        ),
                        "area_pixels": (
                            w * h * width * height
                            if width and height else None
                        ),
                        "outside_image": outside_image,
                        "target_class": (
                            class_id in TARGET_CLASSES
                        )
                    })

            if record is not None and label_path.exists():

                expected_boxes = record.get("annotations")

                if (
                    expected_boxes is not None
                    and expected_boxes != raw_boxes
                ):

                    issues.append({
                        "type": "annotation_count_mismatch",
                        "split": split,
                        "file": filename,
                        "expected": expected_boxes,
                        "actual": raw_boxes
                    })

            split_summary[split][
                "valid_annotations"
            ] += valid_boxes

            image_rows.append({
                "split": split,
                "image": filename,
                "width": width,
                "height": height,
                "orientation": orientation,
                "file_size_bytes": (
                    image_path.stat().st_size
                ),
                "sha256": checksum,
                "image_valid": image_valid,
                "label_exists": label_path.exists(),
                "raw_annotations": raw_boxes,
                "valid_annotations": valid_boxes,
                "target_annotations": target_boxes,
                "unique_classes": len(present_classes),
                "classes_present": ",".join(
                    map(str, sorted(present_classes))
                )
            })

    # ========================================================
    # CHECK UNMATCHED MANIFEST RECORDS
    # ========================================================

    for key in sorted(
        set(manifest) - seen_manifest
    ):

        issues.append({
            "type": "manifest_image_not_found",
            "split": key[0],
            "file": key[1]
        })

    # ========================================================
    # EXACT DUPLICATE DETECTION
    # ========================================================

    duplicate_groups = []

    cross_split_groups = []

    for checksum, members in hash_groups.items():

        if len(members) > 1:

            group = {
                "sha256": checksum,
                "images": members
            }

            duplicate_groups.append(group)

            member_splits = {
                item["split"]
                for item in members
            }

            if len(member_splits) > 1:

                cross_split_groups.append(group)

    # ========================================================
    # CLASS DISTRIBUTION
    # ========================================================

    class_rows = []

    for class_id, class_name in classes.items():

        class_rows.append({
            "class_id": class_id,
            "class_name": class_name,
            "train": split_class_counts[
                "train"
            ][class_id],
            "val": split_class_counts[
                "val"
            ][class_id],
            "total": class_counts[class_id],
            "target_class": (
                class_id in TARGET_CLASSES
            )
        })

    image_df = pd.DataFrame(image_rows)

    annotation_df = pd.DataFrame(annotation_rows)

    class_df = pd.DataFrame(class_rows)

    issue_counts = Counter(
        issue["type"]
        for issue in issues
    )

    # ========================================================
    # DATASET SUMMARY
    # ========================================================

    summary = {
        "total_images": len(image_rows),
        "expected_images": EXPECTED_IMAGES,
        "image_count_matches_readme": (
            len(image_rows) == EXPECTED_IMAGES
        ),
        "total_annotation_rows": total_annotation_rows,
        "expected_annotations": EXPECTED_BOXES,
        "annotation_count_matches_readme": (
            total_annotation_rows == EXPECTED_BOXES
        ),
        "parsed_annotations": len(annotation_rows),
        "target_annotations": sum(
            class_counts[class_id]
            for class_id in TARGET_CLASSES
        ),
        "original_classes": len(classes),
        "target_classes": len(TARGET_CLASSES),
        "manifest_records": len(manifest),
        "exact_duplicate_groups": len(
            duplicate_groups
        ),
        "cross_split_duplicate_groups": len(
            cross_split_groups
        ),
        "total_issues": len(issues),
        "issue_counts": dict(issue_counts),
        "splits": split_summary
    }

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    image_df.to_csv(
        RESULTS / "image_statistics.csv",
        index=False
    )

    annotation_df.to_csv(
        RESULTS / "annotation_statistics.csv",
        index=False
    )

    class_df.to_csv(
        RESULTS / "class_distribution.csv",
        index=False
    )

    save_json(
        summary,
        "dataset_summary.json"
    )

    save_json({
        "total_issues": len(issues),
        "issue_counts": dict(issue_counts),
        "issues": issues
    }, "validation_report.json")

    save_json({
        "exact_duplicate_groups": duplicate_groups,
        "cross_split_duplicate_groups": (
            cross_split_groups
        )
    }, "duplicate_report.json")

    # ========================================================
    # PRINT FINAL RESULTS
    # ========================================================

    print("\n" + "=" * 65)
    print("DATASET SUMMARY")
    print("=" * 65)

    print(json.dumps(summary, indent=4))

    print("\n" + "=" * 65)
    print("CLASS DISTRIBUTION")
    print("=" * 65)

    print(class_df.to_string(index=False))

    print("\n" + "=" * 65)
    print("TARGET CLASS DISTRIBUTION")
    print("=" * 65)

    print(
        class_df[
            class_df["target_class"]
        ].to_string(index=False)
    )

    print("\n" + "=" * 65)
    print("DATASET AUDIT COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
