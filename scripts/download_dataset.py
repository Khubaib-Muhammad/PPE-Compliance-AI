"""
PPE-Compliance-AI
Public Dataset Acquisition

Downloads the official Ultralytics Construction-PPE dataset,
verifies the ZIP archive and extracts it into data/raw.

No model training or dataset modification is performed.
"""

import hashlib
import json
import time
import zipfile

from datetime import datetime, timezone
from pathlib import Path

import requests
import yaml
from tqdm import tqdm


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = ROOT / "configs" / "construction-ppe-original.yaml"

RAW_DIR = ROOT / "data" / "raw"

ARCHIVE_PATH = RAW_DIR / "construction-ppe.zip"

PARTIAL_PATH = RAW_DIR / "construction-ppe.zip.part"

DATASET_DIR = RAW_DIR / "construction-ppe"

METADATA_PATH = (
    ROOT / "results" / "dataset" / "acquisition_metadata.json"
)

CHUNK_SIZE = 1024 * 1024

MAX_RETRIES = 10


# ============================================================
# LOAD DATASET CONFIGURATION
# ============================================================

def load_config():

    if not CONFIG_PATH.is_file():
        raise FileNotFoundError(CONFIG_PATH)

    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    url = config.get("download")

    if not isinstance(url, str) or not url.startswith("https://"):
        raise ValueError("Invalid dataset download URL.")

    return config


# ============================================================
# DOWNLOAD DATASET
# ============================================================

def download_dataset(url):

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if ARCHIVE_PATH.exists():
        print("Dataset archive already exists.")
        return

    for attempt in range(1, MAX_RETRIES + 1):

        try:

            downloaded = (
                PARTIAL_PATH.stat().st_size
                if PARTIAL_PATH.exists()
                else 0
            )

            headers = {"Accept-Encoding": "identity"}

            if downloaded > 0:
                headers["Range"] = f"bytes={downloaded}-"

            with requests.get(
                url,
                headers=headers,
                stream=True,
                timeout=(30, 120)
            ) as response:

                response.raise_for_status()

                if response.status_code == 206:

                    content_range = response.headers.get(
                        "Content-Range", ""
                    )

                    if not content_range.startswith(
                        f"bytes {downloaded}-"
                    ):
                        raise ValueError(
                            "Unexpected download range."
                        )

                    mode = "ab"

                else:
                    downloaded = 0
                    mode = "wb"

                content_length = response.headers.get(
                    "Content-Length"
                )

                total_size = (
                    downloaded + int(content_length)
                    if content_length is not None
                    else None
                )

                print(
                    f"\nDownload attempt "
                    f"{attempt}/{MAX_RETRIES}"
                )

                with PARTIAL_PATH.open(mode) as file:

                    with tqdm(
                        total=total_size,
                        initial=downloaded,
                        unit="B",
                        unit_scale=True,
                        desc="Downloading dataset"
                    ) as progress:

                        for chunk in response.iter_content(
                            chunk_size=CHUNK_SIZE
                        ):

                            if chunk:
                                file.write(chunk)
                                progress.update(len(chunk))

                if (
                    total_size is not None
                    and PARTIAL_PATH.stat().st_size != total_size
                ):
                    raise IOError("Incomplete download.")

            PARTIAL_PATH.replace(ARCHIVE_PATH)

            print("\nDataset download completed.")

            return

        except (requests.RequestException, OSError) as error:

            print(f"\nDownload interrupted: {error}")

            if attempt == MAX_RETRIES:
                raise RuntimeError(
                    "Dataset download failed after all retries."
                ) from error

            time.sleep(min(attempt * 5, 30))


# ============================================================
# VERIFY ARCHIVE
# ============================================================

def verify_archive():

    print("\nVerifying ZIP archive...")

    if not zipfile.is_zipfile(ARCHIVE_PATH):
        raise ValueError("Downloaded file is not a valid ZIP.")

    with zipfile.ZipFile(ARCHIVE_PATH, "r") as archive:

        corrupted_file = archive.testzip()

        if corrupted_file is not None:
            raise ValueError(
                f"Corrupted archive member: {corrupted_file}"
            )

    print("Archive integrity: PASSED")


# ============================================================
# CALCULATE SHA256 CHECKSUM
# ============================================================

def calculate_sha256(path):

    sha256 = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(CHUNK_SIZE), b""
        ):
            sha256.update(chunk)

    return sha256.hexdigest()


# ============================================================
# EXTRACT DATASET
# ============================================================

def extract_dataset():

    if DATASET_DIR.exists():

        print("\nDataset directory already exists.")
        print("Skipping extraction.")

        return

    print("\nExtracting dataset...")

    with zipfile.ZipFile(ARCHIVE_PATH, "r") as archive:

        members = archive.infolist()

        # Prevent extraction outside the raw directory.
        for member in members:

            destination = (
                RAW_DIR / member.filename
            ).resolve()

            if not destination.is_relative_to(
                RAW_DIR.resolve()
            ):
                raise ValueError(
                    f"Unsafe archive path: {member.filename}"
                )

        for member in tqdm(
            members,
            desc="Extracting files"
        ):
            archive.extract(member, RAW_DIR)

    if not DATASET_DIR.is_dir():
        raise FileNotFoundError(
            "Expected dataset directory was not found."
        )

    print("Dataset extraction completed.")


# ============================================================
# BASIC DATASET STRUCTURE INSPECTION
# ============================================================

def inspect_dataset():

    image_extensions = {
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".webp"
    }

    statistics = {}

    for split in ["train", "val", "test"]:

        image_dir = DATASET_DIR / "images" / split

        label_dir = DATASET_DIR / "labels" / split

        if not image_dir.exists():
            continue

        images = [
            path
            for path in image_dir.rglob("*")
            if path.is_file()
            and path.suffix.lower() in image_extensions
        ]

        labels = (
            list(label_dir.rglob("*.txt"))
            if label_dir.exists()
            else []
        )

        statistics[split] = {
            "images": len(images),
            "label_files": len(labels)
        }

    return statistics


# ============================================================
# SAVE ACQUISITION METADATA
# ============================================================

def save_metadata(config, checksum, statistics):

    METADATA_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    metadata = {
        "dataset": "Ultralytics Construction-PPE",
        "release": "November 2026",
        "license": "CC BY 4.0",
        "source_url": config["download"],
        "acquisition_time_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "archive": ARCHIVE_PATH.relative_to(ROOT).as_posix(),
        "archive_size_bytes": ARCHIVE_PATH.stat().st_size,
        "archive_sha256": checksum,
        "dataset_path": DATASET_DIR.relative_to(ROOT).as_posix(),
        "original_classes": config["names"],
        "number_of_classes": len(config["names"]),
        "splits": statistics
    }

    with METADATA_PATH.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(metadata, file, indent=4)

    print(f"\nMetadata saved: {METADATA_PATH}")


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("PPE-COMPLIANCE-AI")
    print("PUBLIC DATASET ACQUISITION")
    print("=" * 65)

    config = load_config()

    print("\nDataset: Ultralytics Construction-PPE")
    print("Source:", config["download"])
    print("Destination:", DATASET_DIR)

    download_dataset(config["download"])

    verify_archive()

    checksum = calculate_sha256(ARCHIVE_PATH)

    print("\nSHA256:", checksum)

    extract_dataset()

    statistics = inspect_dataset()

    print("\n" + "=" * 65)
    print("DATASET STRUCTURE SUMMARY")
    print("=" * 65)

    for split, values in statistics.items():

        print(f"\n{split.upper()}")

        print("Images:", values["images"])

        print("Label files:", values["label_files"])

    print("\nOriginal classes:")

    for class_id, class_name in config["names"].items():

        print(f"  {class_id}: {class_name}")

    save_metadata(config, checksum, statistics)

    print("\n" + "=" * 65)
    print("DATASET ACQUISITION COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()