from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

SOURCE = Path("assets/videos/construction_test_01.mp4")
OUTPUT = Path("data/robustness/videos")

OUTPUT.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(42)


def low_light(frame):
    return np.clip(
        frame.astype(np.float32) * 0.55, 0, 255
    ).astype(np.uint8)


def gaussian_blur(frame):
    return cv2.GaussianBlur(frame, (7, 7), 2)


def gaussian_noise(frame):
    noise = rng.normal(0, 12, frame.shape)

    return np.clip(
        frame.astype(np.float32) + noise, 0, 255
    ).astype(np.uint8)


def motion_blur(frame):
    kernel_size = 15

    kernel = np.zeros(
        (kernel_size, kernel_size),
        dtype=np.float32
    )

    kernel[kernel_size // 2, :] = 1.0 / kernel_size

    return cv2.filter2D(frame, -1, kernel)


def combined(frame):
    frame = low_light(frame)
    frame = gaussian_blur(frame)
    frame = gaussian_noise(frame)

    return frame


CONDITIONS = {
    "low_light": low_light,
    "gaussian_blur": gaussian_blur,
    "gaussian_noise": gaussian_noise,
    "motion_blur": motion_blur,
    "combined": combined
}


def main():
    cap = cv2.VideoCapture(str(SOURCE))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {SOURCE}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writers = {}

    print("=" * 60)
    print("PPE VIDEO ROBUSTNESS GENERATION")
    print("=" * 60)

    print(f"Resolution: {width}x{height}")
    print(f"FPS: {fps:.2f}")
    print(f"Frames: {frames}")

    try:
        for condition in CONDITIONS:
            path = OUTPUT / f"construction_{condition}.mp4"

            writer = cv2.VideoWriter(
                str(path),
                fourcc,
                fps,
                (width, height)
            )

            if not writer.isOpened():
                raise RuntimeError(f"Cannot create {path}")

            writers[condition] = writer

        processed = 0

        with tqdm(total=frames, desc="Generating videos") as bar:
            while True:
                success, frame = cap.read()

                if not success:
                    break

                for condition, transform in CONDITIONS.items():
                    distorted = transform(frame)
                    writers[condition].write(distorted)

                processed += 1
                bar.update(1)

    finally:
        cap.release()

        for writer in writers.values():
            writer.release()

    print(f"\nProcessed frames: {processed}")

    print("\nGenerated videos:")

    for file in sorted(OUTPUT.glob("*.mp4")):
        size = file.stat().st_size / (1024 ** 2)
        print(f"{file.name}: {size:.2f} MB")

    print("\nVIDEO ROBUSTNESS GENERATION COMPLETED")


if __name__ == "__main__":
    main()
    