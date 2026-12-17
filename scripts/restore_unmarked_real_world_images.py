"""Restore clean-looking real-world image copies by removing drawn annotations."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
IMAGE_ROOT = ROOT / "real_world_images"


def remove_marks(image: Image.Image) -> Image.Image:
    array = np.array(image.convert("RGB"))
    hsv = cv2.cvtColor(array, cv2.COLOR_RGB2HSV)
    red_a = cv2.inRange(hsv, np.array([0, 120, 80]), np.array([12, 255, 255]))
    red_b = cv2.inRange(hsv, np.array([168, 120, 80]), np.array([179, 255, 255]))
    mask = cv2.bitwise_or(red_a, red_b)
    mask[:38, :180] = 255
    mask = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=1)
    cleaned = cv2.inpaint(cv2.cvtColor(array, cv2.COLOR_RGB2BGR), mask, 5, cv2.INPAINT_TELEA)
    return Image.fromarray(cv2.cvtColor(cleaned, cv2.COLOR_BGR2RGB))


def main() -> None:
    count = 0
    for category in ("mug", "spoon"):
        folder = IMAGE_ROOT / category
        for source in folder.iterdir():
            if source.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            with Image.open(source) as image:
                cleaned = remove_marks(image)
                cleaned.save(source, quality=95 if source.suffix.lower() in {".jpg", ".jpeg"} else None)
            count += 1
    print(f"Restored {count} unmarked image files")


if __name__ == "__main__":
    main()
