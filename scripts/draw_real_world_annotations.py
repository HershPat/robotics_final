"""Draw the real-world grasp annotations onto separate image copies."""

import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "real_world_images"
OUTPUT = SOURCE / "annotated"


def draw_point(image: Image.Image, x: int, y: int, label: str) -> Image.Image:
    image = image.convert("RGB")
    draw = ImageDraw.Draw(image)
    size = max(8, min(image.size) // 70)
    width = max(2, size // 3)
    draw.ellipse((x - size, y - size, x + size, y + size), outline="red", width=width)
    draw.line((x - size * 2, y, x + size * 2, y), fill="red", width=width)
    draw.line((x, y - size * 2, x, y + size * 2), fill="red", width=width)
    font = ImageFont.load_default()
    draw.rectangle((8, 8, 8 + 150, 30), fill="white")
    draw.text((12, 12), label, fill="red", font=font)
    return image


def remove_existing_annotation(image: Image.Image) -> Image.Image:
    """Remove the red crosshair and white label from a previously marked copy."""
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
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (SOURCE / "annotations.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        source = SOURCE / row["category"] / row["filename"]
        target_dir = OUTPUT / row["category"]
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / row["filename"]
        with Image.open(source) as image:
            image = remove_existing_annotation(image)
            annotated = draw_point(
                image,
                int(float(row["grasp_x"])),
                int(float(row["grasp_y"])),
                f"grasp ({row['grasp_x']}, {row['grasp_y']})",
            )
            annotated.save(target, quality=95 if target.suffix.lower() in {".jpg", ".jpeg"} else None)
    print(f"Wrote {len(rows)} annotated copies to {OUTPUT}")


if __name__ == "__main__":
    main()
