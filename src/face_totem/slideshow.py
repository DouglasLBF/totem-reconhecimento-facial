from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


def ensure_default_slide(slides_dir: Path) -> None:
    slides_dir.mkdir(parents=True, exist_ok=True)
    files = list(slides_dir.glob("*.jpg")) + list(slides_dir.glob("*.png"))
    if files:
        return

    image = Image.new("RGB", (1280, 720), (20, 20, 20))
    draw = ImageDraw.Draw(image)
    draw.text((90, 300), "Aproxime o rosto para registrar passagem", fill=(255, 255, 255))
    image.save(slides_dir / "slide_inicial.jpg", quality=90)


def load_slides(slides_dir: Path) -> list[np.ndarray]:
    ensure_default_slide(slides_dir)
    slide_paths = sorted(
        [*slides_dir.glob("*.jpg"), *slides_dir.glob("*.jpeg"), *slides_dir.glob("*.png")]
    )
    slides: list[np.ndarray] = []
    for slide_path in slide_paths:
        image = cv2.imread(str(slide_path))
        if image is not None:
            slides.append(image)
    return slides


def fit_slide(slide: np.ndarray, width: int, height: int) -> np.ndarray:
    return cv2.resize(slide, (width, height), interpolation=cv2.INTER_AREA)
