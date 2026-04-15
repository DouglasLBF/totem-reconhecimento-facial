from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    database_url: str
    detector_model_path: Path
    recognizer_model_path: Path
    faces_dir: Path
    slides_dir: Path
    camera_index: int
    match_threshold: float
    idle_seconds: float
    slide_interval_seconds: float
    event_cooldown_seconds: float
    min_hours_between_events: float
    max_events_per_day: int
    totem_width: int
    totem_height: int
    panel_width: int
    panel_height: int


def get_settings() -> Settings:
    detector_model_path = BASE_DIR / os.getenv(
        "DETECTOR_MODEL_PATH", "models/face_detection_yunet_2023mar.onnx"
    )
    recognizer_model_path = BASE_DIR / os.getenv(
        "RECOGNIZER_MODEL_PATH", "models/face_recognition_sface_2021dec.onnx"
    )

    return Settings(
        database_url=os.getenv(
            "DATABASE_URL", "postgresql+psycopg2://postgres:postgres@localhost:5432/face_totem"
        ),
        detector_model_path=detector_model_path,
        recognizer_model_path=recognizer_model_path,
        faces_dir=BASE_DIR / os.getenv("FACES_DIR", "data/faces"),
        slides_dir=BASE_DIR / os.getenv("SLIDES_DIR", "assets/slides"),
        camera_index=int(os.getenv("CAMERA_INDEX", "0")),
        match_threshold=float(os.getenv("MATCH_THRESHOLD", "0.38")),
        idle_seconds=float(os.getenv("IDLE_SECONDS", "3")),
        slide_interval_seconds=float(os.getenv("SLIDE_INTERVAL_SECONDS", "2.5")),
        event_cooldown_seconds=float(os.getenv("EVENT_COOLDOWN_SECONDS", "30")),
        min_hours_between_events=float(os.getenv("MIN_HOURS_BETWEEN_EVENTS", "8")),
        max_events_per_day=int(os.getenv("MAX_EVENTS_PER_DAY", "2")),
        totem_width=int(os.getenv("TOTEM_WIDTH", "0")),   # 0 = autodetectar
        totem_height=int(os.getenv("TOTEM_HEIGHT", "0")),  # 0 = autodetectar
        panel_width=int(os.getenv("PANEL_WIDTH", "620")),
        panel_height=int(os.getenv("PANEL_HEIGHT", "460")),
    )
