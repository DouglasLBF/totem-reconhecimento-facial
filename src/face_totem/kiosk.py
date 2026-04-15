from __future__ import annotations

import time
from datetime import timedelta

import cv2
import numpy as np

from .config import get_settings
from .face_engine import FaceEngine
from .repository import (
    KnownFace,
    can_register_employee_event,
    load_known_faces,
    register_passage,
)
from .slideshow import fit_slide, load_slides


def detect_screen_size() -> tuple[int, int]:
    """Detecta resolução real do monitor via tkinter (sem abrir janela visível)."""
    try:
        import tkinter as tk
        root = tk.Tk()
        root.withdraw()
        w = root.winfo_screenwidth()
        h = root.winfo_screenheight()
        root.destroy()
        return w, h
    except Exception:
        return 1920, 1080


def letterbox_frame(frame: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Redimensiona frame preservando proporção, preenchendo com preto."""
    fh, fw = frame.shape[:2]
    scale = min(target_w / fw, target_h / fh)
    new_w = int(fw * scale)
    new_h = int(fh * scale)
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    y_off = (target_h - new_h) // 2
    x_off = (target_w - new_w) // 2
    canvas[y_off:y_off + new_h, x_off:x_off + new_w] = resized
    return canvas


def draw_centered_panel(
    background: np.ndarray,
    panel: np.ndarray,
    panel_w: int,
    panel_h: int,
) -> tuple[np.ndarray, int, int]:
    """Cola o painel (webcam, sem distorção) centralizado no canvas do monitor."""
    bg_h, bg_w = background.shape[:2]
    canvas = background.copy()

    # Encaixa o frame da webcam no painel sem distorcer
    panel_fit = letterbox_frame(panel, panel_w, panel_h)

    x0 = (bg_w - panel_w) // 2
    y0 = (bg_h - panel_h) // 2

    canvas[y0:y0 + panel_h, x0:x0 + panel_w] = panel_fit

    # Borda decorativa
    cv2.rectangle(canvas, (x0 - 4, y0 - 4), (x0 + panel_w + 4, y0 + panel_h + 4), (255, 255, 255), 2)
    cv2.rectangle(canvas, (x0 - 8, y0 - 8), (x0 + panel_w + 8, y0 + panel_h + 8), (40, 40, 40), 2)
    return canvas, x0, y0


def best_match(query_embedding: np.ndarray, known_faces: list[KnownFace]) -> tuple[KnownFace | None, float]:
    if not known_faces:
        return None, -1.0
    best_face: KnownFace | None = None
    best_score = -1.0
    for known in known_faces:
        score = float(np.dot(query_embedding, known.embedding))
        if score > best_score:
            best_score = score
            best_face = known
    return best_face, best_score


def format_remaining(seconds: int) -> str:
    delta = timedelta(seconds=max(0, seconds))
    total_seconds = int(delta.total_seconds())
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    secs = total_seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def main() -> None:
    settings = get_settings()
    engine = FaceEngine(settings.detector_model_path, settings.recognizer_model_path)

    known_faces = load_known_faces()
    last_reload = time.monotonic()
    reload_interval = 60.0

    slides = load_slides(settings.slides_dir)
    current_slide = 0
    last_slide_change = time.monotonic()

    # Resolução do monitor — usa .env ou autodetecta
    if settings.totem_width > 0 and settings.totem_height > 0:
        screen_w, screen_h = settings.totem_width, settings.totem_height
    else:
        screen_w, screen_h = detect_screen_size()
    print(f"Resolução do totem: {screen_w}x{screen_h}")

    panel_w = settings.panel_width
    panel_h = settings.panel_height

    cap = cv2.VideoCapture(settings.camera_index)
    if not cap.isOpened():
        raise RuntimeError("Não foi possível abrir a câmera.")

    window_name = "Totem Facial"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    last_face_seen = time.monotonic()
    last_event_by_employee: dict[int, float] = {}
    status_message = ""
    status_color = (255, 255, 255)
    status_expires_at = 0.0
    freeze_until = 0.0
    frozen_frame: np.ndarray | None = None

    while True:
        ok, frame = cap.read()
        if not ok:
            continue

        frame_h, frame_w = frame.shape[:2]
        now = time.monotonic()

        # Pausa pós-registro: congela frame por 5 s como confirmação visual
        if frozen_frame is not None and now < freeze_until:
            display_frame = frozen_frame
        else:
            frozen_frame = None  # expirou — limpa

            if now - last_reload >= reload_interval:
                known_faces = load_known_faces()
                last_reload = now

            faces = engine.detect(frame)
            has_face = len(faces) > 0

            display_frame = frame.copy()

            if has_face:
                last_face_seen = now
                face = faces[0]
                emb = engine.embedding(frame, face)
                known, score = best_match(emb, known_faces)

                x, y, w, h = face[:4].astype(int)
                cv2.rectangle(display_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

                if known is not None and score >= settings.match_threshold:
                    label = f"{known.full_name} ({score:.3f})"
                    last_event = last_event_by_employee.get(known.employee_id, 0.0)
                    if now - last_event >= settings.event_cooldown_seconds:
                        decision = can_register_employee_event(
                            known.employee_id,
                            settings.min_hours_between_events,
                            settings.max_events_per_day,
                        )
                        # Sempre atualiza o cooldown (permitido ou bloqueado) para nao
                        # re-checar a cada frame.
                        last_event_by_employee[known.employee_id] = now

                        if decision.allowed:
                            register_passage(known.employee_id, known.full_name, score)
                            status_message = f"{known.full_name}: {decision.message}"
                            status_color = (60, 220, 100)
                            status_expires_at = now + 5.0
                            # Congela frame e mensagem por 5 s
                            freeze_until = now + 5.0
                            frozen_frame = display_frame.copy()
                        else:
                            if decision.remaining_seconds > 0:
                                falta = format_remaining(decision.remaining_seconds)
                                status_message = (
                                    f"{known.full_name}: nao pode registrar, "
                                    f"ainda nao cumpriu os horarios. Falta: {falta}"
                                )
                            else:
                                status_message = f"{known.full_name}: {decision.message}"
                            status_color = (70, 70, 255)
                            status_expires_at = now + 5.0
                else:
                    label = f"Nao reconhecido ({score:.3f})"

                cv2.putText(
                    display_frame,
                    label,
                    (x, max(30, y - 12)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 255),
                    2,
                )           
        idle_for = now - last_face_seen
        if slides:
            if idle_for >= settings.idle_seconds and now - last_slide_change >= settings.slide_interval_seconds:
                current_slide = (current_slide + 1) % len(slides)
                last_slide_change = now
            # Fundo ocupa o monitor inteiro sem distorcer o slide
            background = fit_slide(slides[current_slide], screen_w, screen_h)
        else:
            background = np.zeros((screen_h, screen_w, 3), dtype=np.uint8)

        # Painel da webcam: tamanho fixo, sem distorção, centralizado no monitor
        composed, x0, y0 = draw_centered_panel(background, display_frame, panel_w, panel_h)     

        if now <= status_expires_at and status_message:
            cv2.rectangle(composed, (30, 30), (screen_w - 30, 85), (20, 20, 20), -1)
            cv2.putText(
                composed,
                status_message,
                (40, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                status_color,
                2,
            )

        cv2.imshow(window_name, composed)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
