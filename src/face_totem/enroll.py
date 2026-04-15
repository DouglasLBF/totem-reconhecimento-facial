from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from .config import get_settings
from .face_engine import FaceEngine
from .repository import upsert_employee


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cadastro facial de funcionário")
    parser.add_argument("--employee-code", required=True, help="Matrícula/código do funcionário")
    parser.add_argument("--name", required=True, help="Nome completo")
    parser.add_argument("--department", default=None, help="Departamento")
    parser.add_argument("--samples", type=int, default=8, help="Quantidade de capturas")
    return parser.parse_args()


def draw_status(frame: np.ndarray, text: str) -> None:
    cv2.rectangle(frame, (12, 12), (930, 80), (0, 0, 0), -1)
    cv2.putText(frame, text, (25, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)


def save_face_image(output_dir: Path, frame: np.ndarray, index: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_dir / f"capture_{index:02d}.jpg"), frame)


def main() -> None:
    args = parse_args()
    settings = get_settings()

    engine = FaceEngine(settings.detector_model_path, settings.recognizer_model_path)

    cap = cv2.VideoCapture(settings.camera_index)
    if not cap.isOpened():
        raise RuntimeError("Não foi possível abrir a câmera.")

    employee_dir = settings.faces_dir / args.employee_code
    embeddings: list[np.ndarray] = []
    last_capture_time = 0.0
    min_interval = 0.8

    print("Pressione Q para sair.")

    while len(embeddings) < args.samples:
        ok, frame = cap.read()
        if not ok:
            continue

        faces = engine.detect(frame)
        now = time.monotonic()
        if len(faces) > 0 and (now - last_capture_time) >= min_interval:
            face = faces[0]
            emb = engine.embedding(frame, face)
            embeddings.append(emb)
            save_face_image(employee_dir, frame, len(embeddings))
            last_capture_time = now

        text = f"Cadastro {args.name} | Coletas: {len(embeddings)}/{args.samples}"
        draw_status(frame, text)

        if len(faces) > 0:
            x, y, w, h = faces[0][:4].astype(int)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        cv2.imshow("Cadastro Facial", frame)
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

    if len(embeddings) < max(3, args.samples // 2):
        raise RuntimeError("Poucas amostras coletadas. Tente novamente.")

    average_embedding = np.mean(np.stack(embeddings, axis=0), axis=0)
    average_embedding = average_embedding / np.linalg.norm(average_embedding)

    employee_id = upsert_employee(
        employee_code=args.employee_code,
        full_name=args.name,
        department=args.department,
        photo_dir=str(employee_dir),
        embedding=average_embedding,
    )

    print(f"Funcionário salvo com sucesso. ID={employee_id}")


if __name__ == "__main__":
    main()
