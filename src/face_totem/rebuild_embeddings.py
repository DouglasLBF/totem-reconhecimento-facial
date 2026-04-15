from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from sqlalchemy import select

from .config import get_settings
from .database import get_session
from .face_engine import FaceEngine
from .models import Employee
from .repository import update_employee_embedding


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Recalcula embeddings dos funcionarios a partir das fotos ja salvas."
    )
    parser.add_argument(
        "--employee-code",
        default=None,
        help="Reprocessa apenas a matricula informada.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recalcula mesmo para funcionarios que ja tenham embedding salvo.",
    )
    parser.add_argument(
        "--min-samples",
        type=int,
        default=3,
        help="Quantidade minima de fotos validas para salvar o embedding.",
    )
    return parser.parse_args()


def normalize_embedding(embedding: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(embedding)
    if norm == 0:
        return embedding
    return embedding / norm


def image_files(photo_dir: Path) -> list[Path]:
    patterns = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp")
    files: list[Path] = []
    for pattern in patterns:
        files.extend(sorted(photo_dir.glob(pattern)))
    return files


def build_embedding_from_photo_dir(
    engine: FaceEngine,
    photo_dir: Path,
    min_samples: int,
) -> tuple[np.ndarray | None, int, int]:
    embeddings: list[np.ndarray] = []
    valid_images = 0
    files = image_files(photo_dir)

    for image_path in files:
        frame = cv2.imread(str(image_path))
        if frame is None:
            continue

        faces = engine.detect(frame)
        if len(faces) == 0:
            continue

        embeddings.append(engine.embedding(frame, faces[0]))
        valid_images += 1

    if valid_images < min_samples or not embeddings:
        return None, valid_images, len(files)

    average_embedding = np.mean(np.stack(embeddings, axis=0), axis=0)
    return normalize_embedding(average_embedding.astype(np.float32)), valid_images, len(files)


def main() -> None:
    args = parse_args()
    settings = get_settings()
    engine = FaceEngine(settings.detector_model_path, settings.recognizer_model_path)

    with get_session() as session:
        stmt = select(Employee).order_by(Employee.id.asc())
        if args.employee_code:
            stmt = stmt.where(Employee.employee_code == args.employee_code)
        employees = session.execute(stmt).scalars().all()

    if not employees:
        print("Nenhum funcionario encontrado para reprocessar.")
        return

    processed = 0
    updated = 0
    skipped = 0
    failed = 0

    for employee in employees:
        if employee.embedding and not args.force:
            skipped += 1
            print(f"[IGNORADO] {employee.employee_code} - ja possui embedding salvo.")
            continue

        photo_dir = Path(employee.photo_dir)
        if not photo_dir.exists() or not photo_dir.is_dir():
            failed += 1
            print(f"[ERRO] {employee.employee_code} - pasta de fotos nao encontrada: {photo_dir}")
            continue

        embedding, valid_images, total_files = build_embedding_from_photo_dir(
            engine,
            photo_dir,
            args.min_samples,
        )
        processed += 1

        if embedding is None:
            failed += 1
            print(
                f"[ERRO] {employee.employee_code} - apenas {valid_images}/{total_files} fotos validas para gerar embedding."
            )
            continue

        update_employee_embedding(employee.id, embedding)
        updated += 1
        print(
            f"[OK] {employee.employee_code} - embedding salvo com {valid_images}/{total_files} fotos validas."
        )

    print("Resumo do recálculo:")
    print(f"  Funcionarios analisados: {len(employees)}")
    print(f"  Reprocessados: {processed}")
    print(f"  Atualizados: {updated}")
    print(f"  Ignorados: {skipped}")
    print(f"  Falhas: {failed}")


if __name__ == "__main__":
    main()