from __future__ import annotations

from pathlib import Path

import requests

from .config import get_settings


def download_file(url: str, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        print(f"Já existe: {output_path}")
        return
    print(f"Baixando {url} -> {output_path}")
    with requests.get(url, stream=True, timeout=120) as response:
        response.raise_for_status()
        with output_path.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)


def main() -> None:
    settings = get_settings()
    # opencv_zoo usa Git LFS; usar media.githubusercontent.com para obter o
    # binário real (não o ponteiro LFS de ~130 bytes).
    detector_url = (
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
        "face_detection_yunet/face_detection_yunet_2023mar.onnx"
    )
    recognizer_url = (
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
        "face_recognition_sface/face_recognition_sface_2021dec.onnx"
    )

    download_file(detector_url, settings.detector_model_path)
    download_file(recognizer_url, settings.recognizer_model_path)
    print("Modelos baixados com sucesso.")


if __name__ == "__main__":
    main()
