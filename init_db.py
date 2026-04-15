from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parent / "src"))

from face_totem.init_db import create_tables


if __name__ == "__main__":
    create_tables()
    print("Tabelas criadas com sucesso.")
