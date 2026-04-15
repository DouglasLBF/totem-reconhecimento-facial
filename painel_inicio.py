from __future__ import annotations

import subprocess
import sys
from pathlib import Path
import tkinter as tk
from tkinter import messagebox


if getattr(sys, "frozen", False):
    ROOT_DIR = Path(sys.executable).resolve().parent
else:
    ROOT_DIR = Path(__file__).resolve().parent


class StartPanel:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Painel de Inicio - Totem Facial")
        self.root.geometry("520x320")
        self.root.minsize(520, 320)
        self.root.resizable(False, False)
        self.root.configure(bg="#1f2430")

        self._build_ui()

    def _build_ui(self) -> None:
        header = tk.Frame(self.root, bg="#161a22", pady=16)
        header.pack(fill="x")

        tk.Label(
            header,
            text="Totem Facial - Painel de Inicio",
            font=("Segoe UI", 16, "bold"),
            fg="#d9e0ee",
            bg="#161a22",
        ).pack()

        body = tk.Frame(self.root, bg="#1f2430", padx=22, pady=20)
        body.pack(fill="both", expand=True)

        tk.Label(
            body,
            text="Escolha qual modulo deseja abrir:",
            font=("Segoe UI", 11),
            fg="#c0caf5",
            bg="#1f2430",
        ).pack(anchor="w", pady=(0, 14))

        self.btn_totem = tk.Button(
            body,
            text="Iniciar Totem",
            font=("Segoe UI", 12, "bold"),
            bg="#a6e3a1",
            fg="#1f2430",
            activebackground="#94d9a0",
            relief="flat",
            cursor="hand2",
            pady=10,
            command=lambda: self._start_target(
                source_script="run_totem.py",
                frozen_relative_exe=Path("..") / "TotemFacial" / "TotemFacial.exe",
                display_name="Totem",
            ),
        )
        self.btn_totem.pack(fill="x", pady=(0, 10))

        self.btn_cadastro = tk.Button(
            body,
            text="Iniciar Cadastro",
            font=("Segoe UI", 12, "bold"),
            bg="#89b4fa",
            fg="#1f2430",
            activebackground="#74a8f7",
            relief="flat",
            cursor="hand2",
            pady=10,
            command=lambda: self._start_target(
                source_script="cadastro.py",
                frozen_relative_exe=Path("..") / "CadastroFacial" / "CadastroFacial.exe",
                display_name="Cadastro",
            ),
        )
        self.btn_cadastro.pack(fill="x", pady=(0, 10))

        self.btn_sair = tk.Button(
            body,
            text="Sair",
            font=("Segoe UI", 10),
            bg="#313244",
            fg="#cdd6f4",
            activebackground="#45475a",
            relief="flat",
            cursor="hand2",
            pady=8,
            command=self.root.destroy,
        )
        self.btn_sair.pack(fill="x")

        self.lbl_status = tk.Label(
            body,
            text="Status: aguardando comando.",
            font=("Segoe UI", 9),
            fg="#a6adc8",
            bg="#1f2430",
        )
        self.lbl_status.pack(anchor="w", pady=(16, 0))

    def _start_target(self, source_script: str, frozen_relative_exe: Path, display_name: str) -> None:
        if getattr(sys, "frozen", False):
            exe_path = (ROOT_DIR / frozen_relative_exe).resolve()
            if not exe_path.exists():
                messagebox.showerror("Arquivo nao encontrado", f"Nao encontrei: {exe_path}")
                return
            cmd = [str(exe_path)]
            run_cwd = str(exe_path.parent)
        else:
            script_path = ROOT_DIR / source_script
            if not script_path.exists():
                messagebox.showerror("Arquivo nao encontrado", f"Nao encontrei: {source_script}")
                return

            py_exec = ROOT_DIR / ".venv" / "Scripts" / "python.exe"
            if py_exec.exists():
                cmd = [str(py_exec), str(script_path)]
            else:
                cmd = [sys.executable, str(script_path)]
            run_cwd = str(ROOT_DIR)

        try:
            subprocess.Popen(cmd, cwd=run_cwd)
            self.lbl_status.config(text=f"Status: {display_name} iniciado com sucesso.")
        except Exception as exc:
            messagebox.showerror("Falha ao iniciar", f"Erro ao iniciar {display_name}: {exc}")


def main() -> None:
    root = tk.Tk()
    StartPanel(root)
    root.mainloop()


if __name__ == "__main__":
    main()
