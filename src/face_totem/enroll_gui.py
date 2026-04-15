from __future__ import annotations

import threading
import time

import cv2
import numpy as np
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import ttk, messagebox

from .config import get_settings
from .face_engine import FaceEngine
from .rebuild_embeddings import build_embedding_from_photo_dir
from .repository import get_employee_by_code, update_employee_embedding, upsert_employee


class EnrollApp:
    PREVIEW_W = 620
    PREVIEW_H = 460

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Cadastro Facial — Totem")
        self.root.geometry("980x760")
        self.root.minsize(980, 760)
        self.root.resizable(False, False)
        self.root.configure(bg="#1e1e2e")

        self.settings = get_settings()
        self.engine = FaceEngine(
            self.settings.detector_model_path,
            self.settings.recognizer_model_path,
        )

        self._cap: cv2.VideoCapture | None = None
        self._running = False
        self._capturing = False
        self._embeddings: list[np.ndarray] = []
        self._last_capture = 0.0
        self._capture_interval = 0.8
        self._current_frame: np.ndarray | None = None
        self._frame_lock = threading.Lock()
        self._save_index = 0

        self._build_ui()
        self._start_camera()
        self._update_preview()

    # ─────────────────────────── UI ────────────────────────────

    def _build_ui(self):
        # Título
        hdr = tk.Frame(self.root, bg="#181825", pady=10)
        hdr.pack(fill="x")
        tk.Label(
            hdr, text="  Cadastro Facial de Funcionário",
            font=("Segoe UI", 15, "bold"), fg="#cba6f7", bg="#181825",
        ).pack(side="left")

        body = tk.Frame(self.root, bg="#1e1e2e", padx=16, pady=12)
        body.pack(fill="both", expand=True)

        # ── Formulário esquerdo ──
        left = tk.Frame(body, bg="#1e1e2e", width=290)
        left.pack(side="left", fill="y", padx=(0, 14))
        left.pack_propagate(False)

        self._add_label(left, "Matrícula  *")
        self.var_code = tk.StringVar()
        self._entry(left, self.var_code)

        self._add_label(left, "Nome completo  *")
        self.var_name = tk.StringVar()
        self._entry(left, self.var_name)

        self._add_label(left, "Departamento")
        self.var_dept = tk.StringVar()
        self._entry(left, self.var_dept)

        # Amostras
        self._add_label(left, "Número de amostras")
        row = tk.Frame(left, bg="#1e1e2e")
        row.pack(fill="x", pady=(0, 6))
        self.var_samples = tk.IntVar(value=8)
        ttk.Scale(row, from_=5, to=20, orient="horizontal",
                  variable=self.var_samples,
                  command=self._on_samples_change).pack(side="left", fill="x", expand=True)
        self.lbl_samples_val = tk.Label(row, text="8", width=3,
                                        font=("Segoe UI", 10, "bold"),
                                        fg="#cba6f7", bg="#1e1e2e")
        self.lbl_samples_val.pack(side="left", padx=4)

        # Separador
        ttk.Separator(left, orient="horizontal").pack(fill="x", pady=10)

        # Progresso
        self._add_label(left, "Progresso da captura")
        self.progress_var = tk.DoubleVar(value=0)
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("green.Horizontal.TProgressbar",
                        troughcolor="#313244", background="#a6e3a1",
                        bordercolor="#313244", lightcolor="#a6e3a1",
                        darkcolor="#a6e3a1")
        self.progressbar = ttk.Progressbar(
            left, variable=self.progress_var, maximum=100,
            style="green.Horizontal.TProgressbar")
        self.progressbar.pack(fill="x", ipady=3)
        self.lbl_progress = tk.Label(
            left, text="0 / 8 capturas",
            font=("Segoe UI", 9), fg="#a6adc8", bg="#1e1e2e")
        self.lbl_progress.pack(anchor="w", pady=(2, 0))

        # Status
        self.lbl_status = tk.Label(
            left, text="Preencha os dados e clique em Iniciar.",
            font=("Segoe UI", 9, "italic"), fg="#89b4fa", bg="#1e1e2e",
            wraplength=270, justify="left")
        self.lbl_status.pack(anchor="w", pady=(10, 0))

        self.lbl_embedding = tk.Label(
            left,
            text="Embedding no banco: aguardando cadastro.",
            font=("Segoe UI", 9, "bold"), fg="#a6adc8", bg="#1e1e2e",
            wraplength=270, justify="left")
        self.lbl_embedding.pack(anchor="w", pady=(8, 0))

        self.btn_reprocess = tk.Button(
            left, text="⟳   Reprocessar Embedding",
            font=("Segoe UI", 9),
            bg="#45475a", fg="#cba6f7", relief="flat",
            activebackground="#585b70", cursor="hand2",
            command=self._on_reprocess, pady=5)
        self.btn_reprocess.pack(fill="x", pady=(6, 0))

        # Botões de ação
        tk.Frame(left, bg="#1e1e2e").pack(fill="y", expand=True)
        self.btn_start = tk.Button(
            left, text="▶   Iniciar Cadastro",
            font=("Segoe UI", 11, "bold"),
            bg="#a6e3a1", fg="#1e1e2e", relief="flat",
            activebackground="#94d9a0", cursor="hand2",
            command=self._on_start, pady=8)
        self.btn_start.pack(fill="x", pady=(0, 6))

        self.btn_reset = tk.Button(
            left, text="↺   Novo Cadastro",
            font=("Segoe UI", 10),
            bg="#313244", fg="#cdd6f4", relief="flat",
            activebackground="#45475a", cursor="hand2",
            command=self._reset, pady=6, state="disabled")
        self.btn_reset.pack(fill="x")

        # ── Preview direito ──
        right = tk.Frame(body, bg="#181825", bd=0)
        right.pack(side="left", fill="both", expand=True)

        self.canvas = tk.Canvas(
            right, width=self.PREVIEW_W, height=self.PREVIEW_H,
            bg="#11111b", highlightthickness=1,
            highlightbackground="#313244")
        self.canvas.pack(padx=6, pady=6)

        tk.Label(right,
                 text="Posicione o rosto no centro  •  aguarde as capturas automáticas",
                 font=("Segoe UI", 8), fg="#585b70", bg="#181825",
                 ).pack(pady=(0, 6))

        # Rodapé
        ftr = tk.Frame(self.root, bg="#181825", pady=5)
        ftr.pack(fill="x")
        tk.Label(ftr, text="ESC — fechar",
                 font=("Segoe UI", 8), fg="#585b70", bg="#181825").pack()

        self.root.bind("<Escape>", lambda _e: self._on_close())
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _add_label(self, parent, text: str):
        tk.Label(parent, text=text, font=("Segoe UI", 9),
                 fg="#a6adc8", bg="#1e1e2e").pack(anchor="w", pady=(8, 1))

    def _entry(self, parent, var: tk.StringVar):
        e = ttk.Entry(parent, textvariable=var, font=("Segoe UI", 11))
        e.pack(fill="x", ipady=4)
        return e

    # ─────────────────────────── Câmera ────────────────────────

    def _start_camera(self):
        self._running = True
        threading.Thread(target=self._camera_loop, daemon=True).start()

    def _camera_loop(self):
        cap = cv2.VideoCapture(self.settings.camera_index)
        self._cap = cap
        while self._running:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.03)
                continue

            frame = cv2.flip(frame, 1)
            faces = self.engine.detect(frame)
            now = time.monotonic()
            total = int(self.var_samples.get())

            if self._capturing and len(self._embeddings) < total:
                if len(faces) > 0 and (now - self._last_capture) >= self._capture_interval:
                    face = faces[0]
                    emb = self.engine.embedding(frame, face)
                    self._embeddings.append(emb)
                    self._last_capture = now
                    # Salva foto em disco
                    code = self.var_code.get().strip()
                    if code:
                        save_dir = self.settings.faces_dir / code
                        save_dir.mkdir(parents=True, exist_ok=True)
                        self._save_index += 1
                        cv2.imwrite(
                            str(save_dir / f"capture_{self._save_index:02d}.jpg"),
                            frame)
                    self.root.after(0, self._update_progress)
                    if len(self._embeddings) >= total:
                        self.root.after(0, self._finish_capture)

            # Overlay
            display = frame.copy()
            fh, fw = display.shape[:2]
            cx, cy = fw // 2, fh // 2
            # Guia de posição
            cv2.rectangle(display, (cx - 105, cy - 140), (cx + 105, cy + 140),
                          (80, 80, 100), 1)
            if len(faces) > 0:
                for f in faces:
                    x, y, w, h = f[:4].astype(int)
                    color = (100, 255, 100) if self._capturing else (255, 200, 60)
                    cv2.rectangle(display, (x, y), (x + w, y + h), color, 2)
                    if self._capturing:
                        done = len(self._embeddings)
                        cv2.putText(display, f"{done}/{total}",
                                    (x, max(20, y - 8)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            with self._frame_lock:
                self._current_frame = display

            time.sleep(0.03)
        cap.release()

    def _update_preview(self):
        with self._frame_lock:
            frame = self._current_frame
        if frame is not None:
            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (self.PREVIEW_W, self.PREVIEW_H))
            photo = ImageTk.PhotoImage(Image.fromarray(img))
            self.canvas.create_image(0, 0, anchor="nw", image=photo)
            self.canvas._photo = photo
        if self._running:
            self.root.after(33, self._update_preview)

    # ─────────────────────────── Lógica ────────────────────────

    def _on_samples_change(self, _=None):
        v = int(self.var_samples.get())
        self.lbl_samples_val.config(text=str(v))
        done = len(self._embeddings)
        self.lbl_progress.config(text=f"{done} / {v} capturas")
        self.progress_var.set((done / v * 100) if v else 0)

    def _update_progress(self):
        total = int(self.var_samples.get())
        done = len(self._embeddings)
        self.progress_var.set(done / total * 100)
        self.lbl_progress.config(text=f"{done} / {total} capturas")
        self.lbl_status.config(
            text=f"Capturando… {done} de {total} amostras coletadas.",
            fg="#f9e2af")

    def _on_start(self):
        code = self.var_code.get().strip()
        name = self.var_name.get().strip()
        if not code:
            messagebox.showerror("Campo obrigatório", "Informe a matrícula.")
            return
        if not name:
            messagebox.showerror("Campo obrigatório", "Informe o nome completo.")
            return

        self._embeddings.clear()
        self._save_index = 0
        self._capturing = True
        self._last_capture = 0.0
        self.btn_start.config(state="disabled", text="Capturando…")
        self.lbl_embedding.config(text="Embedding no banco: processando capturas...", fg="#f9e2af")
        self._update_progress()
        self.lbl_status.config(
            text="Posicione o rosto no centro e fique parado.",
            fg="#f9e2af")

    def _finish_capture(self):
        self._capturing = False
        code = self.var_code.get().strip()
        name = self.var_name.get().strip()
        dept = self.var_dept.get().strip() or None

        self.lbl_status.config(text="Salvando no banco de dados…", fg="#89b4fa")
        self.root.update()

        try:
            avg_emb = np.mean(np.stack(self._embeddings, axis=0), axis=0)
            avg_emb = avg_emb / np.linalg.norm(avg_emb)
            eid = upsert_employee(
                employee_code=code,
                full_name=name,
                department=dept,
                photo_dir=str(self.settings.faces_dir / code),
                embedding=avg_emb,
            )
            self.progress_var.set(100)
            self.lbl_status.config(
                text=f"✔  Cadastro concluído! ID={eid}", fg="#a6e3a1")
            self.lbl_embedding.config(
                text="Embedding no banco: salvo com sucesso.",
                fg="#a6e3a1",
            )
            self.btn_reset.config(state="normal")
            messagebox.showinfo(
                "Cadastro concluído",
                f"{name} cadastrado(a) com sucesso!\nMatrícula: {code}\nID no banco: {eid}\nEmbedding salvo no banco.",
            )
        except Exception as exc:
            self.lbl_status.config(text=f"Erro: {exc}", fg="#f38ba8")
            self.lbl_embedding.config(text="Embedding no banco: erro ao salvar.", fg="#f38ba8")
            self.btn_start.config(state="normal", text="▶   Iniciar Cadastro")

    def _reset(self):
        self._embeddings.clear()
        self._capturing = False
        self._save_index = 0
        for var in (self.var_code, self.var_name, self.var_dept):
            var.set("")
        self.var_samples.set(8)
        self.lbl_samples_val.config(text="8")
        self.progress_var.set(0)
        self.lbl_progress.config(text="0 / 8 capturas")
        self.lbl_status.config(
            text="Preencha os dados e clique em Iniciar.", fg="#89b4fa")
        self.lbl_embedding.config(
            text="Embedding no banco: aguardando cadastro.",
            fg="#a6adc8",
        )
        self.btn_start.config(state="normal", text="▶   Iniciar Cadastro")
        self.btn_reset.config(state="disabled")

    def _on_reprocess(self):
        code = self.var_code.get().strip()
        if not code:
            messagebox.showerror("Campo obrigatório", "Informe a matrícula para reprocessar.")
            return

        self.btn_reprocess.config(state="disabled", text="Reprocessando…")
        self.lbl_embedding.config(
            text="Embedding no banco: buscando fotos e recalculando…",
            fg="#f9e2af")
        self.root.update()

        def _run():
            try:
                info = get_employee_by_code(code)
                if info is None:
                    self.root.after(0, lambda: self.lbl_embedding.config(
                        text=f"Embedding no banco: matricula {code} nao encontrada no banco.",
                        fg="#f38ba8"))
                    return

                from pathlib import Path
                photo_dir = Path(info.photo_dir)
                embedding, valid_images, total_files = build_embedding_from_photo_dir(
                    self.engine, photo_dir, min_samples=3
                )

                if embedding is None:
                    msg = (
                        f"Embedding no banco: apenas {valid_images}/{total_files} "
                        f"fotos validas — minimo 3 necessarios."
                    )
                    self.root.after(0, lambda m=msg: self.lbl_embedding.config(
                        text=m, fg="#f38ba8"))
                    return

                update_employee_embedding(info.employee_id, embedding)
                msg = (
                    f"Embedding no banco: reprocessado com {valid_images}/{total_files} "
                    f"fotos. Salvo com sucesso."
                )
                self.root.after(0, lambda m=msg: self.lbl_embedding.config(
                    text=m, fg="#a6e3a1"))
            except Exception as exc:
                err = str(exc)
                self.root.after(0, lambda e=err: self.lbl_embedding.config(
                    text=f"Embedding no banco: erro — {e}", fg="#f38ba8"))
            finally:
                self.root.after(0, lambda: self.btn_reprocess.config(
                    state="normal", text="⟳   Reprocessar Embedding"))

        threading.Thread(target=_run, daemon=True).start()

    def _on_close(self):
        self._running = False
        self.root.after(120, self.root.destroy)


def main():
    root = tk.Tk()
    EnrollApp(root)
    root.mainloop()
