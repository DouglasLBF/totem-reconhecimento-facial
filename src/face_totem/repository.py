from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
from sqlalchemy import select

from .database import get_session
from .models import Employee, PassageEvent


@dataclass
class KnownFace:
    employee_id: int
    employee_code: str
    full_name: str
    embedding: np.ndarray


@dataclass
class EmployeeInfo:
    employee_id: int
    employee_code: str
    full_name: str
    photo_dir: str
    has_embedding: bool


@dataclass
class RegistrationDecision:
    allowed: bool
    message: str
    remaining_seconds: int = 0


def embedding_to_bytes(embedding: np.ndarray) -> bytes:
    return embedding.astype(np.float32).tobytes()


def embedding_from_bytes(payload: bytes) -> np.ndarray:
    return np.frombuffer(payload, dtype=np.float32)


def upsert_employee(
    employee_code: str,
    full_name: str,
    department: str | None,
    photo_dir: str,
    embedding: np.ndarray,
) -> int:
    with get_session() as session:
        stmt = select(Employee).where(Employee.employee_code == employee_code)
        found = session.execute(stmt).scalar_one_or_none()
        if found is None:
            found = Employee(
                employee_code=employee_code,
                full_name=full_name,
                department=department,
                photo_dir=photo_dir,
                embedding=embedding_to_bytes(embedding),
            )
            session.add(found)
        else:
            found.full_name = full_name
            found.department = department
            found.photo_dir = photo_dir
            found.embedding = embedding_to_bytes(embedding)
        session.commit()
        session.refresh(found)
        return found.id


def update_employee_embedding(employee_id: int, embedding: np.ndarray) -> None:
    with get_session() as session:
        found = session.get(Employee, employee_id)
        if found is None:
            raise ValueError(f"Funcionario ID={employee_id} nao encontrado.")
        found.embedding = embedding_to_bytes(embedding)
        session.commit()


def get_employee_by_code(employee_code: str) -> EmployeeInfo | None:
    with get_session() as session:
        stmt = select(Employee).where(Employee.employee_code == employee_code)
        row = session.execute(stmt).scalar_one_or_none()
        if row is None:
            return None
        return EmployeeInfo(
            employee_id=row.id,
            employee_code=row.employee_code,
            full_name=row.full_name,
            photo_dir=row.photo_dir,
            has_embedding=bool(row.embedding),
        )


def load_known_faces() -> list[KnownFace]:
    with get_session() as session:
        rows = session.execute(select(Employee)).scalars().all()
        return [
            KnownFace(
                employee_id=row.id,
                employee_code=row.employee_code,
                full_name=row.full_name,
                embedding=embedding_from_bytes(row.embedding),
            )
            for row in rows
            if row.embedding
        ]


def register_passage(
    employee_id: int | None,
    recognized_name: str | None,
    similarity: float | None,
    source: str = "totem-1",
) -> None:
    with get_session() as session:
        event = PassageEvent(
            employee_id=employee_id,
            recognized_name=recognized_name,
            similarity=similarity,
            source=source,
            created_at=datetime.now(),  # horario local, consistente com as consultas
        )
        session.add(event)
        session.commit()


def _to_naive(dt: datetime) -> datetime:
    """Remove tzinfo de um datetime retornado pelo banco (converte para local naive)."""
    if dt.tzinfo is not None:
        return dt.astimezone().replace(tzinfo=None)
    return dt


def get_employee_events_for_today(employee_id: int) -> list[PassageEvent]:
    now = datetime.now()
    start_day = datetime(now.year, now.month, now.day, 0, 0, 0)
    end_day = start_day + timedelta(days=1)

    with get_session() as session:
        stmt = (
            select(PassageEvent)
            .where(PassageEvent.employee_id == employee_id)
            .where(PassageEvent.created_at >= start_day)
            .where(PassageEvent.created_at < end_day)
            .order_by(PassageEvent.created_at.asc())
        )
        return session.execute(stmt).scalars().all()


def can_register_employee_event(
    employee_id: int,
    min_hours_between_events: float,
    max_events_per_day: int,
) -> RegistrationDecision:
    events = get_employee_events_for_today(employee_id)
    now = datetime.now()

    if len(events) == 0:
        return RegistrationDecision(True, f"Entrada registrada as {now.strftime('%H:%M:%S')}.")

    if len(events) >= max_events_per_day:
        return RegistrationDecision(False, "Usuario ja registrou entrada e saida hoje.")

    first_event = _to_naive(events[0].created_at)
    required_at = first_event + timedelta(hours=min_hours_between_events)

    if now < required_at:
        remaining = int((required_at - now).total_seconds())
        return RegistrationDecision(
            False,
            "Usuario nao pode registrar evento por que ainda nao cumpriu os horarios.",
            remaining_seconds=max(0, remaining),
        )

    return RegistrationDecision(True, f"Saida registrada as {now.strftime('%H:%M:%S')}.")
