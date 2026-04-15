from __future__ import annotations

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import Session, declarative_base, sessionmaker

from .config import get_settings


Base = declarative_base()

settings = get_settings()
engine = create_engine(settings.database_url, future=True, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)


def create_tables() -> None:
    from . import models

    Base.metadata.create_all(bind=engine)

    inspector = inspect(engine)
    if "employees" not in inspector.get_table_names():
        return

    employee_columns = {column["name"] for column in inspector.get_columns("employees")}
    if "embedding" not in employee_columns:
        with engine.begin() as connection:
            connection.execute(text("ALTER TABLE employees ADD COLUMN embedding BYTEA"))


def get_session() -> Session:
    return SessionLocal()
