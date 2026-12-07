"""Engine and sessions: one engine per process, short transactions."""

from functools import lru_cache

from sqlalchemy import URL, Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from risque_fournisseur.config import Settings, get_settings


def get_url(settings: Settings | None = None) -> URL:
    """Build the PostgreSQL URL from settings; the password must come from .env."""
    settings = settings or get_settings()
    password = settings.db_password.get_secret_value()
    if not password:
        raise ValueError("RF_DB_PASSWORD is empty: copy .env.example to .env and set it")
    return URL.create(
        drivername="postgresql+psycopg",
        username=settings.db_user,
        password=password,
        host=settings.db_host,
        port=settings.db_port,
        database=settings.db_name,
    )


def get_engine(settings: Settings | None = None) -> Engine:
    """Create an engine; ``pool_pre_ping`` drops stale connections after a restart."""
    return create_engine(get_url(settings), pool_pre_ping=True)


@lru_cache
def get_session_factory() -> sessionmaker[Session]:
    """The process-wide session factory, bound to a single engine."""
    return sessionmaker(bind=get_engine(), expire_on_commit=False)
