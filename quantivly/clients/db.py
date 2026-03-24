from typing import AsyncGenerator

from pydantic import BaseModel, SecretStr

from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel.ext.asyncio.session import AsyncSession


class DBSettings(BaseModel):
    """Connection settings for the PostgreSQL database.

    Attributes:
        username: Database login username.
        password: Database login password, stored as a Pydantic ``SecretStr``
            to prevent accidental logging.
        db_name: Name of the target database.
        host: Hostname or IP address of the database server.
        port: TCP port the database listens on; defaults to ``5432``.
    """

    username: str
    password: SecretStr
    db_name: str
    host: str
    port: int = 5432

    @property
    def connection_url(self):
        """Build an asyncpg SQLAlchemy connection URL from the stored settings.

        Returns:
            A connection string of the form
            ``postgresql+asyncpg://<user>:<password>@<host>:<port>/<db>``.
        """
        return f"postgresql+asyncpg://{self.username}:{self.password.get_secret_value()}@{self.host}:{self.port}/{self.db_name}"


engine = create_async_engine("postgresql+asyncpg://quantivly:quantivly@postgres:5432/quantivly")

async def db_session() -> AsyncGenerator[AsyncSession]:
    """FastAPI dependency that yields a transactional async database session.

    Opens a new :class:`sqlmodel.ext.asyncio.session.AsyncSession`, begins a
    transaction, yields the session to the request handler, and automatically
    commits or rolls back on exit.

    Yields:
        An :class:`AsyncSession` with an active transaction.
    """
    async with (AsyncSession(engine, expire_on_commit=False) as session,
           session.begin(),
       ):
           yield session
