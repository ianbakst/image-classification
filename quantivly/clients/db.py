from typing import AsyncGenerator

from pydantic import BaseModel, SecretStr

from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel.ext.asyncio.session import AsyncSession


class DBSettings(BaseModel):
    username: str
    password: SecretStr
    db_name: str
    host: str
    port: int = 5432

    @property
    def connection_url(self):
         return f"postgresql+asyncpg://{self.username}:{self.password.get_secret_value()}@{self.host}:{self.port}/{self.db_name}"


engine = create_async_engine("postgresql+asyncpg://quantivly:quantivly@postgres:5432/quantivly")

async def db_session() -> AsyncGenerator[AsyncSession]:
     async with (AsyncSession(engine, expire_on_commit=False) as session,
            session.begin(),
        ):
            yield session
