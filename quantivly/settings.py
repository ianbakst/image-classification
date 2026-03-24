from pydantic_settings import BaseSettings, SettingsConfigDict

from quantivly.clients.db import DBSettings
from quantivly.clients.s3 import S3Settings

class QuantivlySettings(BaseSettings):
    aws: S3Settings
    db: DBSettings
    redis_url: str

    model_config = SettingsConfigDict(env_nested_delimiter="__", env_file=".env")


settings = QuantivlySettings()
