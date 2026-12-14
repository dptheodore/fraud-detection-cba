from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import URL, make_url

REPO_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=REPO_ROOT / ".env", extra="ignore")

    database_url: SecretStr | None = None  # replaces the two below when set
    postgres_host: str = "localhost"
    postgres_password: SecretStr | None = None
    data_dir: Path = REPO_ROOT / "data"
    artifacts_dir: Path = REPO_ROOT / "artifacts"

    def database(self) -> URL:
        """Where the database is. There is no default password, so this fails if none is configured."""
        if self.database_url:
            return make_url(self.database_url.get_secret_value())
        if not self.postgres_password or not self.postgres_password.get_secret_value():
            raise RuntimeError("POSTGRES_PASSWORD is not set: copy .env.example to .env and set a password")
        return URL.create(
            "postgresql+psycopg",
            username="fraud",
            password=self.postgres_password.get_secret_value(),
            host=self.postgres_host,
            port=5432,
            database="fraud",
        )


settings = Settings()
