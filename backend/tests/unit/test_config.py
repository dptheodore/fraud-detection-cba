import pytest
from pydantic import SecretStr

from fraud_cba.config import Settings


@pytest.fixture(autouse=True)
def no_environment(monkeypatch):
    for name in ("DATABASE_URL", "POSTGRES_HOST", "POSTGRES_PASSWORD"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setitem(Settings.model_config, "env_file", None)


@pytest.mark.parametrize("password", [None, SecretStr("")])
def test_there_is_no_default_password(password):
    with pytest.raises(RuntimeError, match="POSTGRES_PASSWORD"):
        Settings(postgres_password=password).database()


def test_any_character_works_in_a_password_and_it_is_not_shown():
    settings = Settings(postgres_password=SecretStr("p@ss/w:rd%"), postgres_host="db")
    url = settings.database()
    assert (url.host, url.password) == ("db", "p@ss/w:rd%")
    assert "p@ss" not in repr(settings) + repr(url) + str(url)


def test_a_full_url_wins():
    settings = Settings(
        database_url=SecretStr("postgresql+psycopg://a:b@c/d"), postgres_password=SecretStr("x")
    )
    assert settings.database().database == "d"
