from alembic import context

from fraud_cba.config import settings
from fraud_cba.db import make_engine, metadata

# Tests pass their own database; everything else uses the configured one.
url = context.config.get_main_option("sqlalchemy.url") or settings.database_url

with make_engine(url).connect() as connection:
    context.configure(connection=connection, target_metadata=metadata)
    with context.begin_transaction():
        context.run_migrations()
