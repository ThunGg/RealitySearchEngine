from alembic import context

from rse.db.schema import metadata

config = context.config
connection = config.attributes["connection"]
kind = config.attributes["database_kind"]
context.configure(
    connection=connection,
    target_metadata=metadata,
    version_table="alembic_version_" + kind,
    transactional_ddl=True,
)
with context.begin_transaction():
    context.run_migrations()
