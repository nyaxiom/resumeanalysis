"""Local generation snapshots and immutable employer events."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0002_outcomes"
down_revision = "0001_ml_preferences"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "ml_training_runs",
        sa.Column("run_id", sa.String(36), primary_key=True),
        sa.Column("payload", JSONB, nullable=False),
    )

    op.create_table(
        "ml_generations",
        sa.Column("generation_id", sa.String(36), primary_key=True),
        sa.Column("user_id", sa.String(200), nullable=False),
        sa.Column("created", sa.DateTime(timezone=True), nullable=False),
        sa.Column("payload", JSONB, nullable=False),
    )
    op.create_table(
        "ml_application_bindings",
        sa.Column("user_id", sa.String(200), primary_key=True),
        sa.Column("application_id", sa.String(200), primary_key=True),
        sa.Column(
            "generation_id",
            sa.String(36),
            sa.ForeignKey("ml_generations.generation_id"),
            unique=True,
            nullable=False,
        ),
    )
    op.create_table(
        "ml_application_events",
        sa.Column("event_id", sa.String(200), primary_key=True),
        sa.Column(
            "generation_id",
            sa.String(36),
            sa.ForeignKey("ml_generations.generation_id"),
            nullable=False,
        ),
        sa.Column("payload", JSONB, nullable=False),
    )
    op.create_index(
        "ix_ml_application_events_generation_id", "ml_application_events", ["generation_id"]
    )


def downgrade():
    op.drop_table("ml_training_runs")
    op.drop_table("ml_application_events")
    op.drop_table("ml_application_bindings")
    op.drop_table("ml_generations")
