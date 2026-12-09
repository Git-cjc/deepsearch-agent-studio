"""add thread_id column and index to research_tasks

Revision ID: 20261130_0002
Revises: 20260728_0001
Create Date: 2026-11-30
"""

import sqlalchemy as sa

from alembic import op

revision = "20261130_0002"
down_revision = "20260728_0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "research_tasks",
        sa.Column("thread_id", sa.String(length=64), nullable=True),
    )
    op.execute(
        "UPDATE research_tasks SET thread_id = id WHERE thread_id IS NULL"
    )
    with op.batch_alter_table("research_tasks") as batch_op:
        batch_op.alter_column(
            "thread_id",
            existing_type=sa.String(length=64),
            nullable=False,
        )
    op.create_index(
        "idx_research_tasks_thread_created",
        "research_tasks",
        ["thread_id", "created_at"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(
        "idx_research_tasks_thread_created",
        table_name="research_tasks",
    )
    with op.batch_alter_table("research_tasks") as batch_op:
        batch_op.drop_column("thread_id")
