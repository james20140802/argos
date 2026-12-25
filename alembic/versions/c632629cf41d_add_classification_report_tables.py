"""add classification report tables

ARG-345 (상위 ARG-317): 더보기 메뉴의 신고가 기억해야 할 것들을 한 번에 담는다.
이후 신고 이슈(ARG-346~351)는 스키마를 더 바꾸지 않는다.

- ``classification_reports``: 신고 기록. 신고 전·후 상태(JSONB)와 되돌린 시각을 담는다.
  대상 FK 셋은 ``ON DELETE SET NULL`` — 대상이 지워져도 기록과 이름은 남긴다
  (2026-12-25 결정, CASCADE 관례의 예외). 되돌리지 않은 사건 섞임 신고는 사건당 하나다.
- ``entity_pair_blocks``: 끊은 비슷한 역할 쌍(NotSimilar)과 다시 붙이지 않을 이름 쌍
  (NotAlias). 순서 없는 쌍이라 작은 id를 앞에 두고 CHECK로 지킨다.
- ``not_technology_pins``: 사람이 "기술 아님"으로 고정한 이름.

새 테이블과 새 enum만 만들고 기존 테이블·열은 건드리지 않는다. 그래서 이 리비전을
적용하지 않은 DB에서도 기존 명령은 그대로 돈다. downgrade는 테이블과 enum을 지운다
(저장된 신고는 사라진다).

ARG-340(이어진 사건 관계, f02bef148e2d) 뒤에 이어 붙인다.

Revision ID: c632629cf41d
Revises: f02bef148e2d
Create Date: 2026-12-25 09:34:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


# revision identifiers, used by Alembic.
revision: str = 'c632629cf41d'
down_revision: Union[str, Sequence[str], None] = 'f02bef148e2d'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def _base_columns() -> list[sa.Column]:
    return [
        sa.Column('id', sa.UUID(), nullable=False),
        sa.Column(
            'created_at', sa.DateTime(timezone=True),
            server_default=sa.text('now()'), nullable=False,
        ),
        sa.Column(
            'updated_at', sa.DateTime(timezone=True),
            server_default=sa.text('now()'), nullable=False,
        ),
    ]


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        'classification_reports',
        sa.Column(
            'kind',
            sa.Enum(
                'WrongBranch', 'NotSimilar', 'NotTechnology', 'WronglyMerged', 'MixedEvent',
                name='classification_report_kind',
            ),
            nullable=False,
        ),
        sa.Column('entity_id', sa.UUID(), nullable=True),
        sa.Column('other_entity_id', sa.UUID(), nullable=True),
        sa.Column('event_id', sa.UUID(), nullable=True),
        sa.Column('target_name', sa.String(length=500), nullable=False),
        sa.Column('other_name', sa.String(length=500), nullable=True),
        sa.Column('before', postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column('after', postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column(
            'reported_at', sa.DateTime(timezone=True),
            server_default=sa.text('now()'), nullable=False,
        ),
        sa.Column('reverted_at', sa.DateTime(timezone=True), nullable=True),
        *_base_columns(),
        sa.CheckConstraint(
            "CASE WHEN kind = 'MixedEvent' "
            "THEN entity_id IS NULL AND other_entity_id IS NULL AND other_name IS NULL "
            "ELSE event_id IS NULL END",
            name='ck_classification_reports_target',
        ),
        sa.ForeignKeyConstraint(['entity_id'], ['entities.id'], ondelete='SET NULL'),
        sa.ForeignKeyConstraint(['other_entity_id'], ['entities.id'], ondelete='SET NULL'),
        sa.ForeignKeyConstraint(['event_id'], ['tech_events.id'], ondelete='SET NULL'),
        sa.PrimaryKeyConstraint('id'),
    )
    for column in ('entity_id', 'other_entity_id', 'event_id'):
        op.create_index(
            op.f(f'ix_classification_reports_{column}'),
            'classification_reports', [column], unique=False,
        )
    op.create_index(
        'uq_classification_reports_open_mixed_event',
        'classification_reports', ['event_id'], unique=True,
        postgresql_where=sa.text("kind = 'MixedEvent' AND reverted_at IS NULL"),
    )

    op.create_table(
        'entity_pair_blocks',
        sa.Column(
            'kind',
            sa.Enum('NotSimilar', 'NotAlias', name='entity_pair_block_kind'),
            nullable=False,
        ),
        sa.Column('low_entity_id', sa.UUID(), nullable=False),
        sa.Column('high_entity_id', sa.UUID(), nullable=False),
        *_base_columns(),
        sa.CheckConstraint(
            'low_entity_id < high_entity_id', name='ck_entity_pair_blocks_ordered'
        ),
        sa.ForeignKeyConstraint(['low_entity_id'], ['entities.id'], ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['high_entity_id'], ['entities.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint(
            'low_entity_id', 'high_entity_id', 'kind', name='uq_entity_pair_blocks_pair_kind'
        ),
    )
    op.create_index(
        op.f('ix_entity_pair_blocks_high_entity_id'),
        'entity_pair_blocks', ['high_entity_id'], unique=False,
    )

    op.create_table(
        'not_technology_pins',
        sa.Column('entity_id', sa.UUID(), nullable=False),
        *_base_columns(),
        sa.ForeignKeyConstraint(['entity_id'], ['entities.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('entity_id'),
    )


def downgrade() -> None:
    """Downgrade schema."""
    # 인덱스는 표와 함께 지워진다.
    op.drop_table('not_technology_pins')
    op.drop_table('entity_pair_blocks')
    op.drop_table('classification_reports')
    op.execute(sa.text('DROP TYPE IF EXISTS entity_pair_block_kind'))
    op.execute(sa.text('DROP TYPE IF EXISTS classification_report_kind'))
