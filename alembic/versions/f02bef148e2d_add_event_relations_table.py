"""add event_relations table

ARG-340 (상위 ARG-247): 이어진 사건 관계와 그 판정 기록을 담는 표.

- 사건 쌍 하나당 한 행: ``(from_event_id, to_event_id)`` UNIQUE.
- CHECK: 앞 사건과 뒤 사건이 같은 행을 막는다.
- 새 enum ``event_relation_verdict``(Follows, NotFollows). 부정 판정도 같은 표에 남긴다.
- 두 FK 모두 ``ON DELETE CASCADE`` — 사건 행이 지워지면 그 사건이 낀 관계도 지워진다.
  (RESTRICT는 ``tech_events.merged_into_id`` 하나뿐이라는 프로젝트 규칙.)
- ``to_event_id`` 인덱스: 늦은 사건 쪽에서 앞 사건을 찾는 조회용. ``from_event_id`` 쪽
  조회는 UNIQUE 인덱스의 앞 칸이 맡는다.

새 테이블과 새 enum만 만들고 기존 테이블·열은 건드리지 않는다. 그래서 이 리비전을
적용하지 않은 DB에서도 기존 명령은 그대로 돈다. downgrade는 테이블과 enum을 지운다
(저장된 판정은 사라진다).

ARG-333(심층 분석, a7c41e9d2b63) 뒤에 이어 붙인다.

Revision ID: f02bef148e2d
Revises: a7c41e9d2b63
Create Date: 2026-12-21 16:40:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'f02bef148e2d'
down_revision: Union[str, Sequence[str], None] = 'a7c41e9d2b63'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        'event_relations',
        sa.Column('from_event_id', sa.UUID(), nullable=False),
        sa.Column('to_event_id', sa.UUID(), nullable=False),
        sa.Column(
            'verdict',
            sa.Enum('Follows', 'NotFollows', name='event_relation_verdict'),
            nullable=False,
        ),
        sa.Column('reasoning', sa.Text(), nullable=True),
        sa.Column('model', sa.String(length=100), nullable=False),
        sa.Column('prompt_version', sa.String(length=32), nullable=False),
        sa.Column('input_sha', sa.String(length=64), nullable=False),
        sa.Column('id', sa.UUID(), nullable=False),
        sa.Column(
            'created_at', sa.DateTime(timezone=True),
            server_default=sa.text('now()'), nullable=False,
        ),
        sa.Column(
            'updated_at', sa.DateTime(timezone=True),
            server_default=sa.text('now()'), nullable=False,
        ),
        sa.CheckConstraint('from_event_id <> to_event_id', name='ck_event_relations_not_self'),
        sa.ForeignKeyConstraint(['from_event_id'], ['tech_events.id'], ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['to_event_id'], ['tech_events.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('from_event_id', 'to_event_id', name='uq_event_relations_from_to'),
    )
    op.create_index(
        op.f('ix_event_relations_to_event_id'), 'event_relations', ['to_event_id'], unique=False
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index(op.f('ix_event_relations_to_event_id'), table_name='event_relations')
    op.drop_table('event_relations')
    op.execute(sa.text('DROP TYPE IF EXISTS event_relation_verdict'))
