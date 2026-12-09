"""Deleting a team against a real Postgres (TREE_EDITOR_DB=1, as `test_live_sync.py`)."""

import uuid

import pytest
import pytest_asyncio
from sqlalchemy import select

from tests.test_live_sync import db


@pytest_asyncio.fixture
async def engine():
    from dsp_decikit.db.session import engine

    await engine.dispose()
    yield engine
    await engine.dispose()


@db
@pytest.mark.asyncio
async def test_deleting_a_team_removes_its_memberships_and_shares(engine, monkeypatch):
    from dsp_decikit.api.v1.teams import teams
    from dsp_decikit.auth.db_service import get_user_teams
    from dsp_decikit.auth.models import SessionInfo
    from dsp_decikit.db.models import Project, ProjectShare, ProjectType, ShareType, Team, TeamMembership, User
    from dsp_decikit.db.models.projects import AccessMode
    from dsp_decikit.db.session import db_session

    async def superadmin(_):
        return True

    monkeypatch.setattr(teams, "is_superadmin", superadmin)
    async with db_session() as session:
        user = User(email=f"{uuid.uuid4().hex[:10]}@example.com")
        session.add(user)
        await session.flush()
        team = Team(name=uuid.uuid4().hex, created_by=user.id)
        project = Project(name="p", project_type=ProjectType.FLAT_RULE, project_data={"rules": []}, created_by=user.id)
        session.add_all([team, project])
        await session.flush()
        session.add_all([TeamMembership(user_id=user.id, team_id=team.id),
                         ProjectShare(project_id=project.id, share_type=ShareType.TEAM, team_id=team.id,
                                      access_mode=AccessMode.READ, created_by=user.id)])
        await session.commit()
        user_id, team_id, project_id = user.id, team.id, project.id

    await teams.delete_team(team_id, SessionInfo(user_id=user_id))

    assert await get_user_teams(user_id) == []
    async with db_session() as session:
        assert (await session.execute(select(TeamMembership).where(TeamMembership.user_id == user_id))).first() is None
        assert (await session.execute(select(ProjectShare).where(ProjectShare.project_id == project_id))).first() is None
