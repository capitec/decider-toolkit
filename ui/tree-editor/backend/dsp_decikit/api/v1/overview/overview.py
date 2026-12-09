import typing as t
from datetime import datetime, timedelta, timezone
from fastapi import Depends
from pydantic import BaseModel, ConfigDict
from sqlalchemy import select, func, true

from dsp_decikit.db.session import db_session
from dsp_decikit.db.models.projects import Project, ProjectShare
from dsp_decikit.db.models.users import Team
from dsp_decikit.dataset_stores import DatasetStoreManager
from dsp_decikit.dataset_stores.core import DatasetStoreInfo
from dsp_decikit.auth.authorization import (
    get_current_user_session,
    get_user_teams,
    is_superadmin,
)
from dsp_decikit.auth.models import SessionInfo
from dsp_decikit.services.folder_permissions import (
    get_effective_project_permissions,
    get_shared_folder_modes,
)
from dsp_decikit.api.v1.dataset_stores.dataset_stores import get_dataset_store_manager
from dsp_decikit.api.v1.project.project import ProjectResponse
from .routes import router


class ActivitySummary(BaseModel):
    """Activity summary for different time periods"""

    today: int
    this_week: int
    this_month: int


class OverviewResponse(BaseModel):
    """Overview dashboard response with statistics and recent activity"""

    model_config = ConfigDict(from_attributes=True)

    # Stats
    total_projects: int
    total_dataset_stores: int
    recent_activity_count: int  # Projects updated in last 7 days

    # Recent projects (last 5, sorted by updated_at)
    recent_projects: t.List[ProjectResponse]

    # Available dataset_stores
    dataset_stores: t.List[DatasetStoreInfo]

    # Activity timeline
    activity_summary: ActivitySummary


@router.get("", response_model=OverviewResponse)
async def get_overview(
    current_user: SessionInfo = Depends(get_current_user_session),
    manager: DatasetStoreManager = Depends(get_dataset_store_manager),
) -> OverviewResponse:
    """Get dashboard overview with statistics and recent activity"""

    async with db_session() as session:
        # Calculate time boundaries
        now = datetime.now(timezone.utc)
        today_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
        week_start = now - timedelta(days=7)
        month_start = now - timedelta(days=30)

        # Same visibility rule as the project list: owned, shared with the user, or shared with their teams
        if await is_superadmin(current_user):
            visible = true()
        else:
            user_teams = await get_user_teams(current_user)
            shared_ids = select(ProjectShare.project_id).where(
                ProjectShare.user_id == current_user.user_id
            )
            team_shared_ids = (
                select(ProjectShare.project_id)
                .join(Team, ProjectShare.team_id == Team.id)
                .where(Team.name.in_(user_teams))
            )
            folder_modes = await get_shared_folder_modes(session, current_user.user_id)
            visible = (
                (Project.created_by == current_user.user_id)
                | Project.id.in_(shared_ids)
                | Project.id.in_(team_shared_ids)
                | Project.folder_id.in_(list(folder_modes))
            )

        # Get total project count
        total_count_query = select(func.count(Project.id)).where(visible)
        total_result = await session.execute(total_count_query)
        total_projects = total_result.scalar() or 0

        # Get activity counts for different time periods
        today_count_query = select(func.count(Project.id)).where(
            visible, Project.updated_at >= today_start
        )
        today_result = await session.execute(today_count_query)
        today_count = today_result.scalar() or 0

        week_count_query = select(func.count(Project.id)).where(
            visible, Project.updated_at >= week_start
        )
        week_result = await session.execute(week_count_query)
        week_count = week_result.scalar() or 0

        month_count_query = select(func.count(Project.id)).where(
            visible, Project.updated_at >= month_start
        )
        month_result = await session.execute(month_count_query)
        month_count = month_result.scalar() or 0

        recent_query = select(Project).where(visible).order_by(Project.updated_at.desc()).limit(5)
        recent_projects = (await session.execute(recent_query)).scalars().all()
        recent_project_responses = []
        for project in recent_projects:
            is_owner, access_mode, _ = await get_effective_project_permissions(
                session, project.id, current_user
            )
            recent_project_responses.append(
                ProjectResponse(**project.__dict__, is_owner=is_owner, access_mode=access_mode)
            )

    # Get dataset_store information
    dataset_store_list = manager.list_dataset_stores()

    return OverviewResponse(
        total_projects=total_projects,
        total_dataset_stores=len(dataset_store_list.dataset_stores),
        recent_activity_count=week_count,  # Projects updated in last 7 days
        recent_projects=recent_project_responses,
        dataset_stores=dataset_store_list.dataset_stores,
        activity_summary=ActivitySummary(
            today=today_count,
            this_week=week_count,
            this_month=month_count,
        ),
    )
