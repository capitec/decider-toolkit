import uuid

import pytest
from fastapi.testclient import TestClient

from dsp_decikit.api.v1.dataset_stores.dataset_stores import get_dataset_store_manager
from dsp_decikit.asgi import app
from dsp_decikit.auth.authorization import get_current_user_session
from dsp_decikit.auth.models import SessionInfo
from dsp_decikit.dataset_stores.core import DatasetStoreError

SECRET = "postgresql://admin:hunter2@db.internal:5432"


class FailingSource:
    def __init__(self, error):
        self.error = error

    async def preview_sql_query(self, **_):
        raise self.error

    async def upload_file(self, **_):
        raise self.error


class FailingManager:
    def __init__(self, error):
        self.error = error

    def check(self, *_, **__):
        pass

    check_sql = check

    def get_dataset_store(self, _name):
        return FailingSource(self.error)

    async def get_dataset_store_tables(self, *_, **__):
        raise self.error

    async def preview_table_data(self, *_, **__):
        raise self.error


@pytest.fixture
def client_with():
    def make(error):
        app.dependency_overrides[get_current_user_session] = lambda: SessionInfo(user_id=uuid.uuid4())
        app.dependency_overrides[get_dataset_store_manager] = lambda: FailingManager(error)
        return TestClient(app)
    yield make
    app.dependency_overrides.clear()


def test_an_unexpected_error_listing_tables_is_not_sent_to_the_browser(client_with):
    response = client_with(RuntimeError(SECRET)).get("/api/v1/dataset-stores/pg/tables")
    assert response.status_code == 500
    assert "hunter2" not in response.text and "Failed to list tables" in response.text


def test_a_dataset_store_error_keeps_its_message_for_the_user(client_with):
    response = client_with(DatasetStoreError("SQL query execution failed: no column amount")).post(
        "/api/v1/dataset-stores/pg/preview-query", data={"source_table": "t", "sql_query": "select amount from t"})
    assert response.status_code == 500
    assert "no column amount" in response.json()["detail"]


def test_an_unexpected_error_in_a_streamed_preview_is_not_sent_to_the_browser(client_with):
    response = client_with(RuntimeError(SECRET)).get("/api/v1/dataset-stores/pg/tables/t/preview-stream")
    assert "Failed to preview table data: unexpected server error" in response.text and "hunter2" not in response.text


def test_an_unexpected_error_creating_a_view_is_not_sent_to_the_browser(client_with):
    response = client_with(RuntimeError(SECRET)).post(
        "/api/v1/dataset-stores/create-view",
        data={"source_dataset_store": "pg", "dest_dataset_store": "pg", "source_table": "t", "view_name": "v",
              "sql_query": "select 1"})
    assert response.json()["success"] is False and "hunter2" not in response.text


def test_a_read_only_user_uploading_is_refused_with_403(client_with):
    from dsp_decikit.dataset_stores.core import AccessDeniedError

    manager = FailingManager(None)
    manager.check = lambda *_, **__: (_ for _ in ()).throw(AccessDeniedError("read access only"))
    app.dependency_overrides[get_current_user_session] = lambda: SessionInfo(user_id=uuid.uuid4())
    app.dependency_overrides[get_dataset_store_manager] = lambda: manager
    response = TestClient(app).post("/api/v1/dataset-stores/pg/upload", files={"file": ("loans.csv", b"a\n1\n")})
    assert response.status_code == 403


def test_a_table_the_user_cannot_read_is_a_404(client_with):
    from dsp_decikit.dataset_stores.core import TableNotFoundError

    response = client_with(TableNotFoundError("Table 'hr' not found in 'pg'")).get("/api/v1/dataset-stores/pg/tables/hr/preview")
    assert response.status_code == 404
