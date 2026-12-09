import typing as t
from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query,
    Response,
    UploadFile,
    File,
    Form,
)
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import json
import asyncio
import logging
from pathlib import Path

from dsp_decikit.dataset_stores import DatasetStoreManager
from dsp_decikit.dataset_stores.core import (
    DatasetStoreList,
    DatasetStoreTablesResponse,
    DatasetStoreSearchResponse,
    TableDetailResponse,
    TablePreviewResponse,
    TablePreviewResponseColumnar,
    TablePreviewDataColumnar,
    DatasetStoreCapabilities,
    DatasetStoreError,
    DatasetStoreNotFoundError,
    TableNotFoundError,
    AccessDeniedError,
    Permission,
)
from dsp_decikit.settings import settings
from dsp_decikit.auth.authorization import get_current_user_session, get_user_teams, is_superadmin
from dsp_decikit.auth.models import SessionInfo
from .routes import router

logger = logging.getLogger(__name__)


def _failed(what: str, e: Exception) -> str:
    # A dataset store's own errors are written for the user (bad SQL, an unsupported file); anything else may carry
    # hosts or connection strings, so its text goes to the server log only.
    if isinstance(e, DatasetStoreError):
        return f"{what}: {e}"
    logger.exception(what)
    return f"{what}: unexpected server error"


class UploadResponse(BaseModel):
    """Response for file upload"""

    success: bool
    table_name: t.Optional[str] = None
    message: str


# Dependency to get dataset store manager
async def get_dataset_store_manager(
    current_user: SessionInfo = Depends(get_current_user_session),
) -> DatasetStoreManager:
    """Get a dataset store manager scoped to the current user's teams"""
    teams = None if await is_superadmin(current_user) else frozenset(await get_user_teams(current_user))
    return DatasetStoreManager(settings.datasources, teams)


# Create router


@router.get("", response_model=DatasetStoreList)
async def list_dataset_stores(
    current_user: SessionInfo = Depends(get_current_user_session),
    manager: DatasetStoreManager = Depends(get_dataset_store_manager),
) -> DatasetStoreList:
    """List all configured and enabled dataset stores"""
    return manager.list_dataset_stores()


@router.get("/capabilities/{capability}", response_model=DatasetStoreList)
async def get_dataset_stores_by_capability(
    capability: str,
    current_user: SessionInfo = Depends(get_current_user_session),
    manager: DatasetStoreManager = Depends(get_dataset_store_manager),
) -> DatasetStoreList:
    """Get dataset stores that support a specific capability"""
    try:
        # Validate capability using the enum
        DatasetStoreCapabilities(capability)
    except ValueError:
        valid_capabilities = [cap.value for cap in DatasetStoreCapabilities]
        raise HTTPException(
            status_code=400,
            detail=f"Invalid capability. Must be one of: {', '.join(valid_capabilities)}",
        )

    return manager.get_dataset_stores_by_capability(capability)


@router.get("/{dataset_store_name}/tables", response_model=DatasetStoreTablesResponse)
async def list_dataset_store_tables(
    dataset_store_name: str,
    page: int = Query(1, ge=1, description="Page number"),
    page_size: int = Query(50, ge=1, le=2000, description="Page size"),
    current_user: SessionInfo = Depends(get_current_user_session),
    manager: DatasetStoreManager = Depends(get_dataset_store_manager),
) -> DatasetStoreTablesResponse:
    """List tables in a specific dataset store"""
    try:
        return await manager.get_dataset_store_tables(
            dataset_store_name, page=page, page_size=page_size
        )
    except (DatasetStoreNotFoundError, TableNotFoundError) as e:
        raise HTTPException(status_code=404, detail=str(e))
    except AccessDeniedError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=_failed("Failed to list tables", e))


@router.get("/{dataset_store_name}/tables/search", response_model=DatasetStoreSearchResponse)
async def search_dataset_store_tables(
    dataset_store_name: str,
    query: str = Query(..., description="Search query"),
    page: int = Query(1, ge=1, description="Page number"),
    page_size: int = Query(50, ge=1, le=500, description="Page size"),
    current_user: SessionInfo = Depends(get_current_user_session),
    manager: DatasetStoreManager = Depends(get_dataset_store_manager),
) -> DatasetStoreSearchResponse:
    """Search tables in a specific dataset store"""
    try:
        return await manager.search_dataset_store_tables(
            dataset_store_name, query=query, page=page, page_size=page_size
        )
    except (DatasetStoreNotFoundError, TableNotFoundError) as e:
        raise HTTPException(status_code=404, detail=str(e))
    except AccessDeniedError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=_failed("Failed to search tables", e))


@router.get(
    "/{dataset_store_name}/tables/{table_name}", response_model=TableDetailResponse
)
async def get_table_details(
    dataset_store_name: str,
    table_name: str,
    response: Response,
    current_user: SessionInfo = Depends(get_current_user_session),
    manager: DatasetStoreManager = Depends(get_dataset_store_manager),
) -> TableDetailResponse:
    """Get detailed information about a specific table"""
    try:
        result = await manager.get_table_info(dataset_store_name, table_name)
        response.headers["Cache-Control"] = (
            "private, max-age=300"  # 5 minutes, browser only
        )
        return result
    except (DatasetStoreNotFoundError, TableNotFoundError) as e:
        raise HTTPException(status_code=404, detail=str(e))
    except AccessDeniedError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=_failed("Failed to get table details", e))


@router.get(
    "/{dataset_store_name}/tables/{table_name}/preview",
    response_model=TablePreviewResponse,
)
async def preview_table_data(
    dataset_store_name: str,
    table_name: str,
    response: Response,
    limit: int = Query(100, ge=1, le=1000, description="Number of rows to preview"),
    refresh: bool = Query(False, description="Re-run a saved query instead of reusing its cached result"),
    compress: bool = Query(
        False, description="Enable gzip compression for large responses"
    ),
    current_user: SessionInfo = Depends(get_current_user_session),
    manager: DatasetStoreManager = Depends(get_dataset_store_manager),
) -> TablePreviewResponse:
    """Preview data from a specific table"""
    if refresh and current_user.read_only:
        raise HTTPException(status_code=403, detail="This API token is read-only")
    try:
        result = await manager.preview_table_data(
            dataset_store_name, table_name, limit=limit, refresh=refresh
        )
        response.headers["Cache-Control"] = (
            "private, max-age=300"  # 5 minutes, browser only
        )

        # For large responses, consider using compression
        if compress and result.data.row_count > 20:
            # You could implement custom compression here if needed
            pass

        return result
    except (DatasetStoreNotFoundError, TableNotFoundError) as e:
        raise HTTPException(status_code=404, detail=str(e))
    except AccessDeniedError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=_failed("Failed to preview table data", e)
        )


class SavedQuery(BaseModel):
    sql: str
    row_limit: int = 1000


@router.put("/{dataset_store_name}/queries/{table_name}", status_code=204)
async def save_query(
    dataset_store_name: str,
    table_name: str,
    body: SavedQuery,
    current_user: SessionInfo = Depends(get_current_user_session),
    manager: DatasetStoreManager = Depends(get_dataset_store_manager),
) -> Response:
    """Create or replace a saved query; the store runs it as a read-only, row-limited SELECT"""
    try:
        await manager.save_query(dataset_store_name, table_name, body.sql, body.row_limit, current_user.user_id)
        return Response(status_code=204)
    except (DatasetStoreNotFoundError, TableNotFoundError) as e:
        raise HTTPException(status_code=404, detail=str(e))
    except AccessDeniedError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except DatasetStoreError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=_failed("Failed to save query", e))


@router.delete("/{dataset_store_name}/queries/{table_name}", status_code=204)
async def delete_query(
    dataset_store_name: str,
    table_name: str,
    current_user: SessionInfo = Depends(get_current_user_session),
    manager: DatasetStoreManager = Depends(get_dataset_store_manager),
) -> Response:
    try:
        await manager.delete_query(dataset_store_name, table_name)
        return Response(status_code=204)
    except (DatasetStoreNotFoundError, TableNotFoundError) as e:
        raise HTTPException(status_code=404, detail=str(e))
    except AccessDeniedError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except DatasetStoreError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=_failed("Failed to delete query", e))


@router.get(
    "/{dataset_store_name}/tables/{table_name}/preview-columnar",
    response_model=TablePreviewResponseColumnar,
)
async def preview_table_data_columnar(
    dataset_store_name: str,
    table_name: str,
    limit: int = Query(100, ge=1, le=1000, description="Number of rows to preview"),
    current_user: SessionInfo = Depends(get_current_user_session),
    manager: DatasetStoreManager = Depends(get_dataset_store_manager),
) -> TablePreviewResponseColumnar:
    """Preview data from a specific table in columnar format (more efficient for wide tables)"""
    try:
        # Get the regular preview response
        response = await manager.preview_table_data(
            dataset_store_name, table_name, limit=limit
        )

        # Convert to columnar format
        columnar_data = {}
        for i, column in enumerate(response.data.columns):
            columnar_data[column] = [row[i] for row in response.data.rows]

        return TablePreviewResponseColumnar(
            dataset_store=dataset_store_name,
            table=table_name,
            limit=limit,
            data=TablePreviewDataColumnar(
                columns=response.data.columns,
                data=columnar_data,
                row_count=response.data.row_count,
                total_columns=response.data.total_columns,
            ),
        )
    except (DatasetStoreNotFoundError, TableNotFoundError) as e:
        raise HTTPException(status_code=404, detail=str(e))
    except AccessDeniedError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=_failed("Failed to preview table data", e)
        )


@router.get("/{dataset_store_name}/tables/{table_name}/preview-stream")
async def preview_table_data_stream(
    dataset_store_name: str,
    table_name: str,
    limit: int = Query(100, ge=1, le=1000, description="Number of rows to preview"),
    current_user: SessionInfo = Depends(get_current_user_session),
    manager: DatasetStoreManager = Depends(get_dataset_store_manager),
):
    """Stream preview data from a specific table for faster loading UX"""

    async def generate_preview_stream():
        try:
            # Send initial metadata
            yield f"data: {json.dumps({'type': 'start', 'dataset_store': dataset_store_name, 'table': table_name, 'limit': limit})}\n\n"

            # Get the preview data
            preview_response = await manager.preview_table_data(
                dataset_store_name, table_name, limit=limit
            )

            # Send schema info first
            yield f"data: {json.dumps({'type': 'schema', 'columns': preview_response.data.columns})}\n\n"

            # Send rows in chunks for better UX (10 rows at a time)
            chunk_size = 10
            total_rows = len(preview_response.data.rows)

            for i in range(0, total_rows, chunk_size):
                chunk_rows = preview_response.data.rows[i : i + chunk_size]
                chunk_data = {
                    "type": "data",
                    "rows": chunk_rows,
                    "chunk_start": i,
                    "chunk_end": min(i + chunk_size, total_rows),
                    "total_rows": total_rows,
                }
                yield f"data: {json.dumps(chunk_data)}\n\n"
                # Small delay to allow UI to update progressively
                await asyncio.sleep(0.01)

            # Send completion signal
            yield f"data: {json.dumps({'type': 'complete', 'total_rows': total_rows})}\n\n"

        except (DatasetStoreNotFoundError, TableNotFoundError) as e:
            yield f"data: {json.dumps({'type': 'error', 'error': str(e), 'error_type': 'not_found'})}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'error': _failed('Failed to preview table data', e)})}\n\n"

    return StreamingResponse(
        generate_preview_stream(),
        media_type="text/plain",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # Disable proxy buffering
        },
    )


@router.post("/{dataset_store_name}/upload", response_model=UploadResponse)
async def upload_file_to_dataset_store(
    dataset_store_name: str,
    file: UploadFile = File(...),
    current_user: SessionInfo = Depends(get_current_user_session),
    manager: DatasetStoreManager = Depends(get_dataset_store_manager),
) -> UploadResponse:
    """Upload a file to a dataset store that supports uploads"""
    try:
        manager.check(dataset_store_name, Path(file.filename).stem, Permission.EDIT)
        dataset_store = manager.get_dataset_store(dataset_store_name)

        # Check if the dataset_store has upload capability
        if not hasattr(dataset_store, "upload_file"):
            raise HTTPException(
                status_code=400,
                detail=f"Dataset store '{dataset_store_name}' does not support file uploads",
            )

        # Read file content
        content = await file.read()

        # Upload file
        table_name = await dataset_store.upload_file(file.filename, content)

        return UploadResponse(
            success=True,
            table_name=table_name,
            message=f"File '{file.filename}' uploaded successfully as table '{table_name}'",
        )

    except (DatasetStoreNotFoundError, TableNotFoundError) as e:
        raise HTTPException(status_code=404, detail=str(e))
    except AccessDeniedError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except HTTPException:
        raise
    except Exception as e:
        return UploadResponse(success=False, message=_failed("Failed to upload file", e))


@router.post("/create-view", response_model=UploadResponse)
async def create_view_from_sql(
    source_dataset_store: str = Form(..., description="Source dataset store to query from"),
    dest_dataset_store: str = Form(..., description="Destination dataset store to save to"),
    source_table: str = Form(...),
    view_name: str = Form(...),
    sql_query: str = Form(...),
    current_user: SessionInfo = Depends(get_current_user_session),
    manager: DatasetStoreManager = Depends(get_dataset_store_manager),
) -> UploadResponse:
    """Create a materialized view from a SQL query - query from source, save to destination"""
    try:
        manager.check(source_dataset_store, source_table)
        if any(part in view_name for part in ("/", "\\", "..")):
            raise HTTPException(status_code=400, detail="View names cannot contain '/', '\\' or '..'")
        manager.check(dest_dataset_store, view_name, Permission.EDIT)
        manager.check_sql(sql_query, source_table)
        # Get source dataset_store (must support SQL queries)
        source_ds = manager.get_dataset_store(source_dataset_store)
        if not hasattr(source_ds, "preview_sql_query"):
            raise HTTPException(
                status_code=400,
                detail=f"Source dataset store '{source_dataset_store}' does not support SQL queries",
            )

        # Get destination dataset_store (must support uploads)
        dest_ds = manager.get_dataset_store(dest_dataset_store)
        if not hasattr(dest_ds, "upload_file"):
            raise HTTPException(
                status_code=400,
                detail=f"Destination dataset store '{dest_dataset_store}' does not support uploads",
            )

        # Execute SQL query on source dataset_store (no limit)
        result_df = await source_ds.preview_sql_query(
            source_table_name=source_table,
            sql_query=sql_query,
            limit=1000000,  # Large limit to get full result
        )

        # Convert DataFrame to Parquet bytes
        from io import BytesIO

        parquet_buffer = BytesIO()
        result_df.write_parquet(parquet_buffer, compression="snappy")
        parquet_content = parquet_buffer.getvalue()

        # Upload to destination dataset_store
        created_view_name = await dest_ds.upload_file(
            filename=f"{view_name}.parquet",
            content=parquet_content,
        )

        return UploadResponse(
            success=True,
            table_name=created_view_name,
            message=f"View '{created_view_name}' created successfully from SQL query",
        )

    except (DatasetStoreNotFoundError, TableNotFoundError) as e:
        raise HTTPException(status_code=404, detail=str(e))
    except AccessDeniedError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except HTTPException:
        raise
    except Exception as e:
        return UploadResponse(success=False, message=_failed("Failed to create view", e))


@router.post(
    "/{dataset_store_name}/preview-query", response_model=TablePreviewResponseColumnar
)
async def preview_sql_query(
    dataset_store_name: str,
    source_table: str = Form(...),
    sql_query: str = Form(...),
    limit: int = Query(20, ge=1, le=100, description="Maximum rows to return"),
    current_user: SessionInfo = Depends(get_current_user_session),
    manager: DatasetStoreManager = Depends(get_dataset_store_manager),
) -> TablePreviewResponseColumnar:
    """Preview the results of a SQL query before creating a view"""
    try:
        manager.check(dataset_store_name, source_table)
        manager.check_sql(sql_query, source_table)
        dataset_store = manager.get_dataset_store(dataset_store_name)

        # Check if the dataset_store supports SQL query preview
        if not hasattr(dataset_store, "preview_sql_query"):
            raise HTTPException(
                status_code=400,
                detail=f"Dataset store '{dataset_store_name}' does not support SQL query preview",
            )

        # Execute preview query
        preview_df = await dataset_store.preview_sql_query(
            source_table_name=source_table,
            sql_query=sql_query,
            limit=limit,
        )

        # Convert DataFrame to columnar format
        columns = preview_df.columns
        data = {col: preview_df[col].to_list() for col in columns}

        preview_data = TablePreviewDataColumnar(
            columns=columns,
            data=data,
            row_count=len(preview_df),
            total_columns=len(columns),
        )

        return TablePreviewResponseColumnar(
            dataset_store=dataset_store_name,
            table=f"query_preview_{source_table}",
            limit=limit,
            data=preview_data,
        )

    except (DatasetStoreNotFoundError, TableNotFoundError) as e:
        raise HTTPException(status_code=404, detail=str(e))
    except AccessDeniedError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=_failed("Failed to preview query", e))


# Multipart upload endpoints for large files
class InitiateUploadResponse(BaseModel):
    """Response for upload initiation"""

    upload_id: str
    chunk_size: int


class ChunkUploadResponse(BaseModel):
    """Response for chunk upload"""

    chunk_number: int
    success: bool
    message: str


class CompleteUploadResponse(BaseModel):
    """Response for upload completion"""

    success: bool
    table_name: t.Optional[str] = None
    message: str


@router.post("/{dataset_store_name}/upload/initiate")
async def initiate_multipart_upload(
    dataset_store_name: str,
    filename: str = Form(...),
    file_size: int = Form(...),
    current_user: SessionInfo = Depends(get_current_user_session),
    manager: DatasetStoreManager = Depends(get_dataset_store_manager),
) -> InitiateUploadResponse:
    """Initiate a multipart upload for large files"""
    try:
        # Check if dataset_store supports uploads
        dataset_store = manager.get_dataset_store(dataset_store_name)

        if not hasattr(dataset_store, "upload_file"):
            raise HTTPException(
                status_code=400,
                detail=f"Dataset store '{dataset_store_name}' does not support file uploads",
            )

        # Generate upload ID and set chunk size (e.g., 5MB chunks)
        import uuid

        upload_id = str(uuid.uuid4())
        chunk_size = 5 * 1024 * 1024  # 5MB

        # TODO: Store upload session info (could use cache/redis)
        # For now, return basic info
        return InitiateUploadResponse(upload_id=upload_id, chunk_size=chunk_size)

    except (DatasetStoreNotFoundError, TableNotFoundError) as e:
        raise HTTPException(status_code=404, detail=str(e))
    except AccessDeniedError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=_failed("Failed to initiate upload", e))


@router.post("/{dataset_store_name}/upload/{upload_id}/chunk/{chunk_number}")
async def upload_chunk(
    dataset_store_name: str,
    upload_id: str,
    chunk_number: int,
    chunk: UploadFile = File(...),
    current_user: SessionInfo = Depends(get_current_user_session),
    manager: DatasetStoreManager = Depends(get_dataset_store_manager),
) -> ChunkUploadResponse:
    """Upload a single chunk of a multipart upload"""
    try:
        # TODO: Implement chunk storage logic
        # This would typically store chunks temporarily until completion

        return ChunkUploadResponse(
            chunk_number=chunk_number,
            success=True,
            message=f"Chunk {chunk_number} uploaded successfully",
        )

    except Exception as e:
        return ChunkUploadResponse(
            chunk_number=chunk_number,
            success=False,
            message=_failed("Failed to upload chunk", e),
        )


@router.post("/{dataset_store_name}/upload/{upload_id}/complete")
async def complete_multipart_upload(
    dataset_store_name: str,
    upload_id: str,
    filename: str = Form(...),
    total_chunks: int = Form(...),
    current_user: SessionInfo = Depends(get_current_user_session),
    manager: DatasetStoreManager = Depends(get_dataset_store_manager),
) -> CompleteUploadResponse:
    """Complete a multipart upload by assembling chunks"""
    try:
        # TODO: Implement chunk assembly and final upload logic
        # This would typically:
        # 1. Retrieve all chunks for the upload_id
        # 2. Assemble them into the complete file
        # 3. Upload to the dataset_store
        # 4. Clean up temporary chunks

        return CompleteUploadResponse(
            success=True,
            table_name=filename.split(".")[0],  # Simple table name from filename
            message=f"Multipart upload completed successfully",
        )

    except Exception as e:
        return CompleteUploadResponse(
            success=False, message=_failed("Failed to complete upload", e)
        )
