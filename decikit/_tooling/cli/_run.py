from __future__ import annotations

from urllib.parse import urlparse

import click

# --format -> the content type `RequestHandler.process_fn` already parses and writes.
FORMATS = {"csv": "text/csv", "parquet": "application/x-parquet", "jsonl": "application/jsonl"}


def _split(uri: str) -> tuple[str, str]:
    u = urlparse(uri)
    if u.scheme != "s3" or not u.netloc:
        raise click.UsageError(f"{uri!r} is not an s3://bucket/prefix URI")
    return u.netloc, u.path.lstrip("/")


def run_s3(handler, s3, source: str, sink: str, fmt: str, shard_index: int = 0, shard_count: int = 1) -> list[str]:
    """Score every `.fmt` object under `source` and write the result to the same relative key under `sink`.

    With `shard_count` > 1 this worker takes every `shard_count`-th key of the sorted listing, starting
    at `shard_index`: the same rule as the batch model invoker, so workers need no coordination.
    """
    if shard_count < 1 or not 0 <= shard_index < shard_count:
        raise click.UsageError(f"--shard-index must be in [0, {shard_count}), got {shard_index}")
    content_type = FORMATS[fmt]
    src_bucket, src_prefix = _split(source)
    dst_bucket, dst_prefix = _split(sink)
    pages = s3.get_paginator("list_objects_v2").paginate(Bucket=src_bucket, Prefix=src_prefix)
    keys = [o["Key"] for page in pages for o in page.get("Contents", []) if o["Key"].endswith(f".{fmt}")]
    if not keys:
        raise click.ClickException(f"no .{fmt} objects under {source}")
    keys = sorted(keys)[shard_index::shard_count]  # an empty shard (more workers than files) is not an error
    written = []
    for key in keys:
        # `source` may be one object: then its own name is the relative key.
        rel = key[len(src_prefix):].lstrip("/") or key.rsplit("/", 1)[-1]
        dest = "/".join(p for p in (dst_prefix.strip("/"), rel) if p)
        try:
            body = s3.get_object(Bucket=src_bucket, Key=key)["Body"].read()
            out = handler.process_fn(body, content_type, content_type)
            s3.put_object(Bucket=dst_bucket, Key=dest, Body=out.content, ContentType=out.media_type)
        except Exception as e:
            raise click.ClickException(f"s3://{src_bucket}/{key} failed: {type(e).__name__}: {e}") from e
        written.append(f"s3://{dst_bucket}/{dest}")
    return written


@click.command()
@click.argument("source")
@click.argument("sink")
@click.option("--format", "fmt", type=click.Choice(list(FORMATS)), default="parquet", show_default=True,
              help="Format of the source files and of the output files.")
@click.option("--shard-index", type=int, help="Which shard this worker scores. Needs --shard-count.")
@click.option("--shard-count", type=int, help="How many workers split the files. Needs --shard-index.")
def run(source: str, sink: str, fmt: str, shard_index: int | None, shard_count: int | None) -> None:
    """Score every file under s3 SOURCE with the pipeline and write the results under s3 SINK.

    \b
    decikit run s3://in-bucket/applications/ s3://out-bucket/scored/ --format csv

    Uses the latest config version and the same DECIKIT_API__* settings as
    `serve`, and the default AWS credentials. Each SOURCE object is one frame
    in, one frame out, with the same relative key under SINK.

    Without --shard-index/--shard-count this worker scores every file. To split
    them over workers, start one per shard with the same --shard-count and its
    own --shard-index (0 .. count-1); each takes every count-th file of the
    sorted listing, as `bmi predict` does.
    """
    if (shard_index is None) != (shard_count is None):
        raise click.UsageError("--shard-index and --shard-count go together; give both or neither.")
    try:
        import boto3
    except ImportError:
        raise click.ClickException("`decikit run` needs boto3: pip install 'decikit[s3]'")
    from decikit._tooling.cli import _settings
    from decikit._tooling.serving._handler import construct_handler_from_settings

    _settings()
    handler = construct_handler_from_settings()
    handler.init_fn()
    for uri in run_s3(handler, boto3.client("s3"), source, sink, fmt, shard_index or 0, shard_count or 1):
        click.echo(uri)
