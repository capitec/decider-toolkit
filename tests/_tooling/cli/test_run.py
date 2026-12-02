import io

import click
import polars as pl
import pytest

from decikit._tooling.cli._run import run_s3
from decikit._tooling.serving._format import Response


class FakeS3:
    def __init__(self, objects):
        self.objects, self.put = objects, {}

    def get_paginator(self, _):
        return self

    def paginate(self, Bucket, Prefix):
        return [{"Contents": [{"Key": k} for k in self.objects if k.startswith(Prefix)]}]

    def get_object(self, Bucket, Key):
        return {"Body": io.BytesIO(self.objects[Key])}

    def put_object(self, Bucket, Key, Body, ContentType):
        self.put[(Bucket, Key)] = Body


class DoublingHandler:
    def process_fn(self, data, accept, content_type):
        df = pl.read_csv(data)
        return Response(df.with_columns(x=pl.col("x") * 2).write_csv().encode(), "text/csv")


def test_run_s3_maps_keys_and_skips_other_formats():
    s3 = FakeS3({"in/a.csv": b"x\n1\n", "in/sub/b.csv": b"x\n2\n", "in/notes.txt": b"hi"})
    written = run_s3(DoublingHandler(), s3, "s3://src/in/", "s3://dst/out", "csv")
    assert written == ["s3://dst/out/a.csv", "s3://dst/out/sub/b.csv"]
    assert s3.put[("dst", "out/a.csv")] == b"x\n2\n"


def test_run_s3_single_object_and_errors():
    s3 = FakeS3({"in/a.csv": b"x\n1\n"})
    assert run_s3(DoublingHandler(), s3, "s3://src/in/a.csv", "s3://dst/", "csv") == ["s3://dst/a.csv"]
    with pytest.raises(click.ClickException, match="no .parquet"):
        run_s3(DoublingHandler(), s3, "s3://src/in/", "s3://dst/", "parquet")
    with pytest.raises(click.UsageError):
        run_s3(DoublingHandler(), s3, "/local/path", "s3://dst/", "csv")


def test_run_s3_shards_partition_the_files():
    objects = {f"in/{c}.csv": b"x\n1\n" for c in "abcde"}
    seen = [run_s3(DoublingHandler(), FakeS3(objects), "s3://src/in/", "s3://dst/", "csv", i, 3) for i in range(3)]
    assert seen[0] == ["s3://dst/a.csv", "s3://dst/d.csv"]
    assert sorted(u for s in seen for u in s) == [f"s3://dst/{c}.csv" for c in "abcde"]
    with pytest.raises(click.UsageError):
        run_s3(DoublingHandler(), FakeS3(objects), "s3://src/in/", "s3://dst/", "csv", 3, 3)


def test_cli_shard_flags_go_together():
    from click.testing import CliRunner

    from decikit._tooling.cli._run import run

    for flag in (["--shard-index", "1"], ["--shard-count", "5"]):
        result = CliRunner().invoke(run, ["s3://a/b/", "s3://c/d/", *flag])
        assert result.exit_code == 2 and "give both or neither" in result.output
