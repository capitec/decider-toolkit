import polars as pl

from decikit.lab.experiments import Experiment
from decikit.pipeline.steps import flow, step


@step(output="y")
def dbl(x: float) -> float:
    return x * 2


def _run(xs, out_dir, scenarios=()):
    exp = Experiment("e", flow(dbl, name="p"), batch_size=1)
    for name in scenarios:
        exp = exp.scenario(name, overrides={"x": 7.0})
    return exp.run(pl.DataFrame({"x": xs}), out_dir=str(out_dir))


def test_rerun_into_the_same_folder_leaves_only_the_new_files(tmp_path):
    _run([1.0, 2.0, 3.0], tmp_path)
    _run([10.0], tmp_path)

    assert pl.scan_parquet(f"{tmp_path}/baseline/*.parquet").collect()["y"].to_list() == [20.0]


def test_rerun_keeps_the_files_of_scenarios_it_does_not_run(tmp_path):
    _run([1.0, 2.0], tmp_path, scenarios=["other"])
    _run([10.0], tmp_path)

    assert len(list((tmp_path / "other").glob("*.parquet"))) == 2


def test_rerun_keeps_parquet_files_it_did_not_write(tmp_path):
    (tmp_path / "baseline").mkdir()
    pl.DataFrame({"y": [0.0]}).write_parquet(tmp_path / "baseline" / "reference.parquet")
    _run([1.0], tmp_path)

    assert (tmp_path / "baseline" / "reference.parquet").exists()
