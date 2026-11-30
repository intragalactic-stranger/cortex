"""Report grouping: runs that share an artifact + engine but differ by a flag must stay separate."""

from __future__ import annotations

from pathlib import Path

import polars as pl
from cortex_serve.servebench.report import aggregate, has_run_ambiguity, load_points, markdown, write_report

_METRICS = [
    "ttft_p50_s",
    "ttft_p95_s",
    "tpot_p50_s",
    "tpot_p95_s",
    "itl_p95_s",
    "e2e_p50_s",
    "slo_attainment",
    "goodput_tok_s",
    "output_tokens_mean",
    "input_tokens_mean",
    "res_gpu_mem_peak_mib",
]


def _points(run: str, engine: str, throughputs: list[float], artifact: str = "m-bf16") -> pl.DataFrame:
    rows = [
        {
            "run": run,
            "artifact": artifact,
            "engine": engine,
            "quant": "bf16",
            "family": "fam",
            "workload": "wl",
            "level": 4.0,
            "output_throughput_tok_s": t,
            "errors": 0,
            **{m: 1.0 for m in _METRICS},
        }
        for t in throughputs
    ]
    return pl.DataFrame(rows)


def _write_run(root: Path, run: str, df: pl.DataFrame) -> Path:
    d = root / run / "20260101T000000Z"
    d.mkdir(parents=True)
    df.write_parquet(d / "points.parquet")
    return d


def test_runs_sharing_artifact_and_engine_stay_separate() -> None:
    # flag-off: 100 and 110 tok/s -> median 105; flag-on: 200 and 220 -> median 210
    pts = pl.concat([_points("x-off", "vllm", [100.0, 110.0]), _points("x-on", "vllm", [200.0, 220.0])])
    agg = aggregate(pts).sort("run")
    assert agg["run"].to_list() == ["x-off", "x-on"]
    assert agg["output_throughput_tok_s"].to_list() == [105.0, 210.0]
    assert agg["thr_min"].to_list() == [100.0, 200.0]
    assert agg["thr_max"].to_list() == [110.0, 220.0]
    assert agg["repeats"].to_list() == [2, 2]  # not one pooled row with 4 repeats
    assert has_run_ambiguity(agg)


def test_markdown_labels_runs_only_when_needed() -> None:
    both = aggregate(pl.concat([_points("x-off", "vllm", [100.0, 110.0]), _points("x-on", "vllm", [200.0, 220.0])]))
    md = markdown(both).splitlines()
    assert "| Run |" in md[0]
    assert "| x-off |" in md[2] + md[3] and "| x-on |" in md[2] + md[3]

    # different engines on the same artifact: already distinguishable, so no Run column
    engines = aggregate(pl.concat([_points("a", "vllm", [100.0]), _points("b", "sglang", [120.0])]))
    assert not has_run_ambiguity(engines)
    assert "Run" not in markdown(engines).splitlines()[0]


def test_repeats_of_one_run_still_pool(tmp_path: Path) -> None:
    # two stamps of the same run name are repeats of one configuration: pooled, median of 100, 110, 130 = 110
    d1 = _write_run(tmp_path / "s1", "r", _points("r", "vllm", [100.0, 110.0]))
    d2 = _write_run(tmp_path / "s2", "r", _points("r", "vllm", [130.0]))
    agg = aggregate(load_points([d1, d2]))
    assert agg.height == 1
    assert agg["output_throughput_tok_s"].to_list() == [110.0]
    assert agg["repeats"].to_list() == [3]


def test_run_column_falls_back_to_directory_name(tmp_path: Path) -> None:
    d = _write_run(tmp_path, "legacy-run", _points("ignored", "vllm", [100.0]).drop("run"))
    assert load_points([d])["run"].to_list() == ["legacy-run"]


def test_write_report_keeps_flag_runs_as_separate_lines(tmp_path: Path) -> None:
    dirs = [
        _write_run(tmp_path / "in", "x-off", _points("x-off", "vllm", [100.0, 110.0])),
        _write_run(tmp_path / "in", "x-on", _points("x-on", "vllm", [200.0, 220.0])),
    ]
    out = tmp_path / "out"
    report = write_report(dirs, out, "T").read_text()
    assert "| 105.0 [100.0-110.0] |" in report
    assert "| 210.0 [200.0-220.0] |" in report
    assert "| 2 | 0 |" in report and "| 4 | 0 |" not in report
    assert (out / "wl.png").exists()
