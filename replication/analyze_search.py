import argparse
import json
from multiprocessing import Pool
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from vidur.config_optimizer.analyzer.generate_pareto_curves import (
    plot_pareto_curve_under_slos,
)
from vidur.config_optimizer.analyzer.utils import get_trace_name

GPU_COSTS = {"h100": 6.98, "a100": 3.72}
SCHEDULING_DELAY_SLO_P99 = 5.0
TTFT_SLO_P90 = 2.0
TBT_SLO_P99 = 0.2
MODEL_SHORT = {
    "meta-llama/Llama-2-7b-hf": "LLaMA2-7B",
    "internlm/internlm-20b": "InternLM-20B",
    "meta-llama/Llama-2-70b-hf": "LLaMA2-70B",
    "Qwen/Qwen-72B": "Qwen-72B",
}
CONFIG_KEY = [
    "replica_model_name",
    "trace",
    "replica_device",
    "replica_num_tensor_parallel_workers",
    "replica_num_pipeline_stages",
    "cluster_num_replicas",
    "replica_scheduler_provider",
    "sarathi_scheduler_chunk_size",
    "replica_scheduler_batch_size_cap",
]


def cdf_quantile(path: Path, column: str, q: float) -> float:
    df = pd.read_csv(path)
    return float(df.loc[df["cdf"] >= q - 1e-9, column].iloc[0])


def process_run(run_dir: Path) -> Optional[dict]:
    try:
        config = json.loads((run_dir / "config.json").read_text())
        requests = pd.read_csv(run_dir / "request_metrics.csv")
        tbt_file = run_dir / "plots" / "batch_execution_time.csv"
        completion = pd.read_csv(run_dir / "plots" / "request_completion_time_series.csv")
        tbt_p50 = cdf_quantile(tbt_file, "batch_execution_time", 0.5)
        tbt_p99 = cdf_quantile(tbt_file, "batch_execution_time", 0.99)
    except (FileNotFoundError, pd.errors.EmptyDataError, IndexError, KeyError):
        return None

    cluster = config["cluster_config"]
    replica = cluster["replica_config"]
    scheduler = cluster["replica_scheduler_config"]
    generator = config["request_generator_config"]
    provider = scheduler["name"]
    chunk = scheduler.get("chunk_size")
    if provider == "sarathi" and chunk == 4096:
        provider = "orca+"

    return {
        "replica_model_name": replica["model_name"],
        "trace": get_trace_name(generator["length_generator_config"]["trace_file"]),
        "replica_device": replica["device"],
        "replica_num_tensor_parallel_workers": replica["tensor_parallel_size"],
        "replica_num_pipeline_stages": replica["num_pipeline_stages"],
        "cluster_num_replicas": cluster["num_replicas"],
        "replica_scheduler_provider": provider,
        "sarathi_scheduler_chunk_size": chunk if provider == "sarathi" else 0,
        "replica_scheduler_batch_size_cap": scheduler["batch_size_cap"],
        "qps": generator["interval_generator_config"]["qps"],
        "num_requests_done": len(requests),
        "request_scheduling_delay_99%": requests["request_scheduling_delay"].quantile(0.99),
        "ttft_50%": requests["prefill_e2e_time"].quantile(0.50),
        "ttft_90%": requests["prefill_e2e_time"].quantile(0.90),
        "tbt_50%": tbt_p50,
        "tbt_99%": tbt_p99,
        "request_e2e_time_normalized_50%": requests["request_e2e_time_normalized"].quantile(0.50),
        "request_e2e_time_normalized_95%": requests["request_e2e_time_normalized"].quantile(0.95),
        "runtime": completion["Time (sec)"].max(),
        "run_dir": str(run_dir),
    }


def load_runs(results_dirs: list[Path]) -> pd.DataFrame:
    run_dirs = [d for r in results_dirs for d in r.glob("runs/*/*/*/") if d.is_dir()]
    with Pool() as pool:
        rows = pool.map(process_run, run_dirs)
    df = pd.DataFrame([r for r in rows if r is not None])
    print(f"runs found: {len(run_dirs)} parsed: {len(df)}")
    return df


def select_capacity_points(runs: pd.DataFrame) -> pd.DataFrame:
    under = runs[runs["request_scheduling_delay_99%"] <= SCHEDULING_DELAY_SLO_P99]
    best = under.sort_values("qps", ascending=False).groupby(CONFIG_KEY, as_index=False).head(1)
    best = best.copy()
    best["num_gpus"] = (
        best["cluster_num_replicas"]
        * best["replica_num_tensor_parallel_workers"]
        * best["replica_num_pipeline_stages"]
    )
    best["capacity_per_dollar"] = best["qps"] / (
        best["num_gpus"] * best["replica_device"].map(GPU_COSTS)
    )
    best["meets_slo"] = (best["ttft_90%"] <= TTFT_SLO_P90) & (best["tbt_99%"] <= TBT_SLO_P99)
    return best.sort_values(CONFIG_KEY).reset_index(drop=True)


def plot_qps_per_dollar(best: pd.DataFrame, out_dir: Path) -> None:
    winners = best[best["meets_slo"]].sort_values("capacity_per_dollar").groupby(
        ["replica_model_name", "trace"]
    ).tail(1)
    pivot = winners.pivot(index="replica_model_name", columns="trace", values="capacity_per_dollar")
    pivot = pivot.reindex([m for m in MODEL_SHORT if m in pivot.index])
    pivot.index = [MODEL_SHORT[m] for m in pivot.index]
    ax = pivot.plot.bar(logy=True, rot=0, figsize=(7, 4))
    ax.set_ylabel("QPS per Dollar")
    ax.set_xlabel("")
    ax.set_title(f"Best config under TTFT-P90<{TTFT_SLO_P90}s, TBT-P99<{TBT_SLO_P99 * 1000:.0f}ms")
    plt.tight_layout()
    plt.savefig(out_dir / "fig6_qps_per_dollar.png", dpi=150)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sim-results-dir", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    runs = load_runs(args.sim_results_dir)
    runs.to_csv(args.output_dir / "all_runs.csv", index=False)
    best = select_capacity_points(runs)
    best.to_csv(args.output_dir / "capacity_per_config.csv", index=False)

    winners = best[best["meets_slo"]].sort_values("capacity_per_dollar", ascending=False)
    winners = winners.groupby(["replica_model_name", "trace"]).head(1)
    winners.to_csv(args.output_dir / "best_config_per_workload.csv", index=False)
    print(winners[CONFIG_KEY + ["qps", "capacity_per_dollar", "ttft_90%", "tbt_99%"]].to_string(index=False))

    for (model, trace), group in best.groupby(["replica_model_name", "trace"]):
        if not group["meets_slo"].any():
            print(f"no SLO-compliant config for {model} {trace}")
            continue
        plot_pareto_curve_under_slos(
            group.reset_index(drop=True),
            MODEL_SHORT.get(model, model.split("/")[-1]),
            trace,
            str(args.output_dir),
            "ttft",
            "90",
            TTFT_SLO_P90,
            "tbt",
            "99",
            TBT_SLO_P99,
        )
        plt.close("all")

    plot_qps_per_dollar(best, args.output_dir)


if __name__ == "__main__":
    main()
