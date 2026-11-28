from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SWEEP = Path("replication/results/qps_sweep")
LABELS = {"vllm": "vLLM", "orca": "Orca", "sarathi": "Sarathi-Serve (chunk 512)"}


def cdf_value(path: Path, column: str, q: float) -> float:
    df = pd.read_csv(path)
    return float(df.loc[np.isclose(df["cdf"], q), column].iloc[0])


def summarize(run_dir: Path) -> dict:
    scheduler, qps = run_dir.parent.name.split("_qps")
    requests = pd.read_csv(run_dir / "request_metrics.csv")
    plots = run_dir / "plots"
    return {
        "scheduler": scheduler,
        "qps": float(qps),
        "requests_done": len(requests),
        "ttft_p50": requests["prefill_e2e_time"].quantile(0.50),
        "ttft_p90": requests["prefill_e2e_time"].quantile(0.90),
        "tbt_p50": cdf_value(plots / "decode_token_execution_plus_preemption_time.csv", "decode_token_execution_plus_preemption_time", 0.50),
        "tbt_p99": cdf_value(plots / "decode_token_execution_plus_preemption_time.csv", "decode_token_execution_plus_preemption_time", 0.99),
        "batch_time_p99": cdf_value(plots / "batch_execution_time.csv", "batch_execution_time", 0.99),
        "sched_delay_p99": requests["request_scheduling_delay"].quantile(0.99),
        "restarts": int(requests["request_num_restarts"].sum()),
        "batch_size_p50": cdf_value(plots / "batch_size.csv", "batch_size", 0.50),
    }


def main() -> None:
    rows = [summarize(d) for d in sorted(SWEEP.glob("*_qps*/*/")) if (d / "request_metrics.csv").exists()]
    df = pd.DataFrame(rows).sort_values(["scheduler", "qps"])
    df.to_csv(SWEEP / "summary.csv", index=False)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    fig, (ax_ttft, ax_tbt) = plt.subplots(1, 2, figsize=(11, 4.2))
    for scheduler, group in df.groupby("scheduler"):
        ax_ttft.plot(group["qps"], group["ttft_p90"], marker="o", label=LABELS[scheduler])
        ax_tbt.plot(group["qps"], group["tbt_p99"] * 1000, marker="o", label=LABELS[scheduler])
    ax_ttft.set(xlabel="QPS", ylabel="P90 TTFT (s)", yscale="log", title="Time to first token")
    ax_tbt.set(xlabel="QPS", ylabel="P99 TBT (ms)", title="Time between tokens")
    for ax in (ax_ttft, ax_tbt):
        ax.grid(alpha=0.3)
        ax.set_xticks(sorted(df["qps"].unique()))
    ax_tbt.legend()
    fig.suptitle("Llama-3-8B, 1x A100, splitwise_conv, 512 Poisson requests")
    fig.tight_layout()
    fig.savefig(SWEEP / "ttft_tbt_vs_qps.png", dpi=150)


if __name__ == "__main__":
    main()
