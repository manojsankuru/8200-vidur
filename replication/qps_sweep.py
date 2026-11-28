import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

OUT = Path("replication/results/qps_sweep")
QPS = [3.0, 4.5, 6.0, 7.0]

COMMON = [
    "--replica_config_device", "a100",
    "--replica_config_model_name", "meta-llama/Meta-Llama-3-8B",
    "--cluster_config_num_replicas", "1",
    "--replica_config_tensor_parallel_size", "1",
    "--replica_config_num_pipeline_stages", "1",
    "--request_generator_config_type", "synthetic",
    "--synthetic_request_generator_config_num_requests", "512",
    "--length_generator_config_type", "trace",
    "--trace_request_length_generator_config_max_tokens", "16384",
    "--trace_request_length_generator_config_trace_file", "./data/processed_traces/splitwise_conv.csv",
    "--interval_generator_config_type", "poisson",
    "--random_forrest_execution_time_predictor_config_prediction_max_prefill_chunk_size", "16384",
    "--random_forrest_execution_time_predictor_config_prediction_max_batch_size", "512",
    "--random_forrest_execution_time_predictor_config_prediction_max_tokens_per_request", "16384",
    "--metrics_config_store_token_completion_metrics",
    "--no-metrics_config_store_plots",
]

SCHEDULERS: dict[str, list[str]] = {
    "vllm": [
        "--replica_scheduler_config_type", "vllm",
        "--vllm_scheduler_config_batch_size_cap", "512",
        "--vllm_scheduler_config_max_tokens_in_batch", "16384",
    ],
    "orca": [
        "--replica_scheduler_config_type", "orca",
        "--orca_scheduler_config_batch_size_cap", "512",
    ],
    "sarathi": [
        "--replica_scheduler_config_type", "sarathi",
        "--sarathi_scheduler_config_batch_size_cap", "512",
        "--sarathi_scheduler_config_chunk_size", "512",
    ],
}


def run(scheduler: str, qps: float) -> tuple[str, float, int, float]:
    out_dir = OUT / f"{scheduler}_qps{qps}"
    if list(out_dir.glob("*/plots/decode_token_execution_plus_preemption_time.csv")):
        return scheduler, qps, 0, 0.0
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-m", "vidur.main", *COMMON, *SCHEDULERS[scheduler],
        "--poisson_request_interval_generator_config_qps", str(qps),
        "--metrics_config_output_dir", out_dir.as_posix(),
    ]
    start = time.time()
    with open(out_dir / "output.log", "w") as log:
        log.write(" ".join(cmd) + "\n")
        log.flush()
        code = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "WANDB_MODE": "disabled"}).returncode
    return scheduler, qps, code, time.time() - start


def main() -> None:
    jobs = [(s, q) for q in QPS for s in SCHEDULERS]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for scheduler, qps, code, secs in pool.map(lambda j: run(*j), jobs):
            print(f"{scheduler:8s} qps={qps:<4} exit={code} {secs / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
