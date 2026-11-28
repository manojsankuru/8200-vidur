# Change log

## 1. JSON event trace crashed on a set (2026-11-28)

- Change: `vidur/events/global_schedule_event.py:40` now writes `"replica_set": list(self._replica_set),`.
- Cause: `handle_event` sets `self._replica_set = set()` (line 24). `json.dump` cannot write a set.
- Before: `python -m vidur.main --metrics_config_write_json_trace` raised `TypeError: Object of type set is not JSON serializable`. It left a 127-byte `event_trace.json` and no `chrome_trace.json`.
- After: both files appear and parse. `event_trace.json` has 109,074 events. `chrome_trace.json` has 18,115 events. All 128 global-schedule events show `replica_set` as a list.
- Note: the exit code was 0 in both runs. `Simulator._write_output` runs from `atexit` (`vidur/simulator.py:49`), so its errors print but never fail the process. Check logs, not exit codes.
- Open, not fixed: `BaseEvent.event_type` (`vidur/events/base_event.py:32`) returns `None`, so every trace event has `event_type: null`. Ordering is fine because `__lt__` uses `_event_type`.
- Evidence: `replication/results/trace_fix/{before,after}.log`.

## 2. Scheduler QPS sweep (2026-11-28)

Spoiler: this entry answers the "predict first" question.

- Setup: README command (Llama-3-8B, 1x A100, `splitwise_conv.csv`, 512 Poisson requests, 16k predictor flags). Batch cap 512 for all. Sarathi chunk 512. QPS 3, 4.5, 6, 7. Runner: `replication/qps_sweep.py`. Plot: `replication/plot_sweep.py`.
- Metrics: P90 TTFT = `prefill_e2e_time`. P99 TBT = per-token `decode_token_execution_plus_preemption_time` (needs `--metrics_config_store_token_completion_metrics`).
- Setting change: vLLM `max_tokens_in_batch` raised from 4096 to 16384. With 4096, any prompt over 4096 tokens (8% of this trace) never fits and blocks the queue (`vllm_replica_scheduler.py:82-84`).
- Figure: `replication/results/qps_sweep/ttft_tbt_vs_qps.png`. Table: `replication/results/qps_sweep/summary.csv`.

At 6 QPS, Sarathi has the lowest P99 TBT: 58 ms. Orca has 383 ms (6.6x) and vLLM 1,052 ms (18x).

1. Sarathi TBT stays at 50-58 ms at every load. Each iteration holds the running decodes plus at most 512 prefill tokens (`sarathi_replica_scheduler.py:77-80`, `96-181`), so no token waits behind a long prompt.
2. vLLM TBT grows from 213 ms to 2.36 s. It runs a prefill-only batch whenever a queued request fits (`vllm_replica_scheduler.py:73-100`) and runs decodes only when none fit (`:105-126`). Its per-token P99 (1.05 s) is twice its P99 batch time (0.50 s), because a decode can wait through several prefill batches in a row.
3. vLLM wins on TTFT (0.86 s P90 at 6 QPS against 1.25 s for Sarathi). Prefill-first means a new prompt never waits for decodes and is never split into chunks.
4. Orca TTFT jumps past 4.5 QPS (24.7 s P90 at 6 QPS). It reserves 1,024 KV blocks (16,384 tokens, 2 GiB) per request up front (`orca_replica_scheduler.py:41,46`, `base_replica_scheduler.py:34-36`). So about 29 requests fit at once (`memory_planner.py:28-48`), and the median batch size stays at 29.
5. Orca TBT flattens at 383 ms. Whole prompts join the decodes with no token cap (`orca_replica_scheduler.py:37-48`). Once the batch is pinned at 29 requests, the queue grows but the worst batch stops growing.

Run notes:
- The first wave crashed in 5 of 12 runs. plotly's PNG export (kaleido, headless Chrome) raised `Couldn't close or kill browser subprocess` with 3 runs in parallel. The simulation had finished, but output writing stopped before the token CSVs. I reran those 5 with `--no-metrics_config_store_plots`. The broken outputs are in `qps_sweep/_failed/`.
- The first Orca runs took 20-25 min, and almost all of it was predictor setup. For Orca, `sklearn_execution_time_predictor.py:57-61` sets the token range to 16,384 x 512. That changes the cache key (`_get_model_hash`, line 281), so Orca retrained every model and rebuilt every prediction table. The simulation loop took 2 s.
