# Vidur setup on Windows

Python 3.10 env in `./env`. No GPU is needed. The simulator uses the profiles in `data/profiling`.

## Create the env

```sh
conda create -y -p ./env python=3.10 pip
./env/python.exe -m pip install -r requirements.txt pyyaml paretoset ray randomname
```

`replication/requirements-lock.txt` pins the exact versions that worked (Python 3.10.20, numpy 2.2.6, pandas 2.3.3, scikit-learn 1.7.2, ray 2.60.1, wandb 0.31.2).

## Turn off wandb

```sh
export WANDB_MODE=disabled          # Git Bash
$env:WANDB_MODE = "disabled"        # PowerShell
```

## Smoke test

```sh
./env/python.exe -m vidur.main --metrics_config_output_dir simulator_output
```

Default run: Llama-2-7B, 1x A100, Sarathi scheduler, 128 synthetic requests.
The first run took 3.6 min. About 2.5 min of that trains the random-forest runtime models. They are cached in `./cache` (gitignored), so later runs with the same model, GPU, and TP skip it.

## README example

Run the long command from the README (Llama-3-8B, `splitwise_conv.csv`, 6.45 QPS) with
`--metrics_config_output_dir replication/results/readme_example`.
Output: `request_metrics.csv`, `plots/*.csv|png`, `chrome_trace.json`, `config.json`.

## Known issues for later phases

- The capacity search (`vidur/config_optimizer/config_explorer`) calls `nice`, `taskset`, and bare `python`. Patched for Windows in `capacity_search.py` and `ray_utils.py`.
- The search passed `--synthetic_request_generator_config_max_tokens`, which `vidur.main` rejects. Removed in `config/config.py`.
- The search never set `replica_config_network_device`, so H100 runs used the A100 network profile. Added an optional `network_device` field per cluster.
- `vidur/config_optimizer/analyzer/stats_extractor.py` reads the old flat `config.yml`. Runs now write nested `config.json`. `replication/analyze_search.py` is a replacement (not yet tested).
- The paper's Chat-1M and BWB-4K traces are not in the repo. Only Arxiv-4K is. `replication/build_traces.py` rebuilds them (not yet tested). It needs a Hugging Face login with the `lmsys/lmsys-chat-1m` license accepted, and the BWB Google Drive download.
