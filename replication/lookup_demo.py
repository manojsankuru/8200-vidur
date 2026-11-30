import atexit
import os
import sys

TOKEN_OPS = [
    "attn_pre_proj",
    "attn_post_proj",
    "mlp_up_proj",
    "mlp_down_proj",
    "mlp_act",
    "attn_rope",
    "input_layernorm",
    "post_attention_layernorm",
    "add",
]


def main() -> None:
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "replication/results/phase1/lookup_demo"
    sys.argv = [
        "vidur.main",
        "--replica_config_model_name", "meta-llama/Llama-2-7b-hf",
        "--replica_config_device", "a100",
        "--metrics_config_output_dir", out_dir,
    ]
    sys.path.insert(0, os.getcwd())
    from vidur.config import SimulationConfig
    from vidur.entities import Batch, Request
    from vidur.simulator import Simulator

    sim = Simulator(SimulationConfig.create_from_cli_args())
    atexit.unregister(sim._write_output)
    predictor = sim.scheduler.get_replica_scheduler(0).get_replica_stage_scheduler(0)._execution_time_predictor
    tables = predictor._predictions

    new_prompt = Request(arrived_at=0.0, num_prefill_tokens=300, num_decode_tokens=5)
    decoding = Request(arrived_at=0.0, num_prefill_tokens=100, num_decode_tokens=5, num_processed_tokens=100)
    decoding._is_prefill_complete = True
    batch = Batch(0, [new_prompt, decoding], [300, 1])

    print("INPUT BATCH")
    print("  rA: new prompt, 300 tokens to process, 0 tokens already in KV cache")
    print("  rB: decoding, 1 token to process, 100 tokens already in KV cache")

    print("\nSTEP 1  total tokens, rounded up to a multiple of 8   (vidur/entities/batch.py:49)")
    print(f"  300 + 1 = {batch._total_num_tokens}  ->  key ({batch._total_num_tokens_rounded},)")

    print("\nSTEP 2  token-level ops: one dict lookup each   (sklearn_execution_time_predictor.py:783-827)")
    token_ms = 0.0
    for op in TOKEN_OPS:
        value = tables[op][(batch._total_num_tokens_rounded,)]
        token_ms += value
        print(f"  tables['{op}'][(304,)]".ljust(48) + f"= {value:.4f} ms")
    kv_save = tables["attn_kv_cache_save"][(batch._total_num_tokens,)]
    print(f"  tables['attn_kv_cache_save'][(301,)]".ljust(48) + f"= {kv_save:.4f} ms   <- exact count, not rounded (line 829-834)")
    print(f"  same entry for 297..304 tokens? mlp_up_proj[(304,)] is used for all of them")

    print("\nSTEP 3  prefill attention key   (lines 754-779 build it, 852-868 look it up)")
    prefill_params = predictor._get_batch_prefill_attention_params(batch)
    kv, chunk = prefill_params[0]
    prefill_key = (kv, chunk ** 2)
    prefill_ms = tables["attn_prefill"][prefill_key]
    print(f"  rA: KV 0 rounded up to 64 -> {kv}, chunk {chunk}")
    print(f"  key = (total KV, chunk squared) = {prefill_key}")
    print(f"  tables['attn_prefill'][{prefill_key}] = {prefill_ms:.4f} ms")

    print("\nSTEP 4  decode attention key   (lines 725-751 build it, 836-850 look it up)")
    decode_key = predictor._get_batch_decode_attention_params(batch)
    decode_ms = tables["attn_decode"][decode_key]
    print(f"  rB: KV 100, mean over 1 decode = 100, rounded up to 64 -> {decode_key[1]}")
    print(f"  key = (number of decodes, mean KV) = {decode_key}")
    print(f"  tables['attn_decode'][{decode_key}] = {decode_ms:.4f} ms")

    print("\nSTEP 5  add up one layer, then all layers   (vidur/entities/execution_time.py:59-85, 181-199)")
    layer_ms = token_ms + kv_save + prefill_ms + decode_ms
    layers = predictor._num_layers_per_pipeline_stage
    print(f"  one layer = {token_ms:.4f} (token ops) + {kv_save:.4f} (kv save) + {prefill_ms:.4f} (prefill) + {decode_ms:.4f} (decode) = {layer_ms:.4f} ms")
    print(f"  x {layers} layers = {layer_ms * layers:.2f} ms   (CPU overhead is skipped by default)")

    print("\nSTEP 6  the real call gives the same answer   (base_execution_time_predictor.py:32)")
    real = predictor.get_execution_time(batch, 0)
    print(f"  predictor.get_execution_time(batch, 0).total_time = {real.total_time * 1000:.2f} ms")

    print("\nSTEP 7  what the tables hold")
    for op, key_desc in (("mlp_up_proj", "tokens"), ("attn_prefill", "(KV, chunk^2)"), ("attn_decode", "(decodes, KV)")):
        keys = list(tables[op])
        print(f"  {op:12s} {len(keys):>8,} entries, key = {key_desc}, smallest {min(keys)}, largest {max(keys)}")

    print("\nSTEP 8  a batch bigger than the table")
    big = Request(arrived_at=0.0, num_prefill_tokens=5000, num_decode_tokens=5)
    try:
        predictor.get_execution_time(Batch(0, [big], [5000]), 0)
    except KeyError as error:
        print(f"  5000-token prompt -> KeyError: {error}")
        print("  The default table stops at 4096 tokens. This is why the README passes the 16384 predictor flags.")


if __name__ == "__main__":
    main()
