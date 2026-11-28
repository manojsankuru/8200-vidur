import argparse
from itertools import accumulate
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer, PreTrainedTokenizerBase

TOKENIZER = "hf-internal-testing/llama-tokenizer"
MAX_TOTAL_TOKENS = 4096
OUT_DIR = Path("data/processed_traces")


def count_tokens(tokenizer: PreTrainedTokenizerBase, texts: list[str]) -> list[int]:
    return [len(ids) for ids in tokenizer(texts, add_special_tokens=False)["input_ids"]]


def finish(rows: list[tuple[int, int]], name: str) -> None:
    df = pd.DataFrame(rows, columns=["num_prefill_tokens", "num_decode_tokens"])
    df = df[(df.num_prefill_tokens > 0) & (df.num_decode_tokens > 0)]
    df["num_total_tokens"] = df.num_prefill_tokens + df.num_decode_tokens
    df["pd_ratio"] = df.num_prefill_tokens / df.num_decode_tokens
    df.to_csv(OUT_DIR / f"{name}_stats_llama2_tokenizer.csv", index=False)
    capped = df[df.num_total_tokens <= MAX_TOTAL_TOKENS]
    capped.to_csv(OUT_DIR / f"{name}_stats_llama2_tokenizer_filtered_v2.csv", index=False)
    for label, frame in (("full", df), ("4k", capped)):
        p, d = frame.num_prefill_tokens, frame.num_decode_tokens
        print(
            f"{name} {label}: n={len(frame)} "
            f"P mean/med/p90={p.mean():.0f}/{p.median():.0f}/{p.quantile(0.9):.0f} "
            f"D mean/med/p90={d.mean():.0f}/{d.median():.0f}/{d.quantile(0.9):.0f} "
            f"P:D med={frame.pd_ratio.median():.2f}"
        )


def build_chat(tokenizer: PreTrainedTokenizerBase) -> None:
    from datasets import load_dataset

    dataset = load_dataset("lmsys/lmsys-chat-1m", split="train")
    rows: list[tuple[int, int]] = []
    for batch in dataset.iter(batch_size=2000):
        for conversation in batch["conversation"]:
            lengths = count_tokens(tokenizer, [turn["content"] or "" for turn in conversation])
            history = [0, *accumulate(lengths)]
            for i, turn in enumerate(conversation):
                if turn["role"] == "assistant" and i > 0:
                    rows.append((history[i], lengths[i]))
    finish(rows, "lmsys_chat_1m_conversation")


def build_bwb(tokenizer: PreTrainedTokenizerBase, bwb_dir: Path) -> None:
    rows: list[tuple[int, int]] = []
    for zh_file in sorted(bwb_dir.rglob("*chs_re*")):
        en_candidates = [
            p for p in zh_file.parent.iterdir()
            if p.name.startswith(zh_file.name.split("chs_re")[0])
            and ("enu_re" in p.name or "ref_re" in p.name)
        ]
        if not en_candidates:
            continue
        zh = zh_file.read_text(encoding="utf-8")
        en = en_candidates[0].read_text(encoding="utf-8")
        p, d = count_tokens(tokenizer, [zh, en])
        rows.append((p, d))
    finish(rows, "bwb")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", choices=["chat", "bwb"])
    parser.add_argument("--bwb-dir", type=Path)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)
    tokenizer.model_max_length = 10**9
    if args.trace == "chat":
        build_chat(tokenizer)
    else:
        build_bwb(tokenizer, args.bwb_dir)


if __name__ == "__main__":
    main()
