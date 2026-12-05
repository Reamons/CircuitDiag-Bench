"""
CircuitDiag-Bench Real LLM Evaluation Runner
Evaluates 4 real open-source instruction-tuned LLMs across 3 distinct labs
(Alibaba Qwen2.5 & Qwen3, IBM Granite-4.0, Hugging Face SmolLM2) on the local
CUDA GPU across all 60 physics-verified test cases using deterministic batched
greedy decoding.
"""

import argparse
import gc
import json
import os
import sys
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from eval.evaluator import SYSTEM_PROMPT, format_prompt, evaluate_single, compute_metrics

DATASET_PATH = os.path.join(ROOT_DIR, "data", "circuitdiag_dataset.json")
RESULTS_DIR = os.path.join(ROOT_DIR, "eval", "results")

MODELS = [
    {
        "slug": "qwen2.5_0.5b_instruct",
        "display_name": "Qwen2.5-0.5B-Instruct",
        "org": "Alibaba (Qwen2.5)",
        "params": "0.5B",
        "hf_id": "Qwen/Qwen2.5-0.5B-Instruct",
    },
    {
        "slug": "qwen2.5_1.5b_instruct",
        "display_name": "Qwen2.5-1.5B-Instruct",
        "org": "Alibaba (Qwen2.5)",
        "params": "1.5B",
        "hf_id": "Qwen/Qwen2.5-1.5B-Instruct",
    },
    {
        "slug": "qwen3_0.6b",
        "display_name": "Qwen3-0.6B",
        "org": "Alibaba (Qwen3)",
        "params": "0.6B",
        "hf_id": "Qwen/Qwen3-0.6B",
    },
    {
        "slug": "granite_4.0_350m",
        "display_name": "Granite-4.0-350M",
        "org": "IBM (Granite)",
        "params": "350M",
        "hf_id": "ibm-granite/granite-4.0-350m",
    },
    {
        "slug": "smollm2_360m_instruct",
        "display_name": "SmolLM2-360M-Instruct",
        "org": "Hugging Face",
        "params": "360M",
        "hf_id": "HuggingFaceTB/SmolLM2-360M-Instruct",
    },
]


def build_prompt(tokenizer, item):
    user_prompt = format_prompt(item)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template is not None:
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
    return f"{SYSTEM_PROMPT}\n\n{user_prompt}\n\nAssistant:\n"


def run_model_on_dataset(model_cfg, dataset, batch_size=10, max_new_tokens=120):
    hf_id = model_cfg["hf_id"]
    slug = model_cfg["slug"]
    out_path = os.path.join(RESULTS_DIR, f"model_results_{slug}.json")

    print("\n" + "=" * 75, flush=True)
    print(f"Loading model: {model_cfg['display_name']} ({hf_id})", flush=True)
    print("=" * 75, flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    t_load = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(hf_id)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(hf_id, dtype=dtype).to(device)
    model.eval()
    print(f"Loaded on {device} ({dtype}) in {time.perf_counter() - t_load:.1f}s", flush=True)

    records = []
    t_start_all = time.perf_counter()

    for start in range(0, len(dataset), batch_size):
        batch_items = dataset[start : start + batch_size]
        prompts = [build_prompt(tokenizer, it) for it in batch_items]

        inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
        input_len = inputs["input_ids"].shape[1]

        t0 = time.perf_counter()
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        batch_elapsed = time.perf_counter() - t0
        per_item_latency = batch_elapsed / len(batch_items)

        for j, it in enumerate(batch_items):
            gen_ids = output_ids[j][input_len:]
            resp_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            rec = evaluate_single(it, resp_text, latency_s=per_item_latency)
            records.append(rec)

        done_n = len(records)
        running_acc = sum(1 for r in records if r["is_correct"]) / done_n * 100.0
        print(
            f"  Batch [{done_n:02d}/{len(dataset)}] done in {batch_elapsed:.2f}s "
            f"({per_item_latency:.2f}s/item) | running_acc = {running_acc:.1f}%",
            flush=True,
        )

    total_time = time.perf_counter() - t_start_all
    metrics = compute_metrics(records)
    metrics["total_eval_time_s"] = round(total_time, 2)

    payload = {
        "model": model_cfg,
        "decoding": {
            "do_sample": False,
            "batch_size": batch_size,
            "max_new_tokens": max_new_tokens,
            "dtype": str(dtype),
            "device": torch.cuda.get_device_name(0) if device == "cuda" else "CPU",
        },
        "metrics": metrics,
        "records": records,
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(
        f"--> Finished {model_cfg['display_name']}: "
        f"Accuracy = {metrics['accuracy']:.2f}% ({metrics['correct_count']}/{metrics['total_items']}), "
        f"Format Compliance = {metrics['format_compliance']:.1f}%, "
        f"Time = {total_time:.1f}s",
        flush=True,
    )

    del model
    del tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return payload


def rebuild_summary():
    summary = {}
    for cfg in MODELS:
        slug = cfg["slug"]
        out_path = os.path.join(RESULTS_DIR, f"model_results_{slug}.json")
        if os.path.exists(out_path):
            with open(out_path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            summary[slug] = {
                "display_name": cfg["display_name"],
                "org": cfg["org"],
                "params": cfg["params"],
                "hf_id": cfg["hf_id"],
                **payload["metrics"],
            }

    summary_path = os.path.join(RESULTS_DIR, "evaluation_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 75, flush=True)
    print("CURRENT CIRCUITDIAG-BENCH LEADERBOARD (REAL GPU EVALUATION)", flush=True)
    print("=" * 75, flush=True)
    ranked = sorted(summary.values(), key=lambda x: x["accuracy"], reverse=True)
    for rank, m in enumerate(ranked, start=1):
        print(
            f"  #{rank} {m['display_name']:<25} | Acc: {m['accuracy']:5.2f}% "
            f"({m['correct_count']:2d}/60) | Easy: {m['difficulty_accuracy']['Easy']:5.1f}% "
            f"| Med: {m['difficulty_accuracy']['Medium']:5.1f}% "
            f"| Hard: {m['difficulty_accuracy']['Hard']:5.1f}%",
            flush=True,
        )
    print(f"Saved summary -> {summary_path}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=None, help="Specific model slug to run")
    parser.add_argument("--force", action="store_true", help="Re-run even if results exist")
    parser.add_argument("--batch-size", type=int, default=10, help="Inference batch size")
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    targets = [m for m in MODELS if args.model is None or m["slug"] == args.model]
    if not targets:
        raise ValueError(f"Unknown model slug: {args.model}. Valid: {[m['slug'] for m in MODELS]}")

    for cfg in targets:
        out_path = os.path.join(RESULTS_DIR, f"model_results_{cfg['slug']}.json")
        if os.path.exists(out_path) and not args.force:
            print(f"[SKIP] Already evaluated {cfg['display_name']}.", flush=True)
        else:
            run_model_on_dataset(cfg, dataset, batch_size=args.batch_size)
        rebuild_summary()


if __name__ == "__main__":
    main()
