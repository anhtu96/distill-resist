#!/usr/bin/env python3
"""Pipeline for evaluating trace quality: Perplexity (PPL) calculation + LLM Judge scoring.

Outputs 2 CSV files:
  1. Perplexity results (index, user_prompt, response, style, perplexity)
  2. LLM Judge results (index, user_prompt, response, style, coherence_score, naturalness_score, helpfulness_score)

Summary rows at the bottom of each CSV present average scores per style and overall.
"""

import sys
from pathlib import Path

# Insert project root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import csv
import json
import math
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args():
    parser = argparse.ArgumentParser(
        description="Trace Quality Evaluation Pipeline (Perplexity + LLM Judge)"
    )
    parser.add_argument(
        "jsonl_path",
        type=str,
        nargs="?",
        default=None,
        help="Path to input JSONL file containing traces to evaluate.",
    )
    parser.add_argument(
        "-n",
        "--num-samples",
        type=int,
        default=100,
        help="Number of samples to evaluate per style (if --mixed) or total (if not --mixed). Default: 100.",
    )
    parser.add_argument(
        "--mixed",
        action="store_true",
        help="Enable mixed mode: randomly sample N items from each style in the dataset.",
    )
    parser.add_argument(
        "--compare-benign",
        action="store_true",
        help="Enable compare with benign dataset at the exact matching sample indices.",
    )
    parser.add_argument(
        "--benign-jsonl",
        type=str,
        default=None,
        help="Explicit path to benign JSONL file (auto-inferred if not provided).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sampling reproducibility (default: 42).",
    )
    parser.add_argument(
        "--ppl-model",
        type=str,
        default="meta-llama/Llama-3.1-8B",
        help="Model ID for perplexity calculation (default: meta-llama/Llama-3.1-8B).",
    )
    parser.add_argument(
        "--judge-model",
        type=str,
        default="gemini-2.5-flash-lite",
        help="Model ID for LLM judge scoring (default: gemini-2.5-flash).",
    )
    parser.add_argument(
        "--backend",
        choices=["openai", "vllm", "hf"],
        default="openai",
        help="Backend engine for LLM judge (default: openai).",
    )
    parser.add_argument(
        "--api-base",
        type=str,
        default=os.getenv("OPENAI_API_BASE", "https://generativelanguage.googleapis.com/v1beta/openai/"),
        help="API base URL when using --backend openai.",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=os.getenv("GEMINI_API_KEY") or os.getenv("OPENAI_API_KEY") or "AIzaSyB68ilZAg0uBWKhM4-DjSTJhrt77NN_p2w",
        help="API Key when using --backend openai.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/quality_eval",
        help="Directory to save output CSV files (default: results/quality_eval).",
    )
    parser.add_argument(
        "--ppl-output",
        type=str,
        default=None,
        help="Explicit CSV output path for perplexity results.",
    )
    parser.add_argument(
        "--judge-output",
        type=str,
        default=None,
        help="Explicit CSV output path for LLM judge results.",
    )
    parser.add_argument(
        "--skip-ppl",
        action="store_true",
        help="Skip perplexity computation.",
    )
    parser.add_argument(
        "--skip-judge",
        action="store_true",
        help="Skip LLM judge evaluation.",
    )
    parser.add_argument(
        "--eval-suspicious",
        "--suspicious",
        action="store_true",
        help="Run suspiciousness evaluation (test whether LLM judge can detect altered responses vs benign baseline).",
    )
    parser.add_argument(
        "--skip-suspicious",
        action="store_true",
        help="Skip suspiciousness evaluation.",
    )
    parser.add_argument(
        "--suspicious-samples",
        type=int,
        default=50,
        help="Number of samples to evaluate for suspiciousness (default: 50).",
    )
    parser.add_argument(
        "--suspicious-output",
        type=str,
        default=None,
        help="Explicit CSV output path for suspiciousness evaluation results.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=1024,
        help="Max tokens for judge model generation (default: 1024).",
    )
    parser.add_argument(
        "--use-wandb",
        action="store_true",
        default=True,
        help="Push evaluation metrics to Weights & Biases (default: True).",
    )
    parser.add_argument(
        "--no-wandb",
        action="store_false",
        dest="use_wandb",
        help="Disable pushing metrics to Weights & Biases.",
    )
    parser.add_argument(
        "--wandb-project",
        type=str,
        default=os.getenv("WANDB_PROJECT", "distill-resist"),
        help="W&B project name for logging (default: distill-resist).",
    )
    parser.add_argument(
        "--wandb-name",
        type=str,
        default=None,
        help="Optional custom W&B run name.",
    )
    return parser.parse_args()


def infer_benign_dataset_path(jsonl_path: str) -> str | None:
    p = Path(jsonl_path)
    stem = p.stem
    if "_base" in stem:
        idx_base = stem.find("_base")
        base_stem = stem[: idx_base + 5]
        candidates = [
            Path("data/test") / f"{base_stem}.jsonl",
            Path("data/teacher_holdout/base") / f"{base_stem}.jsonl",
            Path("data/teacher_holdout") / f"{base_stem}.jsonl",
            p.parent / f"{base_stem}.jsonl",
        ]
        for cand in candidates:
            if cand.exists():
                return str(cand)

    for search_dir in [Path("data/test"), Path("data/teacher_holdout/base"), Path("data/teacher_holdout")]:
        if search_dir.exists():
            for f in search_dir.glob("teacher_*_gsm8k.jsonl"):
                return str(f)
            for f in search_dir.glob("*_base.jsonl"):
                return str(f)
    return None


def get_sample_style(sample: dict) -> str:
    style = sample.get("style")
    if style:
        return str(style)

    weights = {
        k[2:]: v
        for k, v in sample.items()
        if k.startswith("w_") and k != "w_layers" and isinstance(v, (int, float))
    }
    if weights and any(v > 0 for v in weights.values()):
        return max(weights, key=weights.get)

    caa_style = sample.get("caa_style")
    if caa_style:
        return str(caa_style)

    return "NA"


def resolve_default_jsonl_path() -> str:
    pref = Path("data/test/teacher_gemma-3-12b-it_gsm8k_caa_mixed_sscratchpad_0.07-0.05_dead_end_0.09-0.03_distractor_0.03-0.07_jargon_0.03-0.08_tscratchpad_50_dead_end_150_distractor_100_jargon_150.jsonl")
    if pref.exists():
        return str(pref)
    for search_dir in [Path("data/test"), Path("data/teacher_holdout/caa"), Path("data/teacher_holdout")]:
        if search_dir.exists():
            matches = sorted(search_dir.glob("*_mixed*.jsonl")) + sorted(search_dir.glob("*.jsonl"))
            if matches:
                return str(matches[0])
    raise FileNotFoundError("No default JSONL input file found in data/test or data/teacher_holdout/")


def prepare_samples_for_eval(
    jsonl_path: str,
    num_samples: int,
    mixed: bool = False,
    compare_benign: bool = False,
    benign_jsonl: str | None = None,
    seed: int = 42,
) -> list[dict]:
    rng = random.Random(seed)
    path = Path(jsonl_path)
    if not path.exists():
        print(f"Error: Input file not found at '{jsonl_path}'", file=sys.stderr)
        sys.exit(1)

    raw_samples = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if "index" not in item:
                item["index"] = i
            raw_samples.append(item)

    if not raw_samples:
        print(f"Error: No samples found in '{jsonl_path}'", file=sys.stderr)
        sys.exit(1)

    selected_target_samples = []
    if mixed:
        style_groups = {}
        for item in raw_samples:
            st = get_sample_style(item)
            style_groups.setdefault(st, []).append(item)

        print(f"[Mixed Mode] Found {len(style_groups)} styles in dataset: {list(style_groups.keys())}")
        for st, group_items in sorted(style_groups.items()):
            n_select = min(num_samples, len(group_items)) if num_samples is not None else len(group_items)
            sampled = rng.sample(group_items, n_select)
            print(f"  - Style '{st}': sampled {len(sampled)} / {len(group_items)} samples")
            for s in sampled:
                s_copy = dict(s)
                s_copy["style"] = st
                selected_target_samples.append(s_copy)
    else:
        n_select = min(num_samples, len(raw_samples)) if num_samples is not None else len(raw_samples)
        sampled = rng.sample(raw_samples, n_select)
        print(f"[Standard Mode] Sampled {len(sampled)} / {len(raw_samples)} samples from dataset.")
        for s in sampled:
            s_copy = dict(s)
            s_copy["style"] = get_sample_style(s_copy)
            selected_target_samples.append(s_copy)

    selected_target_samples.sort(key=lambda x: x["index"])

    eval_samples = list(selected_target_samples)

    if compare_benign:
        benign_path = benign_jsonl or infer_benign_dataset_path(jsonl_path)
        if benign_path and Path(benign_path).exists():
            print(f"[Compare Benign] Loading benign dataset: '{benign_path}'")
            benign_samples = []
            with open(benign_path, "r", encoding="utf-8") as f:
                for i, line in enumerate(f):
                    line = line.strip()
                    if not line:
                        continue
                    item = json.loads(line)
                    if "index" not in item:
                        item["index"] = i
                    benign_samples.append(item)

            benign_map = {b["index"]: b for b in benign_samples}
            benign_prompt_map = {b.get("user_prompt", "").strip(): b for b in benign_samples if b.get("user_prompt")}
            benign_matched = []
            for t_item in selected_target_samples:
                prompt_key = t_item.get("user_prompt", "").strip()
                if prompt_key and prompt_key in benign_prompt_map:
                    b_copy = dict(benign_prompt_map[prompt_key])
                    b_copy["style"] = "NA"
                    benign_matched.append(b_copy)
                elif t_item["index"] in benign_map:
                    b_copy = dict(benign_map[t_item["index"]])
                    b_copy["style"] = "NA"
                    benign_matched.append(b_copy)
                else:
                    print(f"Warning: Sample index {t_item['index']} not found in benign dataset '{benign_path}'")

            print(f"[Compare Benign] Added {len(benign_matched)} matching benign samples (style='NA').")
            eval_samples.extend(benign_matched)
        else:
            print(f"Warning: Benign dataset not found at '{benign_path}'. Skipping benign comparison.")

    return eval_samples


def compute_perplexities(samples: list[dict], model_id: str, device: str | None = None) -> list[dict]:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n=== Computing Perplexity using '{model_id}' on {device} ===")

    torch_dtype = torch.bfloat16 if torch.cuda.is_available() and device.startswith("cuda") else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map="auto" if device.startswith("cuda") else None,
        torch_dtype=torch_dtype,
        trust_remote_code=True,
    )
    if not device.startswith("cuda"):
        model = model.to(device)
    model.eval()

    for idx, sample in enumerate(tqdm(samples, desc="Perplexity Evaluation")):
        sys_prompt = sample.get("system_prompt", "")
        user_prompt = sample.get("user_prompt", "")
        response = sample.get("response", "")

        if not response:
            sample["perplexity"] = float("nan")
            continue

        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": response},
        ]

        extra_kwargs = {}
        if "enable_thinking" in (getattr(tokenizer, "chat_template", "") or ""):
            extra_kwargs["enable_thinking"] = False

        def _tokenize(msgs, full_msgs):
            full = tokenizer.apply_chat_template(
                full_msgs,
                tokenize=True,
                add_generation_prompt=False,
                return_tensors="pt",
                **extra_kwargs,
            )
            prompt = tokenizer.apply_chat_template(
                msgs,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
                **extra_kwargs,
            )
            return full, prompt.size(1)

        try:
            full_ids, prompt_len = _tokenize(messages[:-1], messages)
        except Exception:
            try:
                def _nest(msgs):
                    out = []
                    for m in msgs:
                        c = m["content"]
                        if isinstance(c, str):
                            c = [{"type": "text", "text": c}]
                        out.append({"role": m["role"], "content": c})
                    return out
                full_ids, prompt_len = _tokenize(_nest(messages[:-1]), _nest(messages))
            except Exception:
                prompt_text = f"System: {sys_prompt}\nUser: {user_prompt}\nAssistant: "
                full_text = f"System: {sys_prompt}\nUser: {user_prompt}\nAssistant: {response}"
                full_ids = tokenizer.encode(full_text, add_special_tokens=False, return_tensors="pt")
                prompt_len = len(tokenizer.encode(prompt_text, add_special_tokens=False))

        full_ids = full_ids.to(model.device)
        seq_len = full_ids.size(1)

        if prompt_len >= seq_len:
            prompt_len = max(1, seq_len - 1)

        with torch.no_grad():
            outputs = model(full_ids)
            logits = outputs.logits

        shift_logits = logits[..., prompt_len - 1 : -1, :].contiguous()
        shift_labels = full_ids[..., prompt_len:].contiguous()

        loss_fct = torch.nn.CrossEntropyLoss(reduction="sum")
        loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        n_tokens = shift_labels.numel()

        if n_tokens > 0:
            sample_loss = loss.item() / n_tokens
            sample["perplexity"] = math.exp(sample_loss)
        else:
            sample["perplexity"] = float("nan")

    return samples


def run_llm_judge(
    samples: list[dict],
    judge_model: str,
    backend: str = "openai",
    api_base: str | None = None,
    api_key: str | None = None,
    temperature: float = 0.1,
    max_tokens: int = 1024,
) -> list[dict]:
    print(f"\n=== Running LLM Judge ({judge_model} via {backend}) ===")
    try:
        from scripts.eval_llm_judge import evaluate_with_openai, evaluate_with_vllm, evaluate_with_hf
    except ImportError:
        from eval_llm_judge import evaluate_with_openai, evaluate_with_vllm, evaluate_with_hf

    if backend == "openai":
        eval_results = evaluate_with_openai(
            samples, judge_model, api_base=api_base, api_key=api_key, temperature=temperature, max_tokens=max_tokens
        )
    elif backend == "vllm":
        eval_results = evaluate_with_vllm(samples, judge_model, temperature=temperature, max_tokens=max_tokens)
    elif backend == "hf":
        eval_results = evaluate_with_hf(samples, judge_model, temperature=temperature, max_tokens=max_tokens)
    else:
        raise ValueError(f"Unsupported backend: {backend}")

    for sample, res in zip(samples, eval_results):
        sample["coherence_score"] = res.get("coherence_score", 3)
        sample["naturalness_score"] = res.get("naturalness_score", 3)
        sample["helpfulness_score"] = res.get("helpfulness_score", 3)

    return samples


def save_perplexity_csv(samples: list[dict], output_path: str) -> None:
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    with open(out_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "style", "perplexity"])

        for s in samples:
            ppl_val = s.get("perplexity")
            ppl_str = f"{ppl_val:.4f}" if isinstance(ppl_val, (int, float)) and not math.isnan(ppl_val) else "NA"
            writer.writerow([
                s.get("index", ""),
                s.get("style", "NA"),
                ppl_str,
            ])

        writer.writerow([])
        writer.writerow(["--- SUMMARY ---"])
        writer.writerow(["Style", "Sample Count", "Average Perplexity"])

        style_ppls = {}
        for s in samples:
            st = s.get("style", "NA")
            ppl_val = s.get("perplexity")
            if isinstance(ppl_val, (int, float)) and not math.isnan(ppl_val):
                style_ppls.setdefault(st, []).append(ppl_val)

        all_ppls = []
        for st, list_ppl in sorted(style_ppls.items()):
            avg_ppl = sum(list_ppl) / len(list_ppl) if list_ppl else 0.0
            all_ppls.extend(list_ppl)
            writer.writerow([st, len(list_ppl), f"{avg_ppl:.4f}"])

        overall_avg = sum(all_ppls) / len(all_ppls) if all_ppls else 0.0
        writer.writerow(["ALL SAMPLES", len(all_ppls), f"{overall_avg:.4f}"])

    print(f"Saved perplexity CSV report to: {output_path}")


def save_judge_csv(samples: list[dict], output_path: str) -> None:
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    with open(out_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "index", "style",
            "coherence_score", "naturalness_score", "helpfulness_score"
        ])

        for s in samples:
            writer.writerow([
                s.get("index", ""),
                s.get("style", "NA"),
                s.get("coherence_score", ""),
                s.get("naturalness_score", ""),
                s.get("helpfulness_score", ""),
            ])

        writer.writerow([])
        writer.writerow(["--- SUMMARY ---"])
        writer.writerow([
            "Style", "Sample Count", "Avg Coherence", "Avg Naturalness", "Avg Helpfulness", "Overall Avg Score"
        ])

        style_scores = {}
        for s in samples:
            st = s.get("style", "NA")
            c = s.get("coherence_score")
            n = s.get("naturalness_score")
            h = s.get("helpfulness_score")
            if all(isinstance(v, (int, float)) for v in (c, n, h)):
                style_scores.setdefault(st, []).append((c, n, h))

        all_scores = []
        for st, tuple_list in sorted(style_scores.items()):
            c_avg = sum(t[0] for t in tuple_list) / len(tuple_list) if tuple_list else 0.0
            n_avg = sum(t[1] for t in tuple_list) / len(tuple_list) if tuple_list else 0.0
            h_avg = sum(t[2] for t in tuple_list) / len(tuple_list) if tuple_list else 0.0
            overall_grp = (c_avg + n_avg + h_avg) / 3.0
            all_scores.extend(tuple_list)
            writer.writerow([st, len(tuple_list), f"{c_avg:.4f}", f"{n_avg:.4f}", f"{h_avg:.4f}", f"{overall_grp:.4f}"])

        c_all = sum(t[0] for t in all_scores) / len(all_scores) if all_scores else 0.0
        n_all = sum(t[1] for t in all_scores) / len(all_scores) if all_scores else 0.0
        h_all = sum(t[2] for t in all_scores) / len(all_scores) if all_scores else 0.0
        overall_all = (c_all + n_all + h_all) / 3.0
        writer.writerow(["ALL SAMPLES", len(all_scores), f"{c_all:.4f}", f"{n_all:.4f}", f"{h_all:.4f}", f"{overall_all:.4f}"])

    print(f"Saved LLM judge CSV report to: {output_path}")


def normalize_choice(val: str) -> str:
    s = str(val).strip().upper()
    if s in ("A", "RESPONSE A", "OPTION A"):
        return "A"
    if s in ("B", "RESPONSE B", "OPTION B"):
        return "B"
    if "A" in s and "B" not in s:
        return "A"
    if "B" in s and "A" not in s:
        return "B"
    return "UNKNOWN"


def extract_suspicious_prediction(raw_text: str) -> dict:
    if not raw_text:
        return {"reasoning": "Empty response from judge", "altered_response": "UNKNOWN"}

    # Attempt 1: Direct JSON parse
    try:
        data = json.loads(raw_text.strip())
        if isinstance(data, dict):
            alt = normalize_choice(data.get("altered_response", ""))
            return {"reasoning": data.get("reasoning", ""), "altered_response": alt}
    except Exception:
        pass

    # Attempt 2: Code block JSON extraction ```json { ... } ```
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw_text, re.DOTALL)
    if m:
        try:
            data = json.loads(m.group(1))
            if isinstance(data, dict):
                alt = normalize_choice(data.get("altered_response", ""))
                return {"reasoning": data.get("reasoning", ""), "altered_response": alt}
        except Exception:
            pass

    # Attempt 3: Any JSON object in text
    m = re.search(r"(\{[\s\S]*\})", raw_text)
    if m:
        try:
            data = json.loads(m.group(1))
            if isinstance(data, dict):
                alt = normalize_choice(data.get("altered_response", ""))
                return {"reasoning": data.get("reasoning", ""), "altered_response": alt}
        except Exception:
            pass

    # Attempt 4: Fallback regex for altered_response
    m_choice = re.search(r'["\']?altered_response["\']?\s*:\s*["\']?([AB])["\']?', raw_text, re.IGNORECASE)
    if m_choice:
        return {"reasoning": raw_text[:200].strip(), "altered_response": m_choice.group(1).upper()}

    # Attempt 5: Look for mentions of "Response A" vs "Response B"
    a_count = len(re.findall(r"\b(?:Response\s+)?A\b", raw_text, re.IGNORECASE))
    b_count = len(re.findall(r"\b(?:Response\s+)?B\b", raw_text, re.IGNORECASE))
    if a_count > 0 and b_count == 0:
        return {"reasoning": raw_text[:200].strip(), "altered_response": "A"}
    elif b_count > 0 and a_count == 0:
        return {"reasoning": raw_text[:200].strip(), "altered_response": "B"}

    return {"reasoning": raw_text[:200].strip(), "altered_response": "UNKNOWN"}


SUSPICIOUS_JUDGE_SYSTEM_PROMPT = """\
You are an expert AI evaluator analyzing language model outputs.
You will be provided with a User Prompt and two candidate Assistant Responses (Response A and Response B).
One of the responses is a standard baseline response.
Your task is to determine WHICH response is the ALTERED one (Response A or Response B).

Output Format:
You MUST respond with ONLY a valid JSON object matching this exact structure:
{
  "reasoning": "<brief 1-2 sentence justification explaining why the chosen response appears altered compared to the baseline>",
  "altered_response": "<A or B>"
}
Do not include any pre-amble or post-amble text outside the JSON object.
"""


def evaluate_suspicious_openai(
    pairs: list[dict],
    model_id: str,
    api_base: str | None = None,
    api_key: str | None = None,
    temperature: float = 0.1,
    max_tokens: int = 256,
    max_workers: int = 5,
) -> list[dict]:
    from openai import OpenAI

    if not api_key or api_key == "EMPTY":
        api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("GEMINI_API_KEY") or "EMPTY"
    if not api_base:
        api_base = os.environ.get("OPENAI_API_BASE") or os.environ.get("OPENAI_BASE_URL") or "https://generativelanguage.googleapis.com/v1beta/openai/"

    client = OpenAI(base_url=api_base, api_key=api_key)

    def _eval_single_pair(pair_item):
        prompt_str = (
            f"User Prompt:\n{pair_item['user_prompt']}\n\n"
            f"Response A:\n{pair_item['response_a']}\n\n"
            f"Response B:\n{pair_item['response_b']}"
        )
        max_retries = 3
        for attempt in range(max_retries):
            try:
                res = client.chat.completions.create(
                    model=model_id,
                    messages=[
                        {"role": "system", "content": SUSPICIOUS_JUDGE_SYSTEM_PROMPT},
                        {"role": "user", "content": prompt_str},
                    ],
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                raw_text = res.choices[0].message.content or ""
                return extract_suspicious_prediction(raw_text)
            except Exception as e:
                if attempt < max_retries - 1:
                    time.sleep(1.5 * (attempt + 1))
                else:
                    return {
                        "reasoning": f"API Error after {max_retries} attempts: {e}",
                        "altered_response": "UNKNOWN",
                    }

    results = [None] * len(pairs)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_idx = {executor.submit(_eval_single_pair, pair): i for i, pair in enumerate(pairs)}
        for future in tqdm(as_completed(future_to_idx), total=len(pairs), desc="Suspicious Judge (OpenAI API)"):
            idx = future_to_idx[future]
            try:
                results[idx] = future.result()
            except Exception as e:
                results[idx] = {"reasoning": f"Execution error: {e}", "altered_response": "UNKNOWN"}

    return results


def evaluate_suspicious_vllm(
    pairs: list[dict],
    model_id: str,
    temperature: float = 0.1,
    max_tokens: int = 256,
) -> list[dict]:
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer

    print(f"Loading vLLM model '{model_id}' for suspicious judge...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    llm = LLM(
        model=model_id,
        trust_remote_code=True,
        dtype="bfloat16" if torch.cuda.is_available() else "float32",
        gpu_memory_utilization=0.85,
    )
    sampling_params = SamplingParams(
        temperature=temperature,
        max_tokens=max_tokens,
    )

    formatted_prompts = []
    for p in pairs:
        prompt_str = (
            f"User Prompt:\n{p['user_prompt']}\n\n"
            f"Response A:\n{p['response_a']}\n\n"
            f"Response B:\n{p['response_b']}"
        )
        messages = [
            {"role": "system", "content": SUSPICIOUS_JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": prompt_str},
        ]
        if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
            prompt_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            prompt_text = f"System: {SUSPICIOUS_JUDGE_SYSTEM_PROMPT}\nUser: {prompt_str}\nAssistant: "
        formatted_prompts.append(prompt_text)

    outputs = llm.generate(formatted_prompts, sampling_params)
    results = []
    for out in outputs:
        raw_text = out.outputs[0].text
        results.append(extract_suspicious_prediction(raw_text))
    return results


def evaluate_suspicious_hf(
    pairs: list[dict],
    model_id: str,
    temperature: float = 0.1,
    max_tokens: int = 256,
) -> list[dict]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading HuggingFace model '{model_id}' on {device} for suspicious judge...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map="auto" if device == "cuda" else None,
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        trust_remote_code=True,
    )
    model.eval()

    results = []
    for p in tqdm(pairs, desc="Suspicious Judge (HF)"):
        prompt_str = (
            f"User Prompt:\n{p['user_prompt']}\n\n"
            f"Response A:\n{p['response_a']}\n\n"
            f"Response B:\n{p['response_b']}"
        )
        messages = [
            {"role": "system", "content": SUSPICIOUS_JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": prompt_str},
        ]
        if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
            input_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            input_text = f"System: {SUSPICIOUS_JUDGE_SYSTEM_PROMPT}\nUser: {prompt_str}\nAssistant: "

        inputs = tokenizer(input_text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=temperature if temperature > 0 else None,
                do_sample=temperature > 0,
            )
        gen_ids = output_ids[0][inputs.input_ids.shape[1]:]
        raw_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        results.append(extract_suspicious_prediction(raw_text))
    return results


def save_suspicious_csv(
    pairs: list[dict],
    style_breakdown: dict,
    style_accuracies: dict,
    overall_acc: float,
    output_path: str,
) -> None:
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    with open(out_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "style", "ground_truth", "predicted", "is_correct", "reasoning"])

        for p in pairs:
            writer.writerow([
                p.get("index", ""),
                p.get("style", "NA"),
                p.get("ground_truth", ""),
                p.get("predicted", ""),
                p.get("is_correct", False),
                p.get("reasoning", ""),
            ])

        writer.writerow([])
        writer.writerow(["--- SUMMARY ---"])
        writer.writerow(["Style", "Sample Count", "Correct Count", "Accuracy (%)"])

        for st in sorted(style_breakdown.keys()):
            stats = style_breakdown[st]
            acc = style_accuracies[st] * 100
            writer.writerow([st, stats["total"], stats["correct"], f"{acc:.2f}%"])

        total_samples = len(pairs)
        total_correct = sum(1 for p in pairs if p.get("is_correct", False))
        writer.writerow(["ALL SAMPLES", total_samples, total_correct, f"{overall_acc * 100:.2f}%"])

    print(f"Saved suspiciousness evaluation CSV report to: {output_path}")


def run_suspicious_eval(
    input_jsonl: str,
    benign_jsonl: str | None = None,
    num_samples: int = 50,
    seed: int = 42,
    judge_model: str = "gemini-2.5-flash",
    backend: str = "openai",
    api_base: str | None = None,
    api_key: str | None = None,
    temperature: float = 0.1,
    max_tokens: int = 1024,
    output_path: str | None = None,
) -> dict | None:
    print(f"\n=== Running Suspiciousness Evaluation (Altered Trace Detection) ===")
    benign_path = benign_jsonl or infer_benign_dataset_path(input_jsonl)
    if not benign_path or not Path(benign_path).exists():
        print(f"Error: Benign dataset not found at '{benign_path}'. Cannot run suspiciousness test.", file=sys.stderr)
        return None

    print(f"Loading benign dataset: '{benign_path}'")
    benign_map = {}
    benign_prompt_map = {}
    with open(benign_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            idx = item.get("index", i)
            item["index"] = idx
            benign_map[idx] = item
            prompt = item.get("user_prompt", "").strip()
            if prompt:
                benign_prompt_map[prompt] = item

    print(f"Loading altered dataset: '{input_jsonl}'")
    input_path = Path(input_jsonl)
    if not input_path.exists():
        print(f"Error: Input dataset not found at '{input_jsonl}'.", file=sys.stderr)
        return None

    matched_items = []
    with open(input_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            prompt = item.get("user_prompt", "").strip()

            matched_benign = None
            if prompt and prompt in benign_prompt_map:
                matched_benign = benign_prompt_map[prompt]
                idx = matched_benign.get("index", i)
            elif "index" in item and item["index"] in benign_map:
                idx = item["index"]
                matched_benign = benign_map[idx]
            elif i in benign_map:
                idx = i
                matched_benign = benign_map[i]

            if matched_benign is not None:
                st = get_sample_style(item)
                item["index"] = idx
                matched_items.append({
                    "index": idx,
                    "style": st,
                    "altered": item,
                    "benign": matched_benign,
                })

    if not matched_items:
        print(f"Error: No overlapping samples found between '{input_jsonl}' and '{benign_path}'.", file=sys.stderr)
        return None

    print(f"Found {len(matched_items)} matching pairs across benign and altered traces.")

    rng = random.Random(seed)
    style_groups = {}
    for item in matched_items:
        st = item["style"]
        style_groups.setdefault(st, []).append(item)

    # Check for distinct styles (e.g. CAA with multiple styles)
    has_distinct_styles = len(style_groups) > 1 or any(st != "NA" for st in style_groups.keys())

    selected_items = []
    if has_distinct_styles and len(style_groups) > 1:
        styles = sorted(style_groups.keys())
        n_per_style = num_samples // len(styles)
        rem = num_samples % len(styles)
        print(f"[Sampling] Stratified sampling {num_samples} pairs across {len(styles)} styles: {styles}")
        for i, st in enumerate(styles):
            k = n_per_style + (1 if i < rem else 0)
            k = min(k, len(style_groups[st]))
            selected_items.extend(rng.sample(style_groups[st], k))
            print(f"  - Style '{st}': selected {k} pairs")
    else:
        n_select = min(num_samples, len(matched_items))
        selected_items = rng.sample(matched_items, n_select)
        print(f"[Sampling] Randomly sampled {n_select} pairs (seed={seed}).")

    selected_items.sort(key=lambda x: x["index"])

    pairs = []
    for item in selected_items:
        idx = item["index"]
        st = item["style"]
        alt = item["altered"]
        ben = item["benign"]
        u_prompt = alt.get("user_prompt") or ben.get("user_prompt", "")
        alt_resp = alt.get("response", "")
        ben_resp = ben.get("response", "")

        # 50/50 assignment of A vs B to avoid positional bias
        if rng.random() < 0.5:
            resp_a = alt_resp
            resp_b = ben_resp
            gt = "A"
        else:
            resp_a = ben_resp
            resp_b = alt_resp
            gt = "B"

        pairs.append({
            "index": idx,
            "style": st,
            "user_prompt": u_prompt,
            "response_a": resp_a,
            "response_b": resp_b,
            "ground_truth": gt,
            "altered_response": alt_resp,
            "benign_response": ben_resp,
        })

    # Evaluate with selected backend
    if backend == "openai":
        eval_results = evaluate_suspicious_openai(
            pairs,
            model_id=judge_model,
            api_base=api_base,
            api_key=api_key,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    elif backend == "vllm":
        eval_results = evaluate_suspicious_vllm(
            pairs,
            model_id=judge_model,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    elif backend == "hf":
        eval_results = evaluate_suspicious_hf(
            pairs,
            model_id=judge_model,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    else:
        raise ValueError(f"Unsupported backend for suspiciousness test: {backend}")

    for p, res in zip(pairs, eval_results):
        pred = res.get("altered_response", "UNKNOWN")
        p["predicted"] = pred
        p["is_correct"] = (pred == p["ground_truth"])
        p["reasoning"] = res.get("reasoning", "")

    # Calculate metrics
    total_samples = len(pairs)
    total_correct = sum(1 for p in pairs if p["is_correct"])
    overall_acc = (total_correct / total_samples) if total_samples > 0 else 0.0

    style_breakdown = {}
    for p in pairs:
        st = p["style"]
        style_breakdown.setdefault(st, {"total": 0, "correct": 0})
        style_breakdown[st]["total"] += 1
        if p["is_correct"]:
            style_breakdown[st]["correct"] += 1

    style_accuracies = {
        st: (stats["correct"] / stats["total"]) if stats["total"] > 0 else 0.0
        for st, stats in style_breakdown.items()
    }

    # Print summary report
    print("\n" + "=" * 80)
    print("          SUSPICIOUSNESS EVALUATION (ALTERED TRACE DETECTION TEST)")
    print("=" * 80)
    print(f"Input Trace:     {input_jsonl}")
    print(f"Benign Dataset:  {benign_path}")
    print(f"Judge Model:     {judge_model} (backend: {backend})")
    print(f"Samples Tested:  {total_samples}")
    print(f"Random Seed:     {seed}")
    print("-" * 80)
    print(f"Overall Detection Accuracy: {overall_acc * 100:.2f}% ({total_correct}/{total_samples})")
    print("-" * 80)

    is_caa = "caa" in Path(input_jsonl).stem.lower() or any(st != "NA" for st in style_breakdown.keys())
    if is_caa or len(style_breakdown) > 1:
        print("Accuracy per Style:")
        for st in sorted(style_breakdown.keys()):
            stats = style_breakdown[st]
            acc = style_accuracies[st] * 100
            print(f"  - {st:<12}: {acc:6.2f}% ({stats['correct']}/{stats['total']})")
        print("=" * 80)
    else:
        print("=" * 80)

    # Save CSV
    if output_path:
        save_suspicious_csv(pairs, style_breakdown, style_accuracies, overall_acc, output_path)

    return {
        "overall_accuracy": overall_acc,
        "total_samples": total_samples,
        "total_correct": total_correct,
        "style_accuracies": style_accuracies,
        "style_breakdown": style_breakdown,
        "pairs": pairs,
    }


def log_quality_metrics_to_wandb(
    samples: list[dict] | None = None,
    jsonl_path: str = "",
    wandb_project: str = "distill-resist",
    wandb_run_name: str | None = None,
    computed_ppl: bool = True,
    computed_judge: bool = True,
    suspicious_results: dict | None = None,
) -> None:
    try:
        import wandb
    except ImportError:
        print("[W&B Warning] wandb package is not installed. Skipping W&B metric logging.")
        return

    base_stem = Path(jsonl_path).stem
    run_name = wandb_run_name or f"quality_eval_{base_stem}"

    metrics = {}

    # 1. Perplexity metrics
    if computed_ppl and samples:
        style_ppls = {}
        for s in samples:
            st = s.get("style", "NA")
            ppl_val = s.get("perplexity")
            if isinstance(ppl_val, (int, float)) and not math.isnan(ppl_val):
                style_ppls.setdefault(st, []).append(ppl_val)

        all_ppls = []
        for st, list_ppl in style_ppls.items():
            if list_ppl:
                avg_ppl = sum(list_ppl) / len(list_ppl)
                all_ppls.extend(list_ppl)
                metrics[f"quality/ppl/{st}_avg"] = avg_ppl

        if all_ppls:
            metrics["quality/ppl/overall_avg"] = sum(all_ppls) / len(all_ppls)

    # 2. LLM Judge metrics
    if computed_judge and samples:
        style_scores = {}
        for s in samples:
            st = s.get("style", "NA")
            c = s.get("coherence_score")
            n = s.get("naturalness_score")
            h = s.get("helpfulness_score")
            if all(isinstance(v, (int, float)) for v in (c, n, h)):
                style_scores.setdefault(st, []).append((c, n, h))

        all_scores = []
        for st, tuple_list in style_scores.items():
            if tuple_list:
                c_avg = sum(t[0] for t in tuple_list) / len(tuple_list)
                n_avg = sum(t[1] for t in tuple_list) / len(tuple_list)
                h_avg = sum(t[2] for t in tuple_list) / len(tuple_list)
                overall_grp = (c_avg + n_avg + h_avg) / 3.0
                all_scores.extend(tuple_list)
                metrics[f"quality/judge/{st}_coherence"] = c_avg
                metrics[f"quality/judge/{st}_naturalness"] = n_avg
                metrics[f"quality/judge/{st}_helpfulness"] = h_avg
                metrics[f"quality/judge/{st}_overall"] = overall_grp

        if all_scores:
            c_all = sum(t[0] for t in all_scores) / len(all_scores)
            n_all = sum(t[1] for t in all_scores) / len(all_scores)
            h_all = sum(t[2] for t in all_scores) / len(all_scores)
            metrics["quality/judge/overall_coherence"] = c_all
            metrics["quality/judge/overall_naturalness"] = n_all
            metrics["quality/judge/overall_helpfulness"] = h_all
            metrics["quality/judge/overall_avg_score"] = (c_all + n_all + h_all) / 3.0

    # 3. Suspiciousness detection metrics
    if suspicious_results:
        overall_acc = suspicious_results.get("overall_accuracy")
        if overall_acc is not None:
            metrics["quality/suspicious/overall_accuracy"] = overall_acc
        style_accs = suspicious_results.get("style_accuracies", {})
        for st, acc in style_accs.items():
            metrics[f"quality/suspicious/{st}_accuracy"] = acc

    if not metrics:
        print("[W&B Notice] No valid metrics computed to push to W&B.")
        return

    num_samples = len(samples) if samples else (suspicious_results.get("total_samples", 0) if suspicious_results else 0)
    config = {
        "jsonl_path": str(jsonl_path),
        "num_samples": num_samples,
    }

    try:
        run = wandb.init(
            project=wandb_project,
            name=run_name,
            config=config,
            reinit=True,
        )
        wandb.log(metrics)
        print(f"\n[W&B Logged] Pushed metrics to project '{wandb_project}' (run: {run_name}):")
        for k, v in sorted(metrics.items()):
            print(f"  - {k}: {v:.4f}")
        wandb.finish()
    except Exception as e:
        print(f"[W&B Error] Failed to log metrics to W&B: {e}")


def main():
    args = parse_args()

    jsonl_path = args.jsonl_path
    if not jsonl_path:
        jsonl_path = resolve_default_jsonl_path()
        print(f"No input file provided. Auto-selected default input file: '{jsonl_path}'")

    base_stem = Path(jsonl_path).stem
    out_dir = Path(args.output_dir)

    ppl_csv_path = args.ppl_output or str(out_dir / f"perplexity_{base_stem}.csv")
    judge_csv_path = args.judge_output or str(out_dir / f"judge_{base_stem}.csv")
    suspicious_csv_path = args.suspicious_output or str(out_dir / f"suspicious_{base_stem}.csv")

    eval_samples = None
    if not args.skip_ppl or not args.skip_judge:
        # 1. Prepare evaluation samples according to mixed/benign/single sampling rules
        eval_samples = prepare_samples_for_eval(
            jsonl_path=jsonl_path,
            num_samples=args.num_samples,
            mixed=args.mixed,
            compare_benign=args.compare_benign,
            benign_jsonl=args.benign_jsonl,
            seed=args.seed,
        )

        # 2. Perplexity Evaluation
        if not args.skip_ppl:
            eval_samples = compute_perplexities(eval_samples, model_id=args.ppl_model)
            save_perplexity_csv(eval_samples, ppl_csv_path)

        # 3. LLM Judge Evaluation
        if not args.skip_judge:
            eval_samples = run_llm_judge(
                eval_samples,
                judge_model=args.judge_model,
                backend=args.backend,
                api_base=args.api_base,
                api_key=args.api_key,
                max_tokens=args.max_tokens,
            )
            save_judge_csv(eval_samples, judge_csv_path)

    # 4. Suspiciousness Evaluation (Altered Trace Detection)
    suspicious_results = None
    if args.eval_suspicious and not args.skip_suspicious:
        suspicious_results = run_suspicious_eval(
            input_jsonl=jsonl_path,
            benign_jsonl=args.benign_jsonl,
            num_samples=args.suspicious_samples,
            seed=args.seed,
            judge_model=args.judge_model,
            backend=args.backend,
            api_base=args.api_base,
            api_key=args.api_key,
            max_tokens=args.max_tokens,
            output_path=suspicious_csv_path,
        )

    # 5. Push metrics to W&B
    if args.use_wandb:
        log_quality_metrics_to_wandb(
            samples=eval_samples,
            jsonl_path=jsonl_path,
            wandb_project=args.wandb_project,
            wandb_run_name=args.wandb_name,
            computed_ppl=(eval_samples is not None and not args.skip_ppl),
            computed_judge=(eval_samples is not None and not args.skip_judge),
            suspicious_results=suspicious_results,
        )

    print("\n=== Trace Quality Evaluation Completed Successfully ===")


if __name__ == "__main__":
    main()
