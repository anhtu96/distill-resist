#!/usr/bin/env bash
# Response Quality Evaluation: Perplexity (PPL) calculation + LLM Judge scoring + Suspiciousness test
set -euo pipefail

export GEMINI_API_KEY="AIzaSyB68ilZAg0uBWKhM4-DjSTJhrt77NN_p2w"
# ---------------------------------------------------------------------------
# Select Trace to Evaluate (uncomment your choice or pass via INPUT_JSONL)
# ---------------------------------------------------------------------------
# 1. CAA Mixed Trace:
# INPUT_JSONL="${INPUT_JSONL:-data/test/teacher_gemma-3-12b-it_gsm8k_caa_mixed_sscratchpad_0.07-0.05_dead_end_0.1-0.03_distractor_0.04-0.07_jargon_0.03-0.08_tscratchpad_50_dead_end_150_distractor_150_jargon_150.jsonl}"

# 2. ADS Trace:
INPUT_JSONL="${INPUT_JSONL:-data/test/teacher_gemma-3-12b-it_gsm8k_base_ads_tau0.7_lam0.015_eps0.01.jsonl}"

# 3. DOGe Trace:
# INPUT_JSONL="${INPUT_JSONL:-data/test/doge/teacher_gemma-3-12b-it_gsm8k_base_doge_coef1e-4_temp2.jsonl}"

BENIGN_JSONL="${BENIGN_JSONL:-data/test/teacher_gemma-3-12b-it_gsm8k.jsonl}"

# Default evaluation flags
DEFAULT_FLAGS=(
    "$INPUT_JSONL"
    # "--mixed"
    # "--compare-benign"
    "--skip-ppl"
    # "--skip-judge"
    # "--eval-suspicious"
    "--benign-jsonl" "$BENIGN_JSONL"
    "-n" "50"
)

exec python scripts/eval_response_quality.py "${DEFAULT_FLAGS[@]}" "$@"
