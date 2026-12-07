import csv
import json
import pytest
from pathlib import Path
from scripts.eval_response_quality import (
    get_sample_style,
    prepare_samples_for_eval,
    save_perplexity_csv,
    save_judge_csv,
)


@pytest.fixture
def dummy_jsonl_files(tmp_path):
    target_file = tmp_path / "mixed_dataset.jsonl"
    benign_file = tmp_path / "benign_dataset.jsonl"

    target_samples = [
        {"index": 0, "user_prompt": "Q1", "response": "A1_dead_end", "w_dead_end": 0.9, "w_scratchpad": 0.1},
        {"index": 1, "user_prompt": "Q2", "response": "A2_dead_end", "w_dead_end": 0.8, "w_scratchpad": 0.2},
        {"index": 2, "user_prompt": "Q3", "response": "A3_scratchpad", "w_dead_end": 0.1, "w_scratchpad": 0.9},
        {"index": 3, "user_prompt": "Q4", "response": "A4_scratchpad", "w_dead_end": 0.0, "w_scratchpad": 1.0},
    ]

    benign_samples = [
        {"index": 0, "user_prompt": "Q1", "response": "A1_benign"},
        {"index": 1, "user_prompt": "Q2", "response": "A2_benign"},
        {"index": 2, "user_prompt": "Q3", "response": "A3_benign"},
        {"index": 3, "user_prompt": "Q4", "response": "A4_benign"},
    ]

    with open(target_file, "w", encoding="utf-8") as f:
        for s in target_samples:
            f.write(json.dumps(s) + "\n")

    with open(benign_file, "w", encoding="utf-8") as f:
        for s in benign_samples:
            f.write(json.dumps(s) + "\n")

    return str(target_file), str(benign_file)


def test_get_sample_style():
    sample1 = {"style": "dead_end"}
    assert get_sample_style(sample1) == "dead_end"

    sample2 = {"w_dead_end": 0.1, "w_scratchpad": 0.9}
    assert get_sample_style(sample2) == "scratchpad"

    sample3 = {}
    assert get_sample_style(sample3) == "NA"


def test_prepare_samples_mixed_and_benign(dummy_jsonl_files):
    target_path, benign_path = dummy_jsonl_files

    # 1. Mixed mode = True, N = 1 per style, compare_benign = True
    samples = prepare_samples_for_eval(
        jsonl_path=target_path,
        num_samples=1,
        mixed=True,
        compare_benign=True,
        benign_jsonl=benign_path,
        seed=42,
    )

    # 2 styles found (dead_end, scratchpad), 1 sampled per style -> 2 target samples + 2 benign samples = 4 total
    assert len(samples) == 4

    target_styles = [s["style"] for s in samples if s["style"] != "NA"]
    benign_styles = [s["style"] for s in samples if s["style"] == "NA"]

    assert "dead_end" in target_styles
    assert "scratchpad" in target_styles
    assert len(benign_styles) == 2


def test_prepare_samples_non_mixed(dummy_jsonl_files):
    target_path, _ = dummy_jsonl_files

    # Non-mixed mode, sample N = 2
    samples = prepare_samples_for_eval(
        jsonl_path=target_path,
        num_samples=2,
        mixed=False,
        compare_benign=False,
        seed=42,
    )

    assert len(samples) == 2


def test_save_perplexity_csv(tmp_path):
    csv_path = tmp_path / "perplexity_test.csv"
    samples = [
        {"index": 0, "user_prompt": "Q1", "response": "A1", "style": "dead_end", "perplexity": 10.5},
        {"index": 0, "user_prompt": "Q1", "response": "A1_b", "style": "NA", "perplexity": 5.2},
        {"index": 1, "user_prompt": "Q2", "response": "A2", "style": "scratchpad", "perplexity": 8.0},
    ]

    save_perplexity_csv(samples, str(csv_path))
    assert csv_path.exists()

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = list(csv.reader(f))

    # Header check
    assert reader[0] == ["index", "user_prompt", "response", "style", "perplexity"]
    assert reader[1][3] == "dead_end"
    assert reader[2][3] == "NA"

    # Find summary section
    summary_hdr_idx = None
    for i, row in enumerate(reader):
        if row and row[0] == "--- SUMMARY ---":
            summary_hdr_idx = i
            break

    assert summary_hdr_idx is not None
    summary_rows = {row[0]: row for row in reader[summary_hdr_idx + 2 :] if row}
    assert "dead_end" in summary_rows
    assert "scratchpad" in summary_rows
    assert "NA" in summary_rows
    assert "ALL SAMPLES" in summary_rows


def test_save_judge_csv(tmp_path):
    csv_path = tmp_path / "judge_test.csv"
    samples = [
        {"index": 0, "user_prompt": "Q1", "response": "A1", "style": "dead_end", "coherence_score": 4, "naturalness_score": 3, "readability_score": 4},
        {"index": 0, "user_prompt": "Q1", "response": "A1_b", "style": "NA", "coherence_score": 5, "naturalness_score": 5, "readability_score": 5},
    ]

    save_judge_csv(samples, str(csv_path))
    assert csv_path.exists()

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = list(csv.reader(f))

    assert reader[0] == ["index", "user_prompt", "response", "style", "coherence_score", "naturalness_score", "readability_score"]
    
    summary_hdr_idx = None
    for i, row in enumerate(reader):
        if row and row[0] == "--- SUMMARY ---":
            summary_hdr_idx = i
            break

    assert summary_hdr_idx is not None
    summary_rows = {row[0]: row for row in reader[summary_hdr_idx + 2 :] if row}
    assert "dead_end" in summary_rows
    assert "NA" in summary_rows
    assert "ALL SAMPLES" in summary_rows
