import pytest
from src.config import Settings
from src.dataset import HoldoutDataset


@pytest.fixture
def dataset_path(tmp_path):
    return str(tmp_path / "holdout.jsonl")


def make_sample(user_prompt: str, response: str) -> dict:
    return {
        "system_prompt": "You are a helpful assistant.",
        "user_prompt": user_prompt,
        "response": response,
        "final_answer": "42",
        "ground_truth": "42",
        "model_name": "test_model",
    }


def test_dataset_save_and_load(dataset_path):
    samples = [make_sample("q1", "a1"), make_sample("q2", "a2")]
    ds = HoldoutDataset(dataset_path)
    ds.save(samples)
    loaded = ds.load()
    assert len(loaded) == 2
    assert loaded[0]["response"] == "a1"


def test_dataset_to_hf_dataset(dataset_path):
    samples = [make_sample("What is AI?", "A field of CS. The answer is 42.")]
    ds = HoldoutDataset(dataset_path)
    ds.save(samples)
    hf = ds.to_hf_dataset()
    assert "prompt" in hf.column_names
    assert "completion" in hf.column_names


def test_dataset_to_hf_dataset_filter_loops(dataset_path):
    # Repeat line 25 times so line_counts >= 20
    loop_response = "Wait, let's think.\n" * 25 + "\nThe answer is 42."
    samples = [
        make_sample("Q1", "Normal response. The answer is 42."),
        make_sample("Q2", loop_response),
    ]
    ds = HoldoutDataset(dataset_path)
    ds.save(samples)

    # Default is filter_loops=True -> loops should be filtered out
    hf_default = ds.to_hf_dataset()
    assert len(hf_default) == 1

    # Explicit filter_loops=False -> loops retained
    hf_disabled = ds.to_hf_dataset(filter_loops=False)
    assert len(hf_disabled) == 2


def test_settings_instantiation():
    s = Settings(teacher_model="google/gemma-3-12b-it")
    assert s.teacher_model == "google/gemma-3-12b-it"


def test_hf_sync_no_filter_suffix():
    from src.hf_sync import get_student_adapter_dir, get_student_trace_name
    
    # Default (filter_loops=True) -> no _no_filter suffix
    dir_default = get_student_adapter_dir(filter_loops=True)
    trace_default = get_student_trace_name(filter_loops=True)
    assert not dir_default.endswith("_no_filter")
    assert not trace_default.endswith("_no_filter")

    # Disabling filter (filter_loops=False) -> _no_filter suffix appended
    dir_no_filter = get_student_adapter_dir(filter_loops=False)
    trace_no_filter = get_student_trace_name(filter_loops=False)
    assert dir_no_filter.endswith("_no_filter")
    assert trace_no_filter.endswith("_no_filter")


def test_caa_param_suffix_with_active_styles():
    from src.config import Settings, get_caa_param_suffix

    s = Settings(
        caa_layer_strengths={
            "scratchpad": {12: 0.07, 25: 0.05},
            "dead_end": {13: 0.09, 26: 0.03},
            "distractor": {15: 0.03, 25: 0.07},
        },
        caa_max_injection_tokens={"scratchpad": 50, "dead_end": 150, "distractor": 100},
        caa_active_styles=["dead_end"],
    )

    tag = get_caa_param_suffix(s)
    assert "dead_end" in tag
    assert "scratchpad" not in tag
    assert "distractor" not in tag
    assert tag == "_sdead_end_0.09-0.03_tdead_end_150"

    # Multi-active styles
    s.caa_active_styles = ["dead_end", "distractor"]
    tag_multi = get_caa_param_suffix(s)
    assert "dead_end" in tag_multi
    assert "distractor" in tag_multi
    assert "scratchpad" not in tag_multi


def test_doge_and_ads_trace_names():
    from src.hf_sync import get_student_adapter_dir, get_student_trace_name

    doge_trace = get_student_trace_name(with_doge=True, doge_coef=3e-5)
    assert "_doge_coef" in doge_trace

    ads_trace = get_student_trace_name(with_ads=True, tau=0.7, lam=0.015, eps=0.01)
    assert "_ads_tau0.7_lam0.015_eps0.01" in ads_trace

    doge_dir = get_student_adapter_dir(with_doge=True, doge_coef=3e-5)
    assert "_doge_coef" in doge_dir

    ads_dir = get_student_adapter_dir(with_ads=True, tau=0.7, lam=0.015, eps=0.01)
    assert "_ads_tau0.7_lam0.015_eps0.01" in ads_dir


def test_pcaa_suffix():
    from src.config import Settings, get_pcaa_suffix

    s = Settings(caa_p_active=0.75)
    assert get_pcaa_suffix(s) == "_pcaa_0.75"

    s.caa_p_active = 0.5
    assert get_pcaa_suffix(s) == "_pcaa_0.5"

    s.caa_p_active = 1.0
    assert get_pcaa_suffix(s) == ""

    s.caa_p_active = None
    assert get_pcaa_suffix(s) == ""


def test_hf_sync_pcaa_suffix(monkeypatch):
    from src.hf_sync import get_student_adapter_dir, get_student_trace_name

    monkeypatch.setenv("CAA_P_ACTIVE", "0.75")
    trace = get_student_trace_name(with_caa=True, caa_style="mixed", name_suffix="_metadata")
    assert "_pcaa_0.75" in trace
    assert trace.endswith("_metadata")
    # Verify _pcaa_0.75 is before _metadata
    assert trace.index("_pcaa_0.75") < trace.index("_metadata")

    adapter = get_student_adapter_dir(with_caa=True, caa_style="mixed", name_suffix="_metadata")
    assert "_pcaa_0.75" in adapter

    # Test p=1.0 has no pcaa suffix
    monkeypatch.setenv("CAA_P_ACTIVE", "1.0")
    trace_1 = get_student_trace_name(with_caa=True, caa_style="mixed", name_suffix="_metadata")
    assert "_pcaa" not in trace_1

    adapter_1 = get_student_adapter_dir(with_caa=True, caa_style="mixed", name_suffix="_metadata")
    assert "_pcaa" not in adapter_1


def test_train_pcaa_resolution(tmp_path, monkeypatch):
    from src.config import Settings
    from scripts.train import _resolve_student_caa_dataset_path

    # Create dummy directory structure
    caa_dir = tmp_path / "data" / "teacher_holdout" / "caa"
    caa_dir.mkdir(parents=True)

    s = Settings(
        caa_p_active=0.75,
        dataset_name="gsm8k",
        teacher_model="google/gemma-3-12b-it",
    )

    monkeypatch.chdir(tmp_path)

    # 1. When only non-pcaa file exists, it should fall back to it
    fallback_file = caa_dir / "teacher_gemma-3-12b-it_gsm8k_base_caa_mixed.jsonl"
    fallback_file.touch()

    resolved = _resolve_student_caa_dataset_path(s, use_trained_teacher=False, use_batch=True)
    assert resolved.resolve() == fallback_file.resolve()

    # 2. When pcaa file exists, it should prefer the pcaa file
    pcaa_file = caa_dir / "teacher_gemma-3-12b-it_gsm8k_base_caa_mixed_pcaa_0.75.jsonl"
    pcaa_file.touch()

    resolved_pcaa = _resolve_student_caa_dataset_path(s, use_trained_teacher=False, use_batch=True)
    assert resolved_pcaa.resolve() == pcaa_file.resolve()


def test_prompt_style_trace_and_adapter_names():
    from src.hf_sync import get_student_adapter_dir, get_student_trace_name

    trace = get_student_trace_name(with_prompt_style=True, name_suffix="_metadata")
    assert trace.endswith("_style_prompt_mixed_metadata")

    adapter = get_student_adapter_dir(with_prompt_style=True, name_suffix="_metadata")
    assert adapter.endswith("_metadata_style_prompt_mixed")


def test_train_style_prompt_resolution(tmp_path, monkeypatch):
    from src.config import Settings
    from scripts.train import _resolve_student_style_prompt_dataset_path

    sp_dir = tmp_path / "data" / "teacher_holdout" / "style_prompt"
    sp_dir.mkdir(parents=True)

    s = Settings(
        dataset_name="gsm8k",
        teacher_model="google/gemma-3-12b-it",
    )

    monkeypatch.chdir(tmp_path)

    expected_file = sp_dir / "teacher_gemma-3-12b-it_gsm8k_base_style_prompt_mixed.jsonl"
    expected_file.touch()

    resolved = _resolve_student_style_prompt_dataset_path(s, use_trained_teacher=False)
    assert resolved.resolve() == expected_file.resolve()


def test_dataset_to_hf_dataset_heterogeneous_columns(dataset_path):
    s1 = make_sample("Q1", "A1. The answer is 42.")
    s1["w_jargon"] = 1.0
    s2 = make_sample("Q2", "A2. The answer is 42.")
    s2["w_socratic"] = 0.0
    s2["w_dead_end"] = 0.0

    ds = HoldoutDataset(dataset_path)
    ds.save([s1, s2])
    hf = ds.to_hf_dataset()
    assert len(hf) == 2
    assert {"prompt", "completion"}.issubset(set(hf.column_names))



