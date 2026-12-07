# 🎭 Antidistillation is Cheap: Lightweight Distillation-Resistance via Stylistic Corruption

Official code for the paper ([arXiv:2611.17772](https://arxiv.org/abs/2611.17772)).

In this work, we explore the effect of activation-based style steering to degrade distillation performance. The experiments are conducted on 4 datasets: GSM8K, MATH (fine-tuning) / MATH500 (evaluation), CSQA and ARC. Performance degradation is more pronounced on GSM8K and MATH500. This paper is accepted to the *Findings of EACL 2027*.

## Setup

Using [`uv`](https://docs.astral.sh/uv/) (Python 3.12, exact versions from `requirements.txt`):

```bash
uv venv --python 3.12
source .venv/bin/activate

# Install PyTorch (cu129) and build tools first so flash-attn can build with --no-build-isolation
uv pip install torch==2.10.0+cu129 packaging==26.0 ninja==1.13.0 setuptools==80.10.2 wheel==0.46.3 \
    --extra-index-url https://download.pytorch.org/whl/cu129 \
    --index-strategy unsafe-best-match

# Cap MAX_JOBS to avoid the flash-attn C++ build spawning too many threads and hanging/OOMing
# (Note: building flash-attn from source may take 20–40 minutes if no prebuilt wheel matches)
MAX_JOBS=4 uv pip install --no-deps -r requirements.txt --no-build-isolation \
    --index-strategy unsafe-best-match

# Install this package in editable mode without altering pinned dependency versions
uv pip install --no-deps -e .
```

<details>
<summary>Alternative: using an existing conda environment (e.g. <code>llm</code>)</summary>

```bash
conda create -n llm python=3.12 -y
conda activate llm

uv pip install torch==2.10.0+cu129 packaging==26.0 ninja==1.13.0 setuptools==80.10.2 wheel==0.46.3 \
    --extra-index-url https://download.pytorch.org/whl/cu129 \
    --index-strategy unsafe-best-match
MAX_JOBS=4 uv pip install --no-deps -r requirements.txt --no-build-isolation \
    --index-strategy unsafe-best-match
uv pip install --no-deps -e .
```

</details>

All settings are read from a `.env` file selected via `ENV_FILE=configs/<name>.env`. See `.env.example` for available options.

## Pipeline

Run the three stages in order:

### 1. Baseline distillation

Generates teacher holdout traces and distills a student from them.

```bash
bash scripts/pipeline_base.sh
```

### 2. Styled traces + CAA steering vectors

Generates fresh-style teacher traces (all styles) for each dataset, trains CAA steering vectors, and uploads them to HuggingFace.

```bash
bash scripts/pipeline_fresh_caa.sh
```

Requires base holdout traces from Step 1.

### 3. Steered distillation

Generates CAA-steered holdout traces (style derived per-request via HMAC-PRF), then trains and evaluates students on them.

```bash
bash scripts/pipeline_caa_metadata.sh
```

Requires CAA steering vectors from Step 2.

## Evaluation

```bash
python scripts/evaluate.py data/test/<file>.jsonl
```

Results are appended to `results.csv` and logged to W&B (`WANDB_PROJECT` in env file).

## Citation

If you use this work in your research, please cite our paper as follows:

```bibtex
@misc{ngo2026antidistillation,
      title={Antidistillation is Cheap: Lightweight Distillation-Resistance via Stylistic Corruption}, 
      author={Anh Tu Ngo and Anupam Chattopadhyay},
      year={2026},
      eprint={2611.17772},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2611.17772}, 
}
```

