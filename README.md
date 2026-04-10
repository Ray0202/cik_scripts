# CIK Scripts

This directory contains the minimal code needed to run parquet-backed Context Is Key benchmark experiments without using the full original workspace layout.

## Included Files

- `run_baselines_parquet.py`: benchmark runner for the official parquet split
- `cik_benchmark/`: local benchmark package used by the runner
- `configs/`: experiment specs for LLMP + vLLM models
- `scripts/start_vllm_server.sh`: generic local vLLM launcher
- `slurm/run_llmp_vllm_qwen25_7b.sbatch`: Qwen2.5-7B-Instruct example job
- `slurm/run_llmp_vllm_llama3_70b.sbatch`: Llama-3-70B-Instruct example job
- `logs/`: Slurm stdout/stderr and vLLM logs
- `outputs/`: benchmark outputs

## Data Source

This benchmark is based on the official Context Is Key release:

- Paper: https://arxiv.org/abs/2410.18959
- Official codebase: https://github.com/ServiceNow/context-is-key-forecasting
- Official dataset: https://huggingface.co/datasets/ServiceNow/context-is-key

For this packaged runner, the expected parquet input is stored locally under the `data/` subdirectory:

- `data/test-00000-of-00001.parquet`

This parquet is the processed benchmark split used directly by `run_baselines_parquet.py`, so the scripts do not need to regenerate tasks from the raw source datasets. In the current version this file has `355` rows, corresponding to `71 tasks x 5 seeds`.

You can point the scripts to a different parquet file with:

- environment variable `CIK_PARQUET_PATH`
- or command-line flag `--parquet`

## Environments

These scripts assume two existing Python environments:

- `cik` env for running the benchmark code
- `vllm-env` for serving local vLLM models

Defaults used by the scripts:

- `CIK_PY=/projects/bcqc/mweng/conda/envs/cik/bin/python`
- `CIK_VLLM_PY=/projects/bcqc/mweng/conda/envs/vllm-env/bin/python`

Override them with environment variables if needed.

## Direct Run

Run from this directory:

```bash
cd /projects/bcqc/mweng/cik_scripts

/projects/bcqc/mweng/conda/envs/cik/bin/python run_baselines_parquet.py \
  --exp-spec configs/config_llmp_qwen25_7b_vllm.json \
  --parquet ./data/test-00000-of-00001.parquet \
  --n-samples 25 \
  --metrics MAE,RMSE,CAWE,DTR,TWCRPS \
  --output ./outputs/manual_run
```

## Slurm Runs

Submit from the `cik_scripts` root so that the relative `logs/` paths in the sbatch files resolve correctly:

```bash
cd /projects/bcqc/mweng/cik_scripts
sbatch slurm/run_llmp_vllm_qwen25_7b.sbatch
```

For Llama 3 70B, set a Hugging Face token first because the model is gated:

```bash
cd /projects/bcqc/mweng/cik_scripts
export HF_TOKEN=...
sbatch slurm/run_llmp_vllm_llama3_70b.sbatch
```

## Useful Overrides

The sbatch files are templates. You can override the main runtime settings via environment variables:

- `CIK_PARQUET_PATH`: parquet input file
- `CIK_OUTPUT_DIR`: output directory
- `CIK_CACHE_ROOT`: cache directory for Hugging Face and vLLM
- `CIK_RUN_TAG`: log/cache tag
- `CIK_EXP_SPEC`: config JSON to run
- `CIK_N_SAMPLES`: forecast samples per row
- `CIK_METRICS`: comma-separated metric list
- `CIK_MAX_ROWS`: limit rows for smoke tests; leave empty for full data
- `CIK_VLLM_PORT`: local vLLM port
- `CIK_VLLM_MODEL_NAME`: model name or local model path
- `CIK_VLLM_TP_SIZE`: tensor parallel size
- `CIK_VLLM_GPU_MEM_UTIL`: vLLM GPU memory utilization

Example:

```bash
cd /projects/bcqc/mweng/cik_scripts
CIK_MAX_ROWS=3 CIK_OUTPUT_DIR=./outputs/qwen_smoke sbatch slurm/run_llmp_vllm_qwen25_7b.sbatch
```

## Key Parameters

- `CIK_N_SAMPLES` / `--n-samples`
  Number of forecast samples generated for each parquet row. The provided LLMP jobs default to `25`, meaning each task-seed row produces `25` sampled forecast trajectories. This matters especially for probabilistic metrics such as `TWCRPS`.
- `CIK_MAX_ROWS` / `--max-rows`
  Row limit for smoke tests. Leave it empty to run the full parquet. For the official split, full data means `355` rows.
- `CIK_METRICS` / `--metrics`
  Comma-separated metric list. The provided jobs use `MAE,RMSE,CAWE,DTR,TWCRPS`.
- `CIK_EXP_SPEC` / `--exp-spec`
  Which experiment config JSON to run. This selects the model family and method settings.
- `CIK_OUTPUT_DIR` / `--output`
  Where result files are written.
- `CIK_RUN_TAG`
  Used to group logs, cache, and outputs under a consistent run name.
- `CIK_VLLM_MODEL_NAME`
  The model identifier or local model path passed to vLLM.
- `CIK_VLLM_TP_SIZE`
  Tensor parallel size for vLLM. Typical defaults here are `1` for Qwen 7B and `4` for Llama 70B.
- `CIK_VLLM_GPU_MEM_UTIL`
  Fraction of GPU memory vLLM is allowed to reserve.

## Output Layout

Expected benchmark outputs go under:

- `outputs/<run_tag>/`

For example:

- `outputs/qwen25_7b_llmp_vllm/`
- `outputs/llama3_70b_llmp_vllm/`

Inside each run directory, the benchmark writes:

- per-task and per-seed subdirectories with `context`, `evaluation`, and `extra_info`
- aggregate CSVs such as `results.csv`, `results_MAE.csv`, `results_TWCRPS.csv`
- `errors.json`
- `missing.json`

vLLM server logs go under:

- `logs/<run_tag>/vllm_server.log`

Slurm stdout/stderr go under:

- `logs/*.out`
- `logs/*.err`

## Expected Behavior

- Qwen 2.5 7B runs on `1` GPU in the provided example job.
- Llama 3 70B runs on `4` GPUs in the provided example job.
- If the vLLM server dies before becoming ready, the sbatch scripts fail early instead of waiting for the full timeout.

## Notes

- `run_baselines_parquet.py` now defaults to `CIK_PARQUET_PATH` if set, otherwise `./data/test-00000-of-00001.parquet`.
- The two provided `sbatch` templates also default to `${ROOT}/data/test-00000-of-00001.parquet`.
- The copied `cik_benchmark/baselines/llm_processes.py` includes both:
  - `qwen2.5-7B-instruct-vllm`
  - `llama-3-70B-instruct-vllm`
