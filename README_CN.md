# CIK Scripts 中文说明

这个目录整理了运行 parquet 版本 Context Is Key benchmark 所需的最小代码集合，目的是让其他人不依赖你原来的完整工作区布局，也能继续复现实验和扩展数据运行。

## 目录内容

- `run_baselines_parquet.py`：基于 parquet 输入的 benchmark 主运行脚本
- `cik_benchmark/`：运行脚本依赖的本地 benchmark 包
- `configs/`：实验配置文件
- `scripts/start_vllm_server.sh`：通用的本地 vLLM 启动脚本
- `slurm/run_llmp_vllm_qwen25_7b.sbatch`：Qwen2.5-7B-Instruct 的示例作业脚本
- `slurm/run_llmp_vllm_llama3_70b.sbatch`：Llama-3-70B-Instruct 的示例作业脚本
- `logs/`：Slurm 输出和 vLLM 日志目录
- `outputs/`：benchmark 结果输出目录

## 数据来源

这个 benchmark 对应的是官方 Context Is Key 发布内容：

- 论文链接：https://arxiv.org/abs/2410.18959
- 官方代码库：https://github.com/ServiceNow/context-is-key-forecasting
- 官方数据集：https://huggingface.co/datasets/ServiceNow/context-is-key

在这份整理后的脚本目录中，默认希望把处理好的 parquet 数据放在本目录的 `data/` 子目录下：

- `data/test-00000-of-00001.parquet`

这个 parquet 已经包含 benchmark 所需的全部行数据，不需要再从原始数据重新构造 task。当前版本中，这个文件包含 `355` 行，对应：

- `71 个 task × 5 个 seed`

如果你要换成其他 parquet 文件，可以通过两种方式指定：

- 设置环境变量 `CIK_PARQUET_PATH`
- 或者在命令行中传 `--parquet`

## 运行环境

默认假设存在两个 Python 环境：

- `cik`：用于运行 benchmark 主逻辑
- `vllm-env`：用于启动本地 vLLM 服务

本目录同时提供了两份依赖文件：

- [requirements_cik.txt](/projects/bcqc/mweng/cik_scripts/requirements_cik.txt)
- [requirements_vllm.txt](/projects/bcqc/mweng/cik_scripts/requirements_vllm.txt)

默认路径如下：

- `CIK_PY=/projects/bcqc/mweng/conda/envs/cik/bin/python`
- `CIK_VLLM_PY=/projects/bcqc/mweng/conda/envs/vllm-env/bin/python`

如果你的环境路径不同，可以通过环境变量覆盖。

## 如何创建这两个环境

如果对方机器上还没有环境，可以按 `requirements` 文件分别创建两个独立环境。

例子一：使用 `venv`

```bash
cd /projects/bcqc/mweng/cik_scripts

python -m venv .venv_cik
source .venv_cik/bin/activate
pip install -U pip
pip install -r requirements_cik.txt
deactivate

python -m venv .venv_vllm
source .venv_vllm/bin/activate
pip install -U pip
pip install -r requirements_vllm.txt
deactivate
```

例子二：使用 conda 按路径创建

```bash
conda create -y -p /some/path/cik python=3.10
conda create -y -p /some/path/vllm-env python=3.10

/some/path/cik/bin/pip install -r /projects/bcqc/mweng/cik_scripts/requirements_cik.txt
/some/path/vllm-env/bin/pip install -r /projects/bcqc/mweng/cik_scripts/requirements_vllm.txt
```

## 如何让脚本使用这两个环境

这套脚本不要求你先 `conda activate`，更推荐直接通过环境变量把两个 Python 路径传进去：

- `CIK_PY`：给 benchmark 主程序使用
- `CIK_VLLM_PY`：给本地 vLLM 服务使用

例如：

```bash
export CIK_PY=/projects/bcqc/mweng/conda/envs/cik/bin/python
export CIK_VLLM_PY=/projects/bcqc/mweng/conda/envs/vllm-env/bin/python
```

如果你用的是自己新建的环境，例如：

```bash
export CIK_PY=/projects/bcqc/mweng/cik_scripts/.venv_cik/bin/python
export CIK_VLLM_PY=/projects/bcqc/mweng/cik_scripts/.venv_vllm/bin/python
```

脚本中的接入方式如下：

- `slurm/*.sbatch` 会使用 `CIK_PY` 来运行 `run_baselines_parquet.py`
- `scripts/start_vllm_server.sh` 会使用 `CIK_VLLM_PY` 来启动 `vllm.entrypoints.openai.api_server`

也就是说，只要这两个环境变量指向正确的 Python，可直接运行，不需要手动改脚本源码。

## 直接运行

在本目录下执行：

```bash
cd /projects/bcqc/mweng/cik_scripts

/projects/bcqc/mweng/conda/envs/cik/bin/python run_baselines_parquet.py \
  --exp-spec configs/config_llmp_qwen25_7b_vllm.json \
  --parquet ./data/test-00000-of-00001.parquet \
  --n-samples 25 \
  --metrics MAE,RMSE,CAWE,DTR,TWCRPS \
  --output ./outputs/manual_run
```

## 使用 Slurm 提交

建议从 `cik_scripts` 根目录提交，这样 `sbatch` 文件里相对路径形式的 `logs/` 能正确落盘：

```bash
cd /projects/bcqc/mweng/cik_scripts
sbatch slurm/run_llmp_vllm_qwen25_7b.sbatch
```

如果要跑 Llama 3 70B，由于它是 Hugging Face gated model，提交前需要先设置 token：

```bash
cd /projects/bcqc/mweng/cik_scripts
export CIK_PY=/projects/bcqc/mweng/conda/envs/cik/bin/python
export CIK_VLLM_PY=/projects/bcqc/mweng/conda/envs/vllm-env/bin/python
export HF_TOKEN=...
sbatch slurm/run_llmp_vllm_llama3_70b.sbatch
```

## 常用可覆盖参数

这些 `sbatch` 文件已经写成模板，可以通过环境变量覆盖主要运行参数：

- `CIK_PARQUET_PATH`：输入 parquet 路径
- `CIK_OUTPUT_DIR`：结果输出目录
- `CIK_CACHE_ROOT`：Hugging Face 和 vLLM 缓存目录
- `CIK_RUN_TAG`：本次运行的标签，用于区分日志和缓存目录
- `CIK_EXP_SPEC`：配置文件路径
- `CIK_N_SAMPLES`：每条数据生成的 forecast sample 数量
- `CIK_METRICS`：逗号分隔的 metric 列表
- `CIK_MAX_ROWS`：只跑前多少行；留空则跑全量
- `CIK_VLLM_PORT`：本地 vLLM 端口
- `CIK_VLLM_MODEL_NAME`：模型名称或本地模型路径
- `CIK_VLLM_TP_SIZE`：tensor parallel size
- `CIK_VLLM_GPU_MEM_UTIL`：vLLM 使用的 GPU 显存比例

例如，只做一个小规模 smoke test：

```bash
cd /projects/bcqc/mweng/cik_scripts
CIK_MAX_ROWS=3 CIK_OUTPUT_DIR=./outputs/qwen_smoke sbatch slurm/run_llmp_vllm_qwen25_7b.sbatch
```

## 关键参数说明

- `CIK_N_SAMPLES` / `--n-samples`
  表示每一条 parquet 数据要生成多少条 forecast sample。当前提供的 LLMP 作业默认是 `25`，也就是每个 task-seed 会生成 `25` 条采样轨迹。这个参数对 `TWCRPS` 这类概率型指标尤其重要。
- `CIK_MAX_ROWS` / `--max-rows`
  用于做小规模测试时限制只跑前多少行。留空就是跑完整 parquet。对于当前官方 split，全量就是 `355` 行。
- `CIK_METRICS` / `--metrics`
  逗号分隔的评估指标列表。当前示例默认使用：
  `MAE,RMSE,CAWE,DTR,TWCRPS`
- `CIK_EXP_SPEC` / `--exp-spec`
  指定要运行哪个实验配置文件。它决定了方法类型、模型名称以及相关参数。
- `CIK_OUTPUT_DIR` / `--output`
  指定结果输出目录。
- `CIK_RUN_TAG`
  用来统一管理本次运行的日志、缓存和输出目录名称。
- `CIK_VLLM_MODEL_NAME`
  传给 vLLM 的模型名称，或者本地模型路径。
- `CIK_VLLM_TP_SIZE`
  vLLM 的 tensor parallel size。当前这套模板里常见默认值是：
  Qwen 7B 用 `1`
  Llama 70B 用 `4`
- `CIK_VLLM_GPU_MEM_UTIL`
  vLLM 可使用的 GPU 显存比例上限。

## 输出结果位置

benchmark 的结果默认放在：

- `outputs/<run_tag>/`

例如：

- `outputs/qwen25_7b_llmp_vllm/`
- `outputs/llama3_70b_llmp_vllm/`

每次运行目录里通常会包含：

- 每个 task / seed 的子目录，里面有 `context`、`evaluation`、`extra_info`
- 汇总结果文件，例如 `results.csv`、`results_MAE.csv`、`results_TWCRPS.csv`
- `errors.json`
- `missing.json`

vLLM 服务日志放在：

- `logs/<run_tag>/vllm_server.log`

Slurm 标准输出和错误输出放在：

- `logs/*.out`
- `logs/*.err`

## 预期运行方式

- Qwen 2.5 7B 的示例作业默认使用 `1` 张 GPU
- Llama 3 70B 的示例作业默认使用 `4` 张 GPU
- 如果后台 vLLM 服务在 ready 之前就退出，`sbatch` 会直接失败退出，而不会一直空等到超时

## 备注

- 现在的 `run_baselines_parquet.py` 默认优先读取环境变量 `CIK_PARQUET_PATH`；如果没有设置，则会尝试读取 `./data/test-00000-of-00001.parquet`
- 这两个示例 `sbatch` 脚本默认也会从 `${ROOT}/data/test-00000-of-00001.parquet` 读取数据
- 当前复制过来的 `cik_benchmark/baselines/llm_processes.py` 已经支持这两个 vLLM 模型别名：
  - `qwen2.5-7B-instruct-vllm`
  - `llama-3-70B-instruct-vllm`
