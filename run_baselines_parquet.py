"""
Run baselines on a fixed parquet-backed benchmark split.

This runner reuses the existing baseline call interfaces, but replaces the
task generation layer with rows loaded from a parquet file.
"""

import argparse
import inspect
import io
import json
import logging
import multiprocessing
import os
import numpy as np
import pandas as pd

from collections import defaultdict
from functools import partial
from pathlib import Path
from pprint import pprint

from cik_benchmark.config import COMPUTE_METRIC_VARIANCE
from cik_benchmark.metrics.constraints import (
    ListConstraint,
    MaxConstraint,
    MinConstraint,
    VariableMaxConstraint,
)
from cik_benchmark.metrics.roi_metric import threshold_weighted_crps
from cik_benchmark.utils.cache import CacheMissError, ResultCache


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ParquetEvaluation")
PROJECT_ROOT = Path(__file__).resolve().parent


def _point_mae(target: np.ndarray, pred: np.ndarray) -> float:
    return float(np.mean(np.abs(target - pred)))


def _point_rmse(target: np.ndarray, pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((target - pred) ** 2)))


def _point_forecast_from_samples(samples: np.ndarray) -> np.ndarray:
    arr = np.asarray(samples, dtype=float)
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    if arr.ndim != 2:
        raise ValueError(f"Expected samples with shape (n_samples, horizon), got {arr.shape}")
    return arr.mean(axis=0)


def _normalize_scale_for_point_metric(target: np.ndarray, scaling: float | None) -> float:
    if isinstance(scaling, (int, float)) and np.isfinite(scaling) and scaling > 0:
        return float(scaling)
    rng = float(np.max(target) - np.min(target))
    return 1.0 / max(rng, 1e-8)


def _format_roi_mask_local(region_of_interest, horizon: int):
    if region_of_interest is None:
        return None
    mask = np.zeros(horizon, dtype=bool)
    if isinstance(region_of_interest, int):
        if 0 <= region_of_interest < horizon:
            mask[region_of_interest] = True
        return mask
    if isinstance(region_of_interest, slice):
        mask[region_of_interest] = True
        return mask
    arr = np.asarray(region_of_interest)
    if arr.size == 0:
        return None
    for x in arr.astype(int).tolist():
        if 0 <= x < horizon:
            mask[x] = True
    return mask if mask.any() else None


def _constraint_violation_penalty(constraint, pred: np.ndarray, scaling: float, violation_weight: float = 1.0) -> float:
    if constraint is None:
        return 0.0
    violation_amount = constraint.violation(samples=pred[None, :], scaling=float(scaling))
    if isinstance(violation_amount, np.ndarray) and violation_amount.size > 0:
        return float(violation_weight) * float(violation_amount[0])
    return 0.0


def _compute_cawe(
    target: np.ndarray,
    pred: np.ndarray,
    region_of_interest,
    roi_weight: float = 0.5,
    eps: float = 1e-8,
):
    mask = _format_roi_mask_local(region_of_interest, target.shape[0])
    abs_err = np.abs(target - pred)
    if mask is not None and mask.any() and (~mask).any():
        roi_err = float(abs_err[mask].mean())
        non_roi_err = float(abs_err[~mask].mean())
        weighted_raw_error = float(roi_weight) * roi_err + float(1.0 - roi_weight) * non_roi_err
        roi_scale = float(np.abs(target[mask]).mean())
        non_roi_scale = float(np.abs(target[~mask]).mean())
        denom = float(roi_weight) * roi_scale + float(1.0 - roi_weight) * non_roi_scale + eps
        cawe = weighted_raw_error / denom
    else:
        full_err = float(abs_err.mean())
        weighted_raw_error = full_err
        roi_err = full_err
        non_roi_err = full_err
        cawe = full_err / (float(np.abs(target).mean()) + eps)
    return {
        "CAWE": float(cawe),
        "CAWE_roi_mae": float(roi_err),
        "CAWE_non_roi_mae": float(non_roi_err),
        "CAWE_weighted_raw_error": float(weighted_raw_error),
    }


def _compute_dtr(
    target: np.ndarray,
    pred: np.ndarray,
    *,
    scaling: float,
    region_of_interest,
    roi_weight: float = 0.5,
    constraint=None,
    violation_weight: float = 1.0,
):
    mask = _format_roi_mask_local(region_of_interest, target.shape[0])
    abs_err = np.abs(target - pred)
    if mask is not None and mask.any() and (~mask).any():
        roi_error = float(abs_err[mask].mean())
        non_roi_error = float(abs_err[~mask].mean())
        base_error = float(roi_weight) * roi_error + float(1.0 - roi_weight) * non_roi_error
    else:
        base_error = float(abs_err.mean())
        roi_error = base_error
        non_roi_error = base_error
    scaled_base_error = float(scaling) * base_error
    penalty = _constraint_violation_penalty(constraint, pred, scaling, violation_weight=violation_weight)
    return {
        "DTR": float(scaled_base_error + penalty),
        "DTR_base_error": float(base_error),
        "DTR_scaled_base_error": float(scaled_base_error),
        "DTR_roi_error": float(roi_error),
        "DTR_non_roi_error": float(non_roi_error),
        "DTR_constraint_penalty": float(penalty),
    }


class ParquetTask:
    """
    Lightweight task object backed by one parquet row.
    """

    __version__ = "0.0.1"

    def __init__(self, row: dict, selected_metrics: list[str] | None = None):
        self.name = row["name"]
        self.seed = int(row["seed"])
        self.weight = row.get("weight", None)
        self.background = _normalize_optional_text(row.get("background", None))
        self.scenario = _normalize_optional_text(row.get("scenario", None))
        self.constraints = _normalize_optional_text(row.get("constraints", None))
        self.seasonal_period = int(row.get("seasonal_period", -1))
        self.past_time = _parse_serialized_frame(row["past_time"])
        self.future_time = _parse_serialized_frame(row["future_time"])
        self.region_of_interest = _normalize_roi(row.get("region_of_interest", None))
        self.metric_scaling = float(row["metric_scaling"])
        self.metric_constraint = _build_metric_constraint(row)
        self.roi_weight = 0.5
        self.selected_metrics = [str(x).upper() for x in (selected_metrics or ["TWCRPS"]) if str(x).strip()]
        self.primary_metric = self.selected_metrics[0] if self.selected_metrics else "TWCRPS"

    def evaluate(self, samples):
        if len(samples.shape) == 3:
            samples = samples[:, :, 0]

        target_col = self.future_time.columns[-1]
        target = self.future_time[target_col]
        target_np = target.to_numpy(dtype=float)

        evaluation = {}
        if "TWCRPS" in self.selected_metrics:
            twcrps = threshold_weighted_crps(
                target=target,
                forecast=samples,
                scaling=self.metric_scaling,
                region_of_interest=self.region_of_interest,
                roi_weight=self.roi_weight,
                constraint=self.metric_constraint,
                compute_variance=COMPUTE_METRIC_VARIANCE,
            )
            evaluation.update(twcrps)
            evaluation["TWCRPS"] = float(twcrps["metric"])

        point_pred = _point_forecast_from_samples(samples)
        scaling = _normalize_scale_for_point_metric(target_np, self.metric_scaling)
        if "MAE" in self.selected_metrics:
            evaluation["MAE"] = _point_mae(target_np, point_pred)
        if "RMSE" in self.selected_metrics:
            evaluation["RMSE"] = _point_rmse(target_np, point_pred)
        if "CAWE" in self.selected_metrics:
            evaluation.update(
                _compute_cawe(
                    target=target_np,
                    pred=point_pred,
                    region_of_interest=self.region_of_interest,
                    roi_weight=self.roi_weight,
                )
            )
        if "DTR" in self.selected_metrics:
            evaluation.update(
                _compute_dtr(
                    target=target_np,
                    pred=point_pred,
                    scaling=scaling,
                    region_of_interest=self.region_of_interest,
                    roi_weight=self.roi_weight,
                    constraint=self.metric_constraint,
                    violation_weight=1.0,
                )
            )

        if self.primary_metric not in evaluation:
            raise ValueError(f"Primary metric {self.primary_metric} was not computed")
        evaluation["metric"] = float(evaluation[self.primary_metric])
        evaluation["primary_metric"] = self.primary_metric
        return evaluation

    @property
    def max_directprompt_batch_size(self):
        # Match BaseTask default behavior used by DirectPrompt.
        return None


def _normalize_optional_text(value):
    if value is None:
        return None
    if isinstance(value, float) and np.isnan(value):
        return None
    if isinstance(value, str) and value.strip() == "":
        return None
    return value


def _parse_serialized_frame(serialized: str) -> pd.DataFrame:
    # The parquet stores frames as JSON strings.
    return pd.read_json(io.StringIO(serialized))


def _normalize_roi(roi):
    if roi is None:
        return None
    if isinstance(roi, float) and np.isnan(roi):
        return None
    arr = np.asarray(roi)
    if arr.size == 0:
        return None
    return arr.astype(int).tolist()


def _build_metric_constraint(row: dict):
    constraints = []

    cmin = float(row["constraint_min"])
    cmax = float(row["constraint_max"])
    if np.isfinite(cmin):
        constraints.append(MinConstraint(cmin))
    if np.isfinite(cmax):
        constraints.append(MaxConstraint(cmax))

    idx = np.asarray(row["constraint_variable_max_index"])
    vals = np.asarray(row["constraint_variable_max_values"])
    if idx.size > 0:
        constraints.append(
            VariableMaxConstraint(indices=idx.astype(int), thresholds=vals.astype(float))
        )

    if not constraints:
        return None
    if len(constraints) == 1:
        return constraints[0]
    return ListConstraint(constraints)


def save_context(task: ParquetTask, path: Path):
    with open(path / "context", "w") as f:
        f.write(
            f"""
Background:
{task.background}

Constraints:
{task.constraints}

Scenario:
{task.scenario}
"""
        )


def save_evaluation(evaluation: dict, path: Path):
    with open(path / "evaluation", "w") as f:
        pprint(evaluation, f)


def save_extra_info(extra_info: dict, path: Path):
    with open(path / "extra_info", "w") as f:
        pprint(extra_info, f)


def evaluate_row(
    row: dict,
    method_callable,
    n_samples: int,
    output_folder: Path | None = None,
    selected_metrics: list[str] | None = None,
):
    task = ParquetTask(row, selected_metrics=selected_metrics)
    seed_folder = None
    if output_folder:
        task_folder = output_folder / task.name
        seed_folder = task_folder / f"{task.seed}"
        seed_folder.mkdir(parents=True, exist_ok=True)

    try:
        logger.info(
            "Method %s - Task %s - Seed %s",
            method_callable,
            task.name,
            task.seed,
        )
        samples = method_callable(task_instance=task, n_samples=n_samples)
        if isinstance(samples, tuple):
            samples, extra_info = samples
        else:
            extra_info = {}
        samples = _normalize_samples(samples=samples, horizon=len(task.future_time))

        evaluation = task.evaluate(samples)
        result = {
            "seed": task.seed,
            "score": (
                evaluation["metric"] if isinstance(evaluation, dict) else evaluation
            ),
        }
        if isinstance(evaluation, dict):
            for k in ["TWCRPS", "MAE", "RMSE", "CAWE", "DTR"]:
                if k in evaluation:
                    result[k] = evaluation[k]
            result["metrics"] = evaluation

        if seed_folder is not None:
            save_context(task=task, path=seed_folder)
            save_evaluation(evaluation=evaluation, path=seed_folder)
            save_extra_info(extra_info=extra_info, path=seed_folder)

        return task.name, result

    except CacheMissError:
        return (
            task.name,
            {
                "seed": task.seed,
                "error": f"Cache miss - Method {method_callable} - Task {task.name} - Seed {task.seed}",
            },
        )
    except Exception as e:
        logger.exception("Error evaluating task %s - Seed %s", task.name, task.seed)
        if seed_folder is not None:
            with open(seed_folder / "error", "w") as f:
                f.write(str(e))
                f.write("\n")
                import traceback

                f.write(traceback.format_exc())
        return task.name, {"seed": task.seed, "error": str(e)}


def _normalize_samples(samples: np.ndarray, horizon: int) -> np.ndarray:
    """
    Normalize forecast samples to shape (n_samples, horizon, n_dim).
    """
    arr = np.asarray(samples)
    if arr.ndim == 1:
        if arr.shape[0] != horizon:
            raise ValueError(
                f"1D samples length {arr.shape[0]} does not match horizon {horizon}"
            )
        arr = arr[None, :, None]
        return arr

    if arr.ndim == 2:
        # Common edge case for n_samples=1 from some libraries.
        if arr.shape[0] == horizon and arr.shape[1] != horizon:
            arr = arr.T
        if arr.shape[1] != horizon:
            raise ValueError(
                f"2D samples shape {arr.shape} incompatible with horizon {horizon}"
            )
        arr = arr[:, :, None]
        return arr

    if arr.ndim == 3:
        if arr.shape[1] != horizon and arr.shape[0] == horizon:
            arr = np.swapaxes(arr, 0, 1)
        if arr.shape[1] != horizon:
            raise ValueError(
                f"3D samples shape {arr.shape} incompatible with horizon {horizon}"
            )
        return arr

    raise ValueError(f"Unsupported samples shape {arr.shape}")


def evaluate_all_rows(
    rows: list[dict],
    method_callable,
    n_samples: int,
    output_folder: Path | None = None,
    selected_metrics: list[str] | None = None,
    use_cache: bool = True,
    cache_name: str | None = None,
    max_parallel: int = 1,
    skip_cache_miss: bool = False,
):
    logger.info(
        "Evaluating method %s with n_samples=%s on %s rows.",
        method_callable,
        n_samples,
        len(rows),
    )
    progress_every = 5
    total_rows = len(rows)

    if output_folder:
        output_folder.mkdir(parents=True, exist_ok=True)

    if use_cache:
        method_callable = ResultCache(
            method_callable, method_name=cache_name, raise_on_miss=skip_cache_miss
        )

    func = partial(
        evaluate_row,
        method_callable=method_callable,
        n_samples=n_samples,
        output_folder=output_folder,
        selected_metrics=selected_metrics,
    )

    if max_parallel is None or max_parallel <= 1:
        results_list = []
        for idx, row in enumerate(rows, start=1):
            results_list.append(func(row))
            if idx % progress_every == 0 or idx == total_rows:
                logger.info(
                    "Progress: %s/%s rows completed for method %s.",
                    idx,
                    total_rows,
                    cache_name or str(method_callable),
                )
    else:
        with multiprocessing.Pool(processes=max_parallel) as pool:
            results_list = []
            for idx, result in enumerate(pool.imap(func, rows, chunksize=1), start=1):
                results_list.append(result)
                if idx % progress_every == 0 or idx == total_rows:
                    logger.info(
                        "Progress: %s/%s rows completed for method %s.",
                        idx,
                        total_rows,
                        cache_name or str(method_callable),
                    )

    results = defaultdict(list)
    for task_name, result in results_list:
        results[task_name].append(result)
    return results


def compile_results(results, cap=None):
    errors = defaultdict(list)
    missing = defaultdict(list)

    first_method = list(results.values())[0]
    results_ = {"Task": [task for task in first_method]}

    for method, method_results in results.items():
        method_summary = []
        for task in results_["Task"]:
            task_scores = []
            for seed_res in method_results[task]:
                seed_res["task"] = task
                if "error" in seed_res:
                    if "cache miss" in seed_res["error"].lower():
                        missing[method].append(seed_res)
                    else:
                        errors[method].append(seed_res)
                else:
                    score = seed_res["score"] if cap is None else min(seed_res["score"], cap)
                    task_scores.append(score)

            if task_scores:
                mean = np.mean(task_scores)
                std = np.std(task_scores, ddof=1) if len(task_scores) > 1 else 0.0
                stderr = std / np.sqrt(len(task_scores))
                method_summary.append(f"{mean.round(3): .3f} ± {stderr.round(3) :.3f}")
            else:
                method_summary.append("nan ± nan")

        results_[method] = method_summary

    return pd.DataFrame(results_).sort_values("Task").set_index("Task"), missing, errors


def compile_results_for_metric(results, metric_name: str, cap=None):
    errors = defaultdict(list)
    missing = defaultdict(list)

    first_method = list(results.values())[0]
    results_ = {"Task": [task for task in first_method]}

    for method, method_results in results.items():
        method_summary = []
        for task in results_["Task"]:
            task_scores = []
            for seed_res in method_results[task]:
                seed_res["task"] = task
                if "error" in seed_res:
                    if "cache miss" in seed_res["error"].lower():
                        missing[method].append(seed_res)
                    else:
                        errors[method].append(seed_res)
                elif metric_name in seed_res:
                    score = seed_res[metric_name] if cap is None else min(seed_res[metric_name], cap)
                    task_scores.append(score)

            if task_scores:
                mean = np.mean(task_scores)
                std = np.std(task_scores, ddof=1) if len(task_scores) > 1 else 0.0
                stderr = std / np.sqrt(len(task_scores))
                method_summary.append(f"{mean.round(3): .3f} ± {stderr.round(3) :.3f}")
            else:
                method_summary.append("nan ± nan")

        results_[method] = method_summary

    return pd.DataFrame(results_).sort_values("Task").set_index("Task"), missing, errors


def compile_results_multiheader(results, metric_names: list[str], cap=None):
    first_method = list(results.values())[0]
    tasks = sorted([task for task in first_method])
    method_names = list(results.keys())
    column_tuples = []
    data = {}

    for method in method_names:
        for metric_name in metric_names:
            col = (method, metric_name)
            column_tuples.append(col)
            values = []
            for task in tasks:
                task_scores = []
                for seed_res in results[method][task]:
                    if "error" in seed_res or metric_name not in seed_res:
                        continue
                    score = seed_res[metric_name] if cap is None else min(seed_res[metric_name], cap)
                    task_scores.append(score)
                if task_scores:
                    mean = np.mean(task_scores)
                    std = np.std(task_scores, ddof=1) if len(task_scores) > 1 else 0.0
                    stderr = std / np.sqrt(len(task_scores))
                    values.append(f"{mean.round(3): .3f} ± {stderr.round(3) :.3f}")
                else:
                    values.append("nan ± nan")
            data[col] = values

    df = pd.DataFrame(data, index=tasks)
    df.index.name = "Task"
    df.columns = pd.MultiIndex.from_tuples(column_tuples, names=["Method", "Metric"])
    return df


def experiment_naive(
    rows,
    n_samples,
    output_folder,
    selected_metrics=None,
    max_parallel=1,
    skip_cache_miss=False,
    use_cache=True,
):
    from cik_benchmark.baselines.naive import oracle_baseline, random_baseline

    results = []
    results.append(
        (
            "random",
            evaluate_all_rows(
                rows=rows,
                method_callable=random_baseline,
                n_samples=n_samples,
                output_folder=output_folder / "random",
                selected_metrics=selected_metrics,
                max_parallel=max_parallel,
                skip_cache_miss=skip_cache_miss,
                use_cache=use_cache,
            ),
        )
    )
    results.append(
        (
            "oracle",
            evaluate_all_rows(
                rows=rows,
                method_callable=oracle_baseline,
                n_samples=n_samples,
                output_folder=output_folder / "oracle",
                selected_metrics=selected_metrics,
                max_parallel=max_parallel,
                skip_cache_miss=skip_cache_miss,
                use_cache=use_cache,
            ),
        )
    )
    return results, {}


def experiment_lag_llama(
    rows,
    n_samples,
    output_folder,
    selected_metrics=None,
    max_parallel=1,
    skip_cache_miss=False,
    use_cache=True,
):
    from cik_benchmark.baselines.lag_llama import lag_llama

    return (
        evaluate_all_rows(
            rows=rows,
            method_callable=lag_llama,
            n_samples=n_samples,
            output_folder=output_folder / "lag_llama",
            selected_metrics=selected_metrics,
            max_parallel=max_parallel,
            skip_cache_miss=skip_cache_miss,
            use_cache=use_cache,
        ),
        {},
    )


def experiment_chronos(
    rows,
    model_size,
    n_samples,
    output_folder,
    selected_metrics=None,
    max_parallel=1,
    skip_cache_miss=False,
    use_cache=True,
):
    from cik_benchmark.baselines.chronos import ChronosForecaster

    return (
        evaluate_all_rows(
            rows=rows,
            method_callable=ChronosForecaster(model_size=model_size),
            n_samples=n_samples,
            output_folder=output_folder / "chronos",
            selected_metrics=selected_metrics,
            max_parallel=max_parallel,
            skip_cache_miss=skip_cache_miss,
            use_cache=use_cache,
        ),
        {},
    )


def experiment_moirai(
    rows,
    model_size,
    n_samples,
    output_folder,
    selected_metrics=None,
    max_parallel=1,
    skip_cache_miss=False,
    use_cache=True,
):
    from cik_benchmark.baselines.moirai import MoiraiForecaster

    return (
        evaluate_all_rows(
            rows=rows,
            method_callable=MoiraiForecaster(model_size=model_size),
            n_samples=n_samples,
            output_folder=output_folder / "moirai",
            selected_metrics=selected_metrics,
            max_parallel=max_parallel,
            skip_cache_miss=skip_cache_miss,
            use_cache=use_cache,
        ),
        {},
    )


def experiment_statsmodels(
    rows,
    n_samples,
    output_folder,
    selected_metrics=None,
    max_parallel=1,
    skip_cache_miss=False,
    use_cache=True,
):
    from cik_benchmark.baselines.statsmodels import ExponentialSmoothingForecaster

    return (
        evaluate_all_rows(
            rows=rows,
            method_callable=ExponentialSmoothingForecaster(),
            n_samples=n_samples,
            output_folder=output_folder / "exp_smoothing",
            selected_metrics=selected_metrics,
            max_parallel=max_parallel,
            skip_cache_miss=skip_cache_miss,
            use_cache=use_cache,
        ),
        {},
    )


def experiment_r_ets(
    rows,
    n_samples,
    output_folder,
    selected_metrics=None,
    max_parallel=1,
    skip_cache_miss=False,
    use_cache=True,
):
    from cik_benchmark.baselines.r_forecast import R_ETS

    return (
        evaluate_all_rows(
            rows=rows,
            method_callable=R_ETS(),
            n_samples=n_samples,
            output_folder=output_folder / "r_ets",
            selected_metrics=selected_metrics,
            max_parallel=max_parallel,
            skip_cache_miss=skip_cache_miss,
            use_cache=use_cache,
        ),
        {},
    )


def experiment_r_arima(
    rows,
    n_samples,
    output_folder,
    selected_metrics=None,
    max_parallel=1,
    skip_cache_miss=False,
    use_cache=True,
):
    from cik_benchmark.baselines.r_forecast import R_Arima

    return (
        evaluate_all_rows(
            rows=rows,
            method_callable=R_Arima(),
            n_samples=n_samples,
            output_folder=output_folder / "r_arima",
            selected_metrics=selected_metrics,
            max_parallel=max_parallel,
            skip_cache_miss=skip_cache_miss,
            use_cache=use_cache,
        ),
        {},
    )


def experiment_directprompt(
    rows,
    llm,
    use_context,
    n_samples,
    output_folder,
    selected_metrics=None,
    max_parallel=1,
    skip_cache_miss=False,
    use_cache=True,
    batch_size=None,
    batch_size_on_retry=5,
    n_retries=3,
    temperature=1.0,
):
    from cik_benchmark.baselines.direct_prompt import DirectPrompt

    openai_costs = {
        "gpt-4o": {"input": 0.005, "output": 0.015},
        "gpt-35-turbo": {"input": 0.002, "output": 0.002},
        "gpt-3.5-turbo": {"input": 0.003, "output": 0.006},
        "gpt-4o-mini": {"input": 0.00015, "output": 0.0006},
    }

    forecaster = DirectPrompt(
        model=llm,
        use_context=use_context,
        token_cost=openai_costs[llm] if llm in openai_costs else {"input": 0.0, "output": 0.0},
        batch_size=batch_size,
        batch_size_on_retry=batch_size_on_retry,
        n_retries=n_retries,
        temperature=temperature,
        dry_run=skip_cache_miss,
    )
    results = evaluate_all_rows(
        rows=rows,
        method_callable=forecaster,
        n_samples=n_samples,
        output_folder=output_folder / forecaster.cache_name,
        selected_metrics=selected_metrics,
        max_parallel=max_parallel,
        skip_cache_miss=skip_cache_miss,
        use_cache=use_cache,
    )
    total_cost = forecaster.total_cost
    return results, {"total_cost": total_cost}


def experiment_timellm(
    rows,
    use_context,
    dataset,
    pred_len,
    n_samples,
    output_folder,
    selected_metrics=None,
    max_parallel=1,
    skip_cache_miss=False,
    use_cache=True,
):
    from cik_benchmark.baselines.timellm import TimeLLMForecaster

    forecaster = TimeLLMForecaster(
        use_context=use_context, dataset=dataset, pred_len=pred_len, dry_run=skip_cache_miss
    )
    return (
        evaluate_all_rows(
            rows=rows,
            method_callable=forecaster,
            n_samples=n_samples,
            output_folder=output_folder / forecaster.cache_name,
            selected_metrics=selected_metrics,
            max_parallel=max_parallel,
            skip_cache_miss=skip_cache_miss,
            use_cache=use_cache,
        ),
        {},
    )


def experiment_unitime(
    rows,
    use_context,
    pred_len,
    n_samples,
    output_folder,
    dataset="",
    per_dataset_checkpoint=False,
    selected_metrics=None,
    max_parallel=1,
    skip_cache_miss=False,
    use_cache=True,
):
    from cik_benchmark.baselines.unitime import UniTimeForecaster

    forecaster = UniTimeForecaster(
        use_context=use_context,
        dataset=dataset,
        pred_len=pred_len,
        per_dataset_checkpoint=per_dataset_checkpoint,
        dry_run=skip_cache_miss,
    )
    return (
        evaluate_all_rows(
            rows=rows,
            method_callable=forecaster,
            n_samples=n_samples,
            output_folder=output_folder / forecaster.cache_name,
            selected_metrics=selected_metrics,
            max_parallel=max_parallel,
            skip_cache_miss=skip_cache_miss,
            use_cache=use_cache,
        ),
        {},
    )


def experiment_llmp(
    rows,
    llm,
    use_context,
    n_samples,
    output_folder,
    selected_metrics=None,
    max_parallel=1,
    skip_cache_miss=False,
    use_cache=True,
):
    from cik_benchmark.baselines.llm_processes import LLMPForecaster

    forecaster = LLMPForecaster(llm_type=llm, use_context=use_context, dry_run=skip_cache_miss)
    return (
        evaluate_all_rows(
            rows=rows,
            method_callable=forecaster,
            n_samples=n_samples,
            output_folder=output_folder / forecaster.cache_name,
            selected_metrics=selected_metrics,
            max_parallel=max_parallel,
            skip_cache_miss=skip_cache_miss,
            use_cache=use_cache,
        ),
        {},
    )


def experiment_timegen1(
    rows,
    n_samples,
    output_folder,
    selected_metrics=None,
    max_parallel=1,
    skip_cache_miss=False,
    use_cache=True,
):
    from cik_benchmark.baselines.timegen import timegen1

    return (
        evaluate_all_rows(
            rows=rows,
            method_callable=timegen1,
            n_samples=n_samples,
            output_folder=output_folder / "timegen1",
            selected_metrics=selected_metrics,
            max_parallel=max_parallel,
            skip_cache_miss=skip_cache_miss,
            use_cache=use_cache,
        ),
        {},
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-samples", type=int, default=25)
    parser.add_argument(
        "--metrics",
        type=str,
        default="TWCRPS",
        help="Comma-separated metrics to compute, e.g. TWCRPS,MAE,RMSE,CAWE,DTR",
    )
    parser.add_argument("--output", type=str, default=str(PROJECT_ROOT / "outputs" / "benchmark_results"))
    parser.add_argument("--exp-spec", type=str)
    parser.add_argument(
        "--parquet",
        type=str,
        default=os.environ.get(
            "CIK_PARQUET_PATH",
            str(PROJECT_ROOT / "data" / "test-00000-of-00001.parquet"),
        ),
    )
    parser.add_argument("--list-exps", action="store_true")
    parser.add_argument("--skip-cache-miss", action="store_true")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--cap", type=float)
    parser.add_argument("--max-rows", type=int, default=None)
    args = parser.parse_args()
    selected_metrics = [m.strip().upper() for m in args.metrics.split(",") if m.strip()]
    if not selected_metrics:
        raise ValueError("--metrics must include at least one metric")
    if "TWCRPS" in selected_metrics and args.n_samples < 2:
        raise ValueError("--n-samples must be >= 2 for CRPS-based metrics.")

    if args.list_exps:
        print("Available experiments:")
        exp_funcs = [
            v for k, v in globals().items() if k.startswith("experiment_") and inspect.isfunction(v)
        ]
        for func in exp_funcs:
            signature = inspect.signature(func)
            params = [
                name
                for name in signature.parameters.keys()
                if name
                not in [
                    "rows",
                    "n_samples",
                    "output_folder",
                    "selected_metrics",
                    "skip_cache_miss",
                    "use_cache",
                ]
            ]
            print(f"\t{func.__name__}({', '.join(params)})")
        return

    output_folder = Path(args.output)
    with open(args.exp_spec, "r") as f:
        exp_spec = json.load(f)

    logger.info("Loading parquet rows from %s", args.parquet)
    rows_df = pd.read_parquet(args.parquet)
    if args.max_rows is not None:
        rows_df = rows_df.iloc[: args.max_rows]
    rows = rows_df.to_dict(orient="records")
    logger.info("Loaded %s rows", len(rows))

    for exp in exp_spec:
        current_results = {}
        exp_label = exp["label"]
        print(f"Running experiment: {exp_label}")
        config = {k: v for k, v in exp.items() if k not in ["method", "label"]}
        config.update(
            {
                "rows": rows,
                "n_samples": args.n_samples,
                "output_folder": output_folder / exp_label,
                "selected_metrics": selected_metrics,
                "skip_cache_miss": args.skip_cache_miss,
                "use_cache": not args.no_cache,
            }
        )
        config_print = dict(config)
        config_print["rows"] = f"<{len(rows)} rows>"
        print(f"\tConfig: {config_print}")

        function = globals().get(f"experiment_{exp['method']}")
        if function is None:
            available = sorted(
                [k.removeprefix("experiment_") for k, v in globals().items() if k.startswith("experiment_") and inspect.isfunction(v)]
            )
            raise ValueError(f"Unknown method '{exp['method']}'. Available methods: {available}")

        res, extra_info = function(**config)
        if isinstance(res, list):
            current_results.update({f"{exp_label}_{k}": v for k, v in res})
        else:
            current_results[exp_label] = res

        current_results_df, missing, errors = compile_results(current_results, cap=args.cap)
        print(current_results_df)
        print("Number of missing results:", {k: len(v) for k, v in missing.items()})
        print("Number of errors:", {k: len(v) for k, v in errors.items()})
        print("Extra info:", extra_info)

        (output_folder / exp_label).mkdir(parents=True, exist_ok=True)
        filename = "results.csv" if not args.cap else f"results-cap-{args.cap}.csv"
        current_results_df.to_csv(output_folder / exp_label / filename)
        for metric_name in selected_metrics:
            metric_df, _, _ = compile_results_for_metric(current_results, metric_name, cap=args.cap)
            metric_filename = (
                f"results_{metric_name}.csv" if not args.cap else f"results_{metric_name}-cap-{args.cap}.csv"
            )
            metric_df.to_csv(output_folder / exp_label / metric_filename)
        multiheader_df = compile_results_multiheader(current_results, selected_metrics, cap=args.cap)
        multiheader_filename = (
            "results_multiheader.csv"
            if not args.cap
            else f"results_multiheader-cap-{args.cap}.csv"
        )
        multiheader_df.to_csv(output_folder / exp_label / multiheader_filename)
        with open(output_folder / exp_label / "missing.json", "w") as f:
            json.dump(missing, f)
        with open(output_folder / exp_label / "errors.json", "w") as f:
            json.dump(errors, f)


if __name__ == "__main__":
    main()
