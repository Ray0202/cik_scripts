import gc
import logging
import numpy as np
import os
import pickle
import tempfile
import torch
import time

from datetime import datetime
from types import SimpleNamespace

from openai import OpenAI
from llm_processes.helpers import construct_prompts, get_num_from_gen, process_generated_results
from llm_processes.hf_api import get_model_and_tokenizer
from llm_processes.parse_args import llm_map, parse_command_line
from llm_processes.prepare_data import prepare_data
from llm_processes.run_llm_process import run_llm_process

from .base import Baseline


VLLM_LLMP_MODELS = {
    "llama-3-70B-instruct-vllm": "meta-llama/Meta-Llama-3-70B-Instruct",
    "qwen2.5-7B-instruct-vllm": "Qwen/Qwen2.5-7B-Instruct",
}


class LLMPForecaster(Baseline):
    __version__ = "0.0.3"  # Modification will trigger re-caching

    def __init__(self, llm_type, use_context=True, dry_run=False):
        f"""
        Get predictions from LLM processes

        Parameters:
        -----------
        llm_type: str
            Type of LLM model to use. Options are: {llm_map.keys()} plus vLLM adapter keys.
        use_context: bool
            Whether to include context in the prompt
        dry_run: bool
            If true, the model and tokenizer are not loaded.
        """
        self.llm_type = llm_type
        self.use_context = use_context
        self.vllm_mode = llm_type in VLLM_LLMP_MODELS

        self.tmpdir = tempfile.TemporaryDirectory()
        self.output_dir = self.tmpdir.name
        self.input_data_path = f"{self.output_dir}/input_data.tmp"
        self.experiment_name = "llmp_runner"
        self.output_data_path = f"{self.output_dir}/{self.experiment_name}.pkl"

        self.llmp_args = {
            "--llm_type": llm_type,
            "--data_path": self.input_data_path,
            "--forecast": "true",
            "--autoregressive": "true",
            "--output_dir": self.output_dir,
            "--experiment_name": self.experiment_name,
            "--num_samples": None,
        }

        if self.vllm_mode:
            self.vllm_base_url = os.environ.get("CIK_LLMP_VLLM_BASE_URL", "http://127.0.0.1:8000/v1")
            self.vllm_api_key = os.environ.get("CIK_LLMP_VLLM_API_KEY", "EMPTY")
            self.vllm_model = os.environ.get("CIK_LLMP_VLLM_MODEL", VLLM_LLMP_MODELS[llm_type])
            self.client = None if dry_run else OpenAI(base_url=self.vllm_base_url, api_key=self.vllm_api_key)
            self.model, self.tokenizer = None, None
            logging.info("Using vLLM-backed LLMP forecaster with model %s at %s", self.vllm_model, self.vllm_base_url)
        elif not dry_run:
            logging.info("Loading model and tokenizer...")
            try:
                self.model, self.tokenizer = get_model_and_tokenizer(
                    llm_path=None, llm_type=self.llmp_args["--llm_type"]
                )
            except KeyError:
                raise ValueError(
                    f"Model type {self.llmp_args['--llm_type']} not supported. Options are: {list(llm_map.keys()) + list(VLLM_LLMP_MODELS.keys())}"
                )
        else:
            logging.info("Dry run: Model and tokenizer not loaded.")
            self.model, self.tokenizer = None, None
            self.client = None

    def _prepare_data(self, task_instance):
        logging.info("Preparing data for LLMP...")
        llmp_data = {}
        past_time = task_instance.past_time[task_instance.past_time.columns[-1]]
        future_time = task_instance.future_time[task_instance.future_time.columns[-1]]
        llmp_data["x_train"] = past_time.index.strftime("%Y-%m-%d %H:%M:%S").values
        llmp_data["x_test"] = future_time.index.strftime("%Y-%m-%d %H:%M:%S").values
        llmp_data["x_true"] = np.hstack((llmp_data["x_train"], llmp_data["x_test"]))
        llmp_data["x_ordering"] = {
            t: int(datetime.strptime(t, "%Y-%m-%d %H:%M:%S").timestamp())
            for t in llmp_data["x_true"]
        }
        llmp_data["y_train"] = past_time.values
        llmp_data["y_test"] = future_time.values
        llmp_data["y_true"] = np.hstack((llmp_data["y_train"], llmp_data["y_test"]))
        with open(self.llmp_args["--data_path"], "wb") as f:
            pickle.dump(llmp_data, f)

    def _load_results(self):
        logging.info("Loading results from LLMP...")
        with open(self.output_data_path, "rb") as f:
            results = pickle.load(f)
            samples = np.array(results["y_test"]).transpose()
        return samples

    def _make_prompt(self, task_instance):
        prompt = f"""
Forecast the future values of this time series, while considering the following
background knowledge, scenario, and constraints.

Background knowledge:
{task_instance.background}

Scenario:
{task_instance.scenario}

Constraints:
{task_instance.constraints}

"""
        self.llmp_args["--prefix"] = prompt

    def _build_vllm_args(self, n_samples):
        return SimpleNamespace(
            seed=1,
            output_dir=self.output_dir,
            experiment_name=self.experiment_name,
            data_path=self.input_data_path,
            llm_path=None,
            llm_type=self.llm_type,
            mode="sample_only",
            prompt_ordering="sequential",
            forecast=True,
            autoregressive=True,
            sort_x_test=False,
            prefix=self.llmp_args.get("--prefix", ""),
            x_prefix="",
            y_prefix=", ",
            break_str="\n",
            num_decimal_places_x=0,
            num_decimal_places_y=2,
            batch_size=1,
            num_samples=n_samples,
            temperature=1.0,
            top_p=0.9,
            max_generated_length=7,
            y_min=None,
            y_max=None,
        )

    def _vllm_generate_one(self, prompt, temperature, top_p, max_new_tokens):
        messages = [
            {
                "role": "system",
                "content": "You are a numeric forecasting model. Reply with only the next numeric value, with no explanation, units, or extra text.",
            },
            {"role": "user", "content": prompt},
        ]
        response = self.client.chat.completions.create(
            model=self.vllm_model,
            messages=messages,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_new_tokens,
        )
        return response.choices[0].message.content.strip()

    def _run_vllm_process(self, args):
        results = prepare_data(args)
        results["gen"] = [[] for _ in range(len(results["data"]["x_test"]))]
        x_train_current = [results["data"]["x_train"] for _ in range(args.num_samples)]
        y_train_current = [results["data"]["y_train"] for _ in range(args.num_samples)]
        prompts = [[] for _ in range(len(results["data"]["x_test"]))]

        for idx, x in enumerate(results["data"]["x_test"]):
            samples = [[] for _ in range(args.num_samples)]
            per_sample_prompts = [[] for _ in range(args.num_samples)]
            for sample_index in range(args.num_samples):
                prompt = construct_prompts(
                    x_train=x_train_current[sample_index],
                    y_train=y_train_current[sample_index],
                    x_test=np.array([x]),
                    prefix=args.prefix,
                    x_prefix=args.x_prefix,
                    y_prefix=args.y_prefix,
                    break_str=args.break_str,
                    dim_x=results["dim_x"],
                    dim_y=results["dim_y"],
                    num_decimal_x=args.num_decimal_places_x,
                    num_decimal_y=args.num_decimal_places_y,
                    order=args.prompt_ordering,
                    add_spaces=False,
                    x_ordering=results["data"].get("x_ordering"),
                )[0]
                per_sample_prompts[sample_index] = prompt

                generated_text = None
                generated_value = None
                for _ in range(8):
                    candidate = self._vllm_generate_one(
                        prompt=prompt,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        max_new_tokens=args.max_generated_length,
                    )
                    parsed = get_num_from_gen(
                        gen=candidate,
                        break_str=args.break_str,
                        dim_y=results["dim_y"],
                        max_generated_length=args.max_generated_length,
                        num_decimal_places_y=args.num_decimal_places_y,
                    )
                    if parsed is not None:
                        generated_text = candidate
                        generated_value = parsed
                        break

                if generated_value is None:
                    fallback = float(y_train_current[sample_index][-1])
                    generated_text = str(fallback)
                    generated_value = fallback

                if results["dim_x"] > 1:
                    x_train_current[sample_index] = np.append(
                        x_train_current[sample_index], np.expand_dims(np.array(x), axis=0), axis=0
                    )
                else:
                    x_train_current[sample_index] = np.append(x_train_current[sample_index], np.array(x))

                if results["dim_y"] > 1:
                    y_train_current[sample_index] = np.append(
                        y_train_current[sample_index], np.expand_dims(np.array(generated_value), axis=0), axis=0
                    )
                else:
                    y_train_current[sample_index] = np.append(y_train_current[sample_index], np.array(generated_value))

                samples[sample_index] = generated_text

            results["gen"][idx] += samples
            prompts[idx] += per_sample_prompts

        results["prompts"] = prompts
        results = process_generated_results(
            gen_results=results,
            break_str=args.break_str,
            dim_y=results["dim_y"],
            max_generated_length=args.max_generated_length,
            num_decimal_places_y=args.num_decimal_places_y,
        )
        with open(self.output_data_path, "wb") as f:
            pickle.dump(results, f)
        return results

    def __call__(self, task_instance, n_samples):
        starting_time = time.time()
        logging.info("Forecasting with LLMP...")
        self._prepare_data(task_instance)

        logging.info("Preparing prompt...")
        if self.use_context:
            self._make_prompt(task_instance)
        else:
            if "--prefix" in self.llmp_args:
                del self.llmp_args["--prefix"]

        self.llmp_args["--num_samples"] = str(n_samples)
        start_inference = time.time()

        if self.vllm_mode:
            logging.info("Running LLMP through vLLM API...")
            args = self._build_vllm_args(n_samples)
            self._run_vllm_process(args)
        else:
            logging.info("Running LLM process...")
            llmp_args = parse_command_line(
                [item for pair in self.llmp_args.items() for item in pair]
            )
            run_llm_process(args=llmp_args, model=self.model, tokenizer=self.tokenizer)

        end_inference = time.time()
        samples = self._load_results()
        extra_info = {
            "inference_time": end_inference - start_inference,
            "total_time": time.time() - starting_time,
        }
        return samples[:, :, None], extra_info

    @property
    def cache_name(self):
        args_to_include = ["llm_type", "use_context"]
        return f"{self.__class__.__name__}_" + "_".join(
            [f"{k}={getattr(self, k)}" for k in args_to_include]
        )
