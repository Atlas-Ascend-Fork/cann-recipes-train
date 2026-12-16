# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Attach Gym task hooks, then enter the unchanged Vime training driver."""
import asyncio
from dataclasses import asdict, replace
import importlib
import json
import os
from pathlib import Path

from npu_opgen.agentic_rl.cann_bench_gym.config import (
    INTERVAL_CREDIT_MODES,
    GymConfig,
    parse_sampling_extras,
    resolve_sampling_extras,
    validate_thinking_budget,
)
from npu_opgen.agentic_rl.cann_bench_gym.gym_episode import GymClient


def add_example_arguments(parser):
    parser.add_argument(
        "--experiment-name", default=None, help="Experiment label used as the default evaluation alias.",
    )
    parser.add_argument("--gym-environment-url", help="Gym service origin.")
    parser.add_argument("--gym-generation-read-timeout-seconds", type=float, help="Adapter-to-vLLM read timeout.")
    parser.add_argument(
        "--rollout-thinking-token-budget", type=int, default=None,
        help="Per-model-call thinking budget for Gym Pi; requires vLLM reasoning boundaries.",
    )
    parser.add_argument(
        "--rollout-extra-sampling-params", type=parse_sampling_extras, default=None,
        help="JSON object of additional vLLM sampling options for Gym model calls.",
    )
    return parser


def _enable_interval_credit(args, config):
    if config.harness != "pi":
        raise ValueError("Evaluation interval credit currently requires Gym Pi")
    if getattr(args, "custom_advantage_function_path", None):
        raise ValueError("Gym interval credit owns the custom advantage hook")
    if getattr(args, "custom_train_data_postprocess_path", None):
        raise ValueError("Gym interval credit owns the training-data postprocess hook")
    args.custom_advantage_function_path = "npu_opgen.agentic_rl.cann_bench_gym.credit.compute_advantages"
    args.custom_train_data_postprocess_path = "npu_opgen.agentic_rl.cann_bench_gym.credit.postprocess_train_data"
    args.rewards_normalization = config.credit_mode != "discounted_score"
    args.grpo_std_normalization = False
    args.normalize_advantages = False


def _validate_rollout_options(args):
    if args.rollout_top_p != 1.0 or args.rollout_top_k not in (-1, 0):
        raise ValueError("Gym does not replay sampling masks; use --rollout-top-p 1 and --rollout-top-k -1 (or 0)")
    if args.group_rm or getattr(args, "use_sampling_mask_replay", False):
        raise ValueError("Gym A requires group-rm and sampling replay disabled")
    if getattr(args, "custom_rm_path", None) or getattr(args, "custom_convert_samples_to_train_data_path", None):
        raise ValueError("Gym supplies rewards and uses the public training-data conversion")


def configure(args):
    if getattr(args, "apply_chat_template", False):
        raise ValueError("Gym input is task material, not model messages; remove --apply-chat-template")
    prompt_limit = getattr(args, "rollout_max_prompt_len", None)
    inferred_limit = (getattr(args, "rollout_max_context_len", None) or 0) - 1
    if prompt_limit is not None and prompt_limit != inferred_limit:
        raise ValueError("Gym renders its prompt at runtime; do not filter material rows by prompt length")
    # The public parser fills context_len - 1 before this task hook runs.
    # That is a generation default, not a length filter on material rows.
    args.rollout_max_prompt_len = None
    if getattr(args, "train_backend", None) == "torchtitan":
        # Set on the training actors too: Ray does not forward arbitrary driver
        # environment variables, and long packed logits need growable blocks.
        args.train_env_vars = {
            "PYTORCH_NPU_ALLOC_CONF": os.environ.get("PYTORCH_NPU_ALLOC_CONF", "expandable_segments:True"),
            **(getattr(args, "train_env_vars", None) or {}),
        }
    gym_defaults = {
        key: getattr(args, f"gym_{key}", None)
        for key in ("environment_url", "generation_read_timeout_seconds")
    }
    config = GymConfig(**(
        {key: value for key, value in gym_defaults.items() if value is not None}
        | (getattr(args, "cann_gym", None) or {})
    ))
    _, scoring_info = config.resolve_scoring(getattr(args, "cann_scoring", None))
    config = replace(config, scoring_function_path=scoring_info["function_path"])
    args.cann_scoring = {key: value for key, value in scoring_info.items() if key != "source_file_sha256"}
    config = replace(config, archive_dir=str(Path(
        os.environ.get("CANN_ARCHIVE_DIR") or config.archive_dir,
    ).resolve()))
    if config.eval_alias is None and getattr(args, "experiment_name", None) is not None:
        config = replace(config, eval_alias=args.experiment_name)
    config.token()  # Fail on the driver, before loading model workers.
    _validate_rollout_options(args)
    args.cann_gym = asdict(config)
    archive_hook = "npu_opgen.agentic_rl.cann_bench_gym.trajectory.archive_sample"
    args.rollout_sample_hook_path = [archive_hook, *[
        path for path in (getattr(args, "rollout_sample_hook_path", None) or []) if path != archive_hook
    ]]
    args.custom_generate_function_path = "npu_opgen.agentic_rl.cann_bench_gym.generate.generate"
    if not getattr(args, "custom_reward_post_process_path", None):
        args.custom_reward_post_process_path = "npu_opgen.agentic_rl.cann_bench_gym.credit.postprocess_rewards"
    args.custom_eval_rollout_log_function_path = "npu_opgen.agentic_rl.cann_bench_gym.trajectory.log_eval"
    return config


def _episode_timeout(config):
    if config.episode_timeout is not None:
        return config.episode_timeout
    token_file = os.environ.get(config.control_token_env + "_FILE")
    if not token_file:
        return config.episode_wait_seconds
    path = Path(token_file).with_name("runtime.json")
    if not path.is_file():
        return config.episode_wait_seconds
    try:
        spec = json.loads(path.read_text(encoding="utf-8"))
        environment = spec["gym_config"]["environment"]["environment_servers"]["single_agent_turn"]
        timeout = environment["default_episode_timeout_seconds"]
        if timeout is None:
            return config.episode_wait_seconds
        # Leave one HTTP request window to collect the Gym receipt.
        return timeout + environment["cleanup_timeout_seconds"] + config.request_timeout
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ValueError(
            f"Cannot read Gym episode/cleanup timeouts from {path}; "
            "check the deployment runtime.json or set cann_gym.episode_timeout explicitly"
        ) from error


async def prepare_runtime(args, config):
    """Discover the existing Gym harness before loading expensive model workers."""
    async with GymClient(config) as client:
        info = await client.describe()
    config = replace(config, harness=info["harness"], protocol=info["protocol"],
                     evaluation_progress=info.get("evaluation_progress") is True,
                     episode_timeout=_episode_timeout(config))
    validate_thinking_budget(args, config, resolve_sampling_extras(args).get("thinking_token_budget"))
    if config.credit_mode in INTERVAL_CREDIT_MODES:
        _enable_interval_credit(args, config)
    args.cann_gym = asdict(config)
    return config


def main():
    from npu_opgen.rl.cann_bench_single_turn.run import worker_environment

    prepared_environment = worker_environment()
    from vime.utils.arguments import parse_args
    args = parse_args(add_custom_arguments=add_example_arguments)
    config = asyncio.run(prepare_runtime(args, configure(args)))
    entrypoint = os.environ.get("TRAIN_ENTRYPOINT", "train_async.py")
    if entrypoint not in {"train.py", "train_async.py"}:
        raise ValueError("Only native sync / single-step async entrypoints are supported")
    import ray
    options = {"address": os.environ.get("RAY_ADDRESS", "auto")}
    if options["address"] == "local" and os.environ.get("VIME_RAY_TEMP_DIR"):
        options["_temp_dir"] = os.environ["VIME_RAY_TEMP_DIR"]
    if not os.environ.get("RAY_JOB_CONFIG_JSON_ENV_VAR"):
        token_env = config.control_token_env
        file_env = token_env + "_FILE"
        token_file = os.environ.get(file_env)
        credentials = ({file_env: str(Path(token_file).absolute())} if token_file
                       else {token_env: config.token(), file_env: ""})
        options["runtime_env"] = {"env_vars": prepared_environment | credentials}
    ray.init(**options)
    importlib.import_module(entrypoint.removesuffix(".py")).train(args)


if __name__ == "__main__":
    main()
