# Copyright 2026 Zhipu AI
# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""One-batch rollout/training pipeline using the shared serving lifecycle."""

import ray

from train import main
from vime.data.checkpoint import save_checkpoint
from vime.observability.logging_utils import configure_logger
from vime.ray.placement_group import create_training_models
from vime.utils.arguments import parse_args
from vime.utils.misc import should_run_periodic_action


def train(args, pgs, rollout_manager, num_rollout_per_epoch, restore_plan):
    assert not args.colocate, "Colocation is not supported for async training."
    actor_model, critic_model = create_training_models(args, pgs, rollout_manager)
    actor_model.update_weights()
    ray.get(rollout_manager.training_ready.remote())
    if args.check_weight_update_equal:
        ray.get(rollout_manager.check_weights.remote(action="compare"))

    pending = rollout_manager.generate.remote(args.start_rollout_id)
    for rollout_id in range(args.start_rollout_id, args.num_rollout):
        if pending is not None:
            rollout_data_ref = ray.get(pending)
            pending = None
        if rollout_id + 1 < args.num_rollout:
            pending = rollout_manager.generate.remote(rollout_id + 1)

        actor_trains = not args.use_critic or rollout_id >= args.num_critic_only_steps
        if args.use_critic:
            values = critic_model.async_train(rollout_id, rollout_data_ref)
            ray.get(
                actor_model.async_train(rollout_id, rollout_data_ref, external_data=values) if actor_trains else values
            )
        else:
            ray.get(actor_model.async_train(rollout_id, rollout_data_ref))
        ray.get(rollout_manager.training_completed.remote(rollout_id))

        save = should_run_periodic_action(rollout_id, args.save_interval, num_rollout_per_epoch, args.num_rollout)
        # Finish the prefetched batch before snapshotting or pushing weights.
        # Its result is retained for the next training iteration.
        if pending is not None:
            rollout_data_ref = ray.get(pending)
            pending = None
        was_paused = ray.get(rollout_manager.pause_rollout_admission.remote())
        if save:
            save_checkpoint(args, rollout_id, actor_model, critic_model, rollout_manager, actor_trains=actor_trains)
        actor_model.update_weights()
        if rollout_id + 1 < args.num_rollout:
            ray.get(rollout_manager.resume_rollout_admission.remote(was_paused))
        if not args.offload_train:
            (actor_model if actor_trains else critic_model).clear_memory()
        if should_run_periodic_action(rollout_id, args.eval_interval, num_rollout_per_epoch):
            ray.get(rollout_manager.eval.remote(rollout_id))


if __name__ == "__main__":
    args, restore_plan = parse_args(return_restore_plan=True)
    configure_logger()
    main(args, restore_plan, train_fn=train)
