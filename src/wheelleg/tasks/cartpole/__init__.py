from src.tasks.cartpole.cartpole_env_cfg import (
  wheelleg_stand_cfg,
  wheelleg_ppo_runner_cfg,
)

from src.tasks.registry import register_mjlab_task

register_mjlab_task(
    task_id = "wheelleg_standing",
    env_cfg = wheelleg_stand_cfg(),
    play_env_cfg = wheelleg_stand_cfg(play=True),
    rl_cfg = wheelleg_ppo_runner_cfg(),
)