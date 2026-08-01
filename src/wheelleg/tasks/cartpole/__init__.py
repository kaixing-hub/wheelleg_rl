from wheelleg.tasks.cartpole.cartpole_env_cfg import (
  wheelleg_ppo_runner_cfg,
  wheelleg_stand_cfg,
)
from mjlab.tasks.registry import register_mjlab_task

register_mjlab_task(
  task_id="Wheelleg-Stand",
  env_cfg=wheelleg_stand_cfg(),
  play_env_cfg=wheelleg_stand_cfg(play=True),
  rl_cfg=wheelleg_ppo_runner_cfg(),
)
