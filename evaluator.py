import time

import mujoco.viewer
from stable_baselines3 import PPO

from reach_env import MujocoReachEnv


if __name__ == "__main__":
    env = MujocoReachEnv(max_episode_steps = 200)
    model = PPO.load("ppo_mujoco_reach")

    observation, info = env.reset()

    control_period = (
        env.model.opt.timestep * env.frame_skip
    )

    with mujoco.viewer.launch_passive(
        env.model,
        env.data,
    ) as viewer:

        while viewer.is_running():
            start_time = time.time()

            action, _ = model.predict(
                observation,
                deterministic=True,
            )

            observation, reward, terminated, truncated, info = env.step(
                action
            )

            viewer.sync()

            if terminated or truncated:
                print(
                    f"回合结束："
                    f"success={info['is_success']}, "
                )

                observation, info = env.reset()

            elapsed = time.time() - start_time
            remaining = control_period - elapsed

            if remaining > 0:
                time.sleep(remaining)

    env.close()