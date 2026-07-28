from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
import os
from reach_env import MujocoReachEnv

def make_env():
    return Monitor(MujocoReachEnv(max_episode_steps = 200))

if __name__ == "__main__":

    test_env = MujocoReachEnv()
    check_env(test_env, warn = True)
    test_env.close()

    env = DummyVecEnv([make_env])

    checkpoint_callback = CheckpointCallback(
        save_freq = 100_000,
        save_path = "./checkpoints",
        name_prefix = "ppo_reach",
    )
    model_path = "ppo_mujoco_reach.zip"
    if(os.path.exists(model_path)):
        print("已发现模型继续训练")
        model = PPO.load(model_path, env)
    else:
        print("无模型，开始重新训练")
        model = PPO(
            policy="MlpPolicy",
            env=env,
            learning_rate=6e-4,
            n_steps=2048,
            batch_size=256,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            ent_coef=0.0001,
            verbose=1,
            tensorboard_log="./tensorboard/",
            device="auto",
        )

    model.learn(
        total_timesteps=100_000,
        callback=checkpoint_callback,
        progress_bar=True,
        reset_num_timesteps=False
    )

    model.save("ppo_mujoco_reach")
    env.close()