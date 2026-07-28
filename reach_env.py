from pathlib import Path
import gymnasium as gym
from gymnasium import spaces
import mujoco as mj
import numpy as np
import observe as ob
import mymath as mt
import reward as rw

class MujocoReachEnv(gym.Env):

    def __init__(self, max_episode_steps=200):
        super().__init__()

        xml_path = Path(__file__).parent / "assets" / "wheelleg.xml"
        self.model = mj.MjModel.from_xml_path(str(xml_path))
        self.data = mj.MjData(self.model)

        self.frame_skip = 100
        self.max_episode_steps = max_episode_steps
        self.current_step = 0




        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(6,),
            dtype=np.float32,
        )

    
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(23,),
            dtype=np.float32,
        )

        self.control_low = np.array(
            [-25.0, -25.0, -25.0, -25.0, -25.0, -25.0],
            dtype=np.float32,
        )

        self.control_high = np.array(
            [25.0, 25.0, 25.0, 25.0, 25.0, 25.0],
            dtype=np.float32,
        )

    def reset(self, seed=None, options=None):
        super().reset(seed = seed)

        self.current_step = 0

        mj.mj_resetData(self.model, self.data)

        self.data.ctrl[:] = 0.0
        self.data.qvel[:] = 0.0
        self.last_action = 0.0

        mj.mj_forward(self.model, self.data)

        observation = ob.observe(self.data)
        info = {}

        return observation, info

    def step(self, action):
        self.current_step += 1

        action = np.asarray(
            action,
            dtype = np.float32,
        )

        action = np.clip(
            action,
            -1.0,
            1.0,
        )

        joint_ctrl = mt.scale(action, self.control_low, self.control_high)

        self.data.ctrl=joint_ctrl

        for _ in range(self.frame_skip):
            mj.mj_step(self.model, self.data)

        observation = ob.observe(self.data)

        state = "station"
        reward = rw.calculate_reward(state, self.data)

        truncated = self.current_step >= self.max_episode_steps

        body_height = self.data.joint("body_float").qpos[2]

        fallen = body_height < 0.0

        terminated = bool(
            fallen
        )

        info = {
            "body_height": body_height,
            "fallen": bool(fallen),
            "is_success": False,
        }

        return observation, float(reward), terminated, truncated, info

    def close(self):
        pass
                



            