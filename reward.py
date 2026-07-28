import numpy as np
import mymath as mt


def calculate_reward(state, data):
    if (state == "station"):
        reward = 0.0
        reward -= float(np.sum(data.joint("body_float").qvel ** 2))
        reward -= 4.0 * float(np.sum(mt.quat_to_eular(data.joint("body_float").qpos[3], data.joint("body_float").qpos[4], data.joint("body_float").qpos[5], data.joint("body_float").qpos[6]) ** 2))
        target_z = 0.5
        reward -= 1.5 * float((data.joint("body_float").qpos[2]-target_z)**2)
        reward -= 0.5 * float((data.joint("leftlink1_j").qvel[0]**2 + data.joint("leftlink2_j").qvel[0]**2 + data.joint("rightlink1_j").qvel[0]**2 + data.joint("rightlink2_j").qvel[0]**2))
        reward -= 1.0 * float((data.joint("leftwheel_j").qvel[0]**2 + data.joint("rightwheel_j").qvel[0]**2))
        reward -= 3.0 * float((data.joint("leftlink1_j").qpos[0] - data.joint("rightlink1_j").qpos[0])**2)
        if((data.joint("body_float").qpos[2]-target_z)**2 < 0.001):
            reward += 430
            if((data.joint("body_float").qpos[2]-target_z)**2 < 0.001) and ((data.joint("leftlink1_j").qpos[0] - data.joint("rightlink1_j").qpos[0])**2) < 0.01:
                reward += 1000



    return reward