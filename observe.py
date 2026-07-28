import mujoco as mj
import numpy as np

def observe(data):
    name_space = {
        #body
        "body",
        "leftlink1",
        "leftlink2",
        "leftwheel",
        "rightlink1",
        "rightlink2",
        "rightwheel",

        #site
        "body_site",

        #joint
        "body_float",
        "leftlink1_j",
        "leftlink2_j",
        "leftwheel_j",
        "rightlink1_j",
        "rightlink2_j",
        "rightwheel_j",

        #actuator
        "leftlink1_ctrl",
        "leftlink2_ctrl",
        "leftwheel_ctrl",
        "rightlink1_ctrl",
        "rightlink2_ctrl",
        "rightwheel_ctrl",
    
    }

    #position
    left_link1_pos = data.joint("leftlink1_j").qpos
    left_link2_pos = data.joint("leftlink2_j").qpos
    right_link1_pos = data.joint("rightlink1_j").qpos
    right_link2_pos = data.joint("rightlink2_j").qpos
    body_pos = data.joint("body_float").qpos

    #velocity
    left_link1_vel = data.joint("leftlink1_j").qvel
    left_link2_vel = data.joint("leftlink2_j").qvel
    right_link1_vel = data.joint("rightlink1_j").qvel
    right_link2_vel = data.joint("rightlink2_j").qvel
    body_vel = data.joint("body_float").qvel
    left_wheel_vel = data.joint("leftwheel_j").qvel
    right_wheel_vel = data.joint("rightwheel_j").qvel


    
    observation = np.concatenate([
        body_pos,
        left_link1_pos,
        left_link2_pos,
        right_link1_pos,
        right_link2_pos,
        body_vel,
        left_link1_vel,
        left_link2_vel,
        right_link1_vel,
        right_link2_vel,
        left_wheel_vel,
        right_wheel_vel,
    ])

    return observation.astype(np.float32)




    