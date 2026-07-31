from __future__ import annotations

import math as mt
import numpy as np
from pathlib import Path
from typing import TYPE_CHECKING

import mujoco
import torch

from mjlab.actuator.xml_actuator import XmlActuatorCfg
from mjlab.entity import Entity, EntityArticulationInfoCfg, EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import (
  joint_pos_rel,
  joint_vel_rel,
  reset_joints_by_offset,
  time_out,
)
from mjlab.envs.mdp.actions import JointEffortActionCfg
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import (
  ObservationGroupCfg,
  ObservationTermCfg,
)
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import (
  RslRlModelCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlPpoAlgorithmCfg,
)
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.viewer import ViewerConfig



if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_WHEELLEG_XML: Path = Path(__file__).parent / "wheelleg_stand.xml"
_WHEELLEG_CFG = SceneEntityCfg(
  "body",
  joint_names = (
    ".*_link1_j",
    ".*_link2_j",
    ".*_wheel_j",
  )
)
def _get_spec() -> mujoco.MjSpec:
  return mujoco.MjSpec.from_file(str(_WHEELLEG_XML))


_WHEELLEG_ARTICULATION = EntityArticulationInfoCfg(
  actuators = (XmlActuatorCfg(target_names_expr = (
    ".*_link1_j",
    ".*_link2_j",
    ".*_wheel_j",
  )))
)

_WHEELLEG_INIT = EntityCfg.InitialStateCfg(
  pos = (0.0, 0.0, 0.65),
  joint_pos = {
    ".*_link1_j": 0.0,
    ".*_link2_j": 0.0,
    ".*_wheel_j": 0.0,
  },
  joint_vel = {".*": 0.0},
)

_BALANCE_INIT = EntityCfg.InitialStateCfg(
  pos = (0.0, 0.0, 0.5),
  joint_pos = {
    ".*": random.uniform(-1.5, 1.5),
  },
  joint_vel = {
    ".*": 0.0
  },
)

def _get_wheelleg_cfg() -> EntityCfg:
  return EntityCfg(
    spec_fn = _get_spec,
    articulation = _WHEELLEG_ARTICULATION,
    init_state = _WHEELLEG_INIT,
  )

# observations,
def quat_to_euler(w, x, y, z):
    pitch = mt.asin(2*(w*y - x*z))
    roll = mt.atan2(2*(w*x + y*z), 1 - 2*(x**2 + y**2))
    yaw = mt.atan2(2*(w*z + x*y), 1 - 2*(y**2 + z**2))

    euler = np.array(
        [roll, pitch, yaw],
        dtype=np.float64,
    )

    return euler

def wheelleg_body_pos(
    env: ManagerBasedRlEnv,
    asset_cfg: _WHEELLEG_CFG,
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
#   angle = asset.data.joint_pos[:, asset_cfg.joint_ids]
  body_pos = asset.data.body_com_pos_w
  body_quat = asset.data.body_com_quat_w
  body_euler = quat_to_euler(body_quat)

  return torch.cat([body_pos, body_euler], dim = -1)

def wheelleg_body_vel(
    env: ManagerBasedRlEnv,
    asset_cfg: _WHEELLEG_CFG,
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  body_vel = asset.data.body_com_lin_vel_w
  body_angle_vel = asset.data.body_com_ang_vel_w

  return torch.cat([body_vel, body_angle_vel], dim = -1)


# Rewards
_GAUSSIAN_SCALE = mt.sqrt(-2 * mt.log(0.1))
_QUADRATIC_SCALE = mt.sqrt(1 - 0.1)

def _gaussian_tolerance(x: torch.Tensor, margin: float) -> torch.Tensor:
  if margin == 0:
    return (x == 0).float()
  scaled = x / margin * _GAUSSIAN_SCALE
  return torch.exp(-0.5 * scaled**2)


def _quadratic_tolerance(x: torch.Tensor, margin: float) -> torch.Tensor:
  if margin == 0:
    return (x == 0).float()
  scaled = x / margin * _QUADRATIC_SCALE
  return torch.clamp(1 - scaled**2, min=0.0)

def wheelleg_smooth_reward(
    env: ManagerBasedRlEnv,
    wheelleg: SceneEntityCfg = _WHEELLEG_CFG,
) -> torch.Tensor:
  asset: Entity = env.scene[cart_cfg.name]

  body_euler = quat_to_euler(asset.data.body_com_quat_w)
  body_euler_cos = torch.cos(body_euler)
  upright = (body_euler_cos + 1) / 2

  body_pos = asset.data.body_com_pos_w
  target_pos = [0.0, 0.0, 0.5]
  distance_pos = body_pos - target_pos
  centered = (1 + _quadratic_tolerance(distance_pos, margin = 0.3))

  control = env.action_manager.action.squeeze(-1)
  small_control = (4 + _quadratic_tolerance(control, margin=1.0)) / 5

  body_vel = asset.data.body_com_lin_vel_w
  body_angle_vel = asset.data.body_com_ang_vel_w
  small_velocity = (1 + _gaussian_tolerance(body_vel)) / 2
  small_angle_velocity = (1 + _gaussian_tolerance(body_angle_vel)) / 2

  return upright * centered * small_control * small_velocity * small_angle_velocity

def _make_env_cfg() -> ManagerBasedRlEnvCfg:
  wheelleg_cfg = SceneEntityCfg(
  "body",
  joint_names = (
    ".*_link1_j",
    ".*_link2_j",
    ".*_wheel_j",
  )
)

  actor_terms = {
    "wheelleg_pos": ObservationTermCfg(
      func = joint_pos_rel,
      params = {"asset_cfg": wheelleg_cfg},
    ),
    "wheelleg_body_pos": ObservationTermCfg(
      func = wheelleg_body_pos,
      params = {"asset_cfg": wheelleg_cfg},
    ),
    "wheelleg_vel": ObservationTermCfg(
      func = joint_vel_rel,
      params = {"asset_cfg": SceneEntityCfg("body")},
    ),
    "wheelleg_body_vel" : ObservationTermCfg(
      func = wheelleg_body_vel,
      params = {"asset_cfg" : SceneEntityCfg("body")}
    )
  }

  observations = {
    "actor": ObservationGroupCfg(actor_terms, enable_corruption=True),
    "critic": ObservationGroupCfg({**actor_terms}),
  }

  actions: dict[str, ActionTermCfg] = {
    "effort": JointEffortActionCfg(
      entity_name = "body",
      actuator_names = (
        ".*_link1_ctrl",
        ".*_link2_ctrl",
        ".*_wheel_ctrl",
      ),
      scale = 1.0,
    ),
  }

  events = {
    "reset_legs": EventTermCfg(
      func = reset_joints_by_offset,
      mode = "reset" ,
      params = {
        "position_range": (-0.01, 0.01),
        "velocity_range": (0.0, 0.0),
        "asset_cfg": wheelleg_cfg,
      }
    )
  }

  rewards = {
    "smooth_reward": RewardTermCfg(
      func = wheelleg_smooth_reward,
      weight = 1.0,
      params = {"wheelleg_cfg": wheelleg_cfg}
    )
  }

  terminations = {
    "time_out": TerminationTermCfg(func=time_out, time_out=True),
  }

  return ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=TerrainEntityCfg(terrain_type="plane"),
      entities={"body": _get_wheelleg_cfg()},
      num_envs=1,
      env_spacing=4.0,
    ),
    observations=observations,
    actions=actions,
    events=events,
    rewards=rewards,
    terminations=terminations,
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name="wheelleg",
      body_name="body",
      distance=4.0,
      elevation=-15.0,
      azimuth=0.0,
    ),
    sim=SimulationCfg(
      mujoco=MujocoCfg(timestep=0.002, disableflags=("contact",)),
    ),
    decimation=10,
    episode_length_s=15.0,
  )

def wheelleg_stand_cfg(
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
  cfg = _make_env_cfg()
  if play:
    cfg.episode_length_s = 1e10
    cfg.observations["actor"].enable_corruption = False
  return cfg

def wheelleg_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(64, 64),
      activation="elu",
      obs_normalization=False,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
      },
    ),
    critic=RslRlModelCfg(
      hidden_dims=(256, 256),
      activation="elu",
      obs_normalization=True,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.01,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=6.0e-4,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
    ),
    experiment_name="cartpole",
    save_interval=50,
    num_steps_per_env=32,
    max_iterations=500,
  )
