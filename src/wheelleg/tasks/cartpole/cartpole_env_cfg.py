"""Standing task for the wheel-legged robot."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import mujoco
import torch

from mjlab.actuator.xml_actuator import XmlActuatorCfg
from mjlab.entity import Entity, EntityArticulationInfoCfg, EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import (
  base_ang_vel,
  base_lin_vel,
  joint_pos_rel,
  joint_vel_rel,
  projected_gravity,
  reset_joints_by_offset,
  root_height_below_minimum,
  time_out,
)
from mjlab.envs.mdp.actions import JointEffortActionCfg
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.viewer import ViewerConfig

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_WHEELLEG_XML = Path(__file__).parent / "wheelleg_stand.xml"
_ROBOT_CFG = SceneEntityCfg("body")
_JOINT_CFG = SceneEntityCfg(
  "body", joint_names=(".*link1_j", ".*link2_j", ".*wheel_j")
)
_LEFT_LEG_CFG = SceneEntityCfg(
  "body",
  joint_names=("leftlink1_j", "leftlink2_j"),
  preserve_order=True,
)
_RIGHT_LEG_CFG = SceneEntityCfg(
  "body",
  joint_names=("rightlink1_j", "rightlink2_j"),
  preserve_order=True,
)


def _get_spec() -> mujoco.MjSpec:
  return mujoco.MjSpec.from_file(str(_WHEELLEG_XML))


_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(
    XmlActuatorCfg(target_names_expr=(".*link1_j", ".*link2_j", ".*wheel_j")),
  )
)

_INITIAL_STATE = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.68),
  joint_pos={".*link1_j": 0.0, ".*link2_j": 0.0, ".*wheel_j": 0.0},
  joint_vel={".*": 0.0},
)


def _get_wheelleg_cfg() -> EntityCfg:
  return EntityCfg(
    spec_fn=_get_spec,
    articulation=_ARTICULATION,
    init_state=_INITIAL_STATE,
  )


def standing_reward(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _ROBOT_CFG,
  left_leg_cfg: SceneEntityCfg = _LEFT_LEG_CFG,
  right_leg_cfg: SceneEntityCfg = _RIGHT_LEG_CFG,
  target_height: float = 0.68,
  horizontal_margin: float = 0.5,
  leg_symmetry_margin: float = 0.2,
  yaw_rate_margin: float = 0.5,
) -> torch.Tensor:
  """Reward upright, centered, symmetric posture with modest actions."""
  asset: Entity = env.scene[asset_cfg.name]

  # 用重力方向看车体角度
  upright = torch.clamp(-asset.data.projected_gravity_b[:, 2], min=0.0, max=1.0)

  horizontal_error = (
    asset.data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]
  )
  horizontal_distance_sq = torch.sum(torch.square(horizontal_error), dim=-1)
  centered_score = torch.exp(-horizontal_distance_sq / horizontal_margin**2)
  centered = (1.0 + centered_score) / 2.0

  # 对应的左右腿关节角度应尽量相同；轮子角度不参与对称约束。
  left_leg_pos = asset.data.joint_pos[:, left_leg_cfg.joint_ids]
  right_leg_pos = asset.data.joint_pos[:, right_leg_cfg.joint_ids]
  leg_angle_difference_sq = torch.sum(
    torch.square(left_leg_pos - right_leg_pos), dim=-1
  )
  leg_symmetry_score = torch.exp(
    -leg_angle_difference_sq / leg_symmetry_margin**2
  )
  leg_symmetry = (1.0 + leg_symmetry_score) / 2.0

  # Penalize rotation about the body's vertical (yaw) axis.
  yaw_rate = asset.data.root_link_ang_vel_b[:, 2]
  yaw_rate_score = torch.exp(-torch.square(yaw_rate / yaw_rate_margin))
  yaw_still = (1.0 + yaw_rate_score) / 2.0

  height_error = asset.data.root_link_pos_w[:, 2] - target_height
  height = torch.exp(-torch.square(height_error / 0.12))
  action = env.action_manager.action
  small_action = torch.exp(-0.0001 * torch.sum(torch.square(action), dim=-1))
  return upright * centered * leg_symmetry * yaw_still * height * small_action


def _make_env_cfg() -> ManagerBasedRlEnvCfg:
  actor_terms = {
    "joint_pos": ObservationTermCfg(
      func=joint_pos_rel, params={"asset_cfg": _JOINT_CFG}
    ),
    "joint_vel": ObservationTermCfg(
      func=joint_vel_rel, params={"asset_cfg": _JOINT_CFG}
    ),
    "base_lin_vel": ObservationTermCfg(
      func=base_lin_vel, params={"asset_cfg": _ROBOT_CFG}
    ),
    "base_ang_vel": ObservationTermCfg(
      func=base_ang_vel, params={"asset_cfg": _ROBOT_CFG}
    ),
    "projected_gravity": ObservationTermCfg(
      func=projected_gravity, params={"asset_cfg": _ROBOT_CFG}
    ),
  }
  observations = {
    "actor": ObservationGroupCfg(actor_terms, enable_corruption=False),
    "critic": ObservationGroupCfg({**actor_terms}, enable_corruption=False),
  }

  actions: dict[str, ActionTermCfg] = {
    "effort": JointEffortActionCfg(
      entity_name="body",
      actuator_names=(".*link1_j", ".*link2_j", ".*wheel_j"),
      scale=1.0,
    )
  }

  events = {
    "reset_joints": EventTermCfg(
      func=reset_joints_by_offset,
      mode="reset",
      params={
        "position_range": (-0.02, 0.02),
        "velocity_range": (-0.01, 0.01),
        "asset_cfg": _JOINT_CFG,
      },
    )
  }

  rewards = {
    "standing": RewardTermCfg(
      func=standing_reward,
      weight=1.0,
      params={
        "asset_cfg": _ROBOT_CFG,
        "left_leg_cfg": _LEFT_LEG_CFG,
        "right_leg_cfg": _RIGHT_LEG_CFG,
      },
    )
  }
  terminations = {
    "time_out": TerminationTermCfg(func=time_out, time_out=True),
    "base_too_low": TerminationTermCfg(
      func=root_height_below_minimum,
      params={"minimum_height": 0.10, "asset_cfg": _ROBOT_CFG},
    ),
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
      entity_name="body",
      body_name="body",
      distance=4.0,
      elevation=-15.0,
      azimuth=0.0,
    ),
    sim=SimulationCfg(mujoco=MujocoCfg(timestep=0.002)),
    decimation=10,
    episode_length_s=15.0,
  )


def wheelleg_stand_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = _make_env_cfg()
  if play:
    cfg.episode_length_s = 1e10
  return cfg


def wheelleg_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(128, 128),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 0.5,
        "std_type": "scalar",
      },
    ),
    critic=RslRlModelCfg(
      hidden_dims=(128, 128), activation="elu", obs_normalization=True
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.01,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=6.0e-2,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
    ),
    experiment_name="wheelleg_stand",
    save_interval=50,
    num_steps_per_env=200,
    max_iterations=5000,
  )
