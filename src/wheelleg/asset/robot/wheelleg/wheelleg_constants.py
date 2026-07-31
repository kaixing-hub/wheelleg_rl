"""wheelleg_constants"""

from pathlib import Path

import mujoco

from mjlab import MJLAB_SRC_PATH
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.actuator import (
  ElectricActuator,
  reflected_inertia_from_two_stage_planetary,
)
from mjlab.utils.spec_config import CollisionCfg

##
# MJCF and assets
##

wheelleg_XML: Path = (
    MJLAB_SRC_PATH / "wheelleg" / "asset" / "robot" / "wheelleg" / "xml" / "wheelleg.xml"
)
assert wheelleg_XML.exists()

def get_spec() -> mujoco.MjSpec:
  return mujoco.MjSpec.from_file(str(wheelleg_XML))

##
# Actuator config
##
# Motor specs

WHEELLEG_LEG_ACTUATOR_CFG = BuiltinPdActuatorCfg(
  target_names_expr = (".*_link1_j", ".*_link2_j"),
  effort_limit = 25,
  stiffness = 60.0,
  damping = 6.0,
  armature = 0.01,
)
WHEELLEG_WHEEL_ACTUATOR_CFG = BuiltinPdActuatorCfg(
  target_names_expr = (".*_wheel_j",),
  effort_limit = 25.0,
  stiffness = 0.0,
  damping = 3.0,
  armature = 0.01,
)

##
# Keyframe config
##

INSTATE_KEYFRAME = EntityCfg.InitialStateCfg(
  pos = (0.0, 0.0, 0.65),
  joint_pos = {
    ".*_link1_j": 0.0,
    ".*_link2_j": 0.0,
    ".*_wheel_j": 0.0,
  },
  joint_vel = {
    ".*": 0.0,
  },

)

##
# Final config
##

WHEELLEG_ARTICULATION = EntityArticulationInfoCfg(
  actuators = (
    WHEELLEG_LEG_ACTUATOR_CFG,
    WHEELLEG_WHEEL_ACTUATOR_CFG,
  ),
  soft_joint_pos_limit_factor = 0.9,
)

def get_wheelleg_cfg() -> EntityCfg:
  return EntityCfg(
    init_state = INSTATE_KEYFRAME,
    spec_fn = get_spec,
    articulation = WHEELLEG_ARTICULATION,
  )

WHEELLEG_ACTION_SCALE: dict[str, float] = {}
for a in WHEELLEG_ARTICULATION.actuators:
  assert isinstance(a, BuiltinPositionActuatorCfg)
  e = a.effort_limit
  s = a.stiffness
  names = a.target_names_expr
  assert e is not None
  for n in names:
    WHEELLEG_ACTION_SCALE[n] = 0.25 * e / s


if __name__ == "__main__":
  import mujoco.viewer as viewer

  from mjlab.entity.entity import Entity

  robot = Entity(get_wheelleg_cfg())

  viewer.launch(robot.spec.compile())


