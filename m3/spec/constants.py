"""M3 geometry and control constants shared by training and deployment."""

LEGS = ("FL", "FR", "RL", "RR")
LEG_JOINTS = tuple(
    f"{leg}_{joint}_joint" for leg in LEGS for joint in ("hip", "thigh", "calf")
)
WHEEL_BODIES = tuple(f"{leg}_foot" for leg in LEGS)
WHEEL_JOINTS = tuple(f"{leg}_foot_joint" for leg in LEGS)
WHEEL_GEOMS = tuple(f"{leg}_foot_collision_0" for leg in LEGS)
BASE_GEOM = "base_collision_0"
WHEEL_RADIUS = 0.07
WHEEL_HALF_TRACK = 0.21054
FRONT_WHEEL_X = 0.25049  # Wheel center in base coordinates at the URDF reference stance.
REAR_WHEEL_X = -0.25686
WHEEL_TARGET_LIMIT = 10.0  # rad/s, matching the M3 deployment velocity action scale.
LEG_SPEED_LIMIT = 16.76
STAND_HEIGHT = 0.36  # Reference wheel bottom is 0.3257 m below the base.
LEG_ACTION_SCALE = 0.5  # matches VD-scale leg authority under PPO clip_actions=1.0
STAND_CALF_OFFSET = 0.28
STEP_PERIOD = 0.64
SWING_FRACTION = 0.38
STEP_HEIGHT = 0.04
TURN_THRESHOLD = 0.20
