"""Deployment-like leg/wheel action filtering shared by M3 training layers."""

import torch
from mjlab.envs.mdp.actions.actions import (JointPositionAction, JointVelocityAction,
    JointPositionActionCfg, JointVelocityActionCfg)


class Filter:
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.sent = torch.zeros_like(self._raw_actions)
        self.goal = self.sent.clone()
        self.leg = isinstance(self, JointPositionAction)
        self.delta = (6. if self.leg else 50.) * env.physics_dt
        if self.leg:
            self.hips = [i for i, n in enumerate(self.target_names) if '_hip_' in n]
            assert len(self.hips) == 4

    def reset(self, env_ids=None):
        super().reset(env_ids)
        self.sent[env_ids] = 0
        self.goal[env_ids] = 0

    def process_actions(self, actions):
        super().process_actions(actions)
        goal = self._processed_actions - self._offset
        if self.leg:
            goal[:, self.hips] = goal[:, self.hips].clamp(-.30, .30)
            self.goal.lerp_(goal, .65)
        else:
            self.goal.copy_(goal)

    def apply_actions(self):
        self.sent.add_((self.goal - self.sent).clamp(-self.delta, self.delta))
        self._processed_actions = self.sent + self._offset
        super().apply_actions()


class Legs(Filter, JointPositionAction):
    pass


class Wheels(Filter, JointVelocityAction):
    pass


class LegCfg(JointPositionActionCfg):
    def build(self, env):
        return Legs(self, env)


class WheelCfg(JointVelocityActionCfg):
    def build(self, env):
        return Wheels(self, env)
