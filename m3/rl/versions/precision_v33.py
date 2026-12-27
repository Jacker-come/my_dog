"""Training-only lateral onset adaptation. Export remains an ordinary MLP."""
import torch
from . import shuffle
from .lateral import StartCfg, start_continuity, stride_cost, LineTeacher, component, corridor, lateral_line


# Five consecutive lateral command samples in the 315-dimensional input.
SIDE = slice(31,45,3)


def adapt(alg):
    """Adapt command changes at input and thigh/calf coordination at output."""
    actor=alg.get_policy()
    layer=actor.mlp[0]
    for param in actor.parameters():
        param.requires_grad_(False)
    layer.weight.requires_grad_(True)
    # Permit limited stride reshaping in thigh/calf rows, without changing hips or wheels.
    head=actor.mlp[-1].weight
    head.requires_grad_(True)
    original=head.detach().clone()
    rows=torch.arange(head.shape[0],device=head.device)
    train_rows=((rows<12)&(rows%3!=0))[:,None]
    head.register_hook(lambda grad: grad*train_rows)
    base=layer.weight[:,SIDE].detach().clone()
    bias=layer.bias.detach().clone()
    scale=actor.obs_normalizer._std.reshape(-1)[SIDE]+.01
    mean=actor.obs_normalizer._mean.reshape(-1)[SIDE]
    def mask(grad):
        out=torch.zeros_like(grad)
        g=grad[:,SIDE]*scale
        out[:,SIDE]=(g-g.mean(1,keepdim=True))/scale
        return out
    layer.weight.register_hook(mask)

    @torch.no_grad()
    def project(*_):
        head.copy_(original+torch.where(train_rows,(head-original).clamp(-.00012,.00012),0.))
        change=(layer.weight[:,SIDE]-base)/scale
        change-=change.mean(1,keepdim=True)
        layer.weight[:,SIDE].copy_(base+change*scale)
        layer.bias.copy_(bias+change@mean)
    alg.optimizer.register_step_post_hook(project)


class StartTeacher(LineTeacher):
    def __init__(self,*args):
        super().__init__(*args)
        # Sagittal offsets from M3.urdf, in policy order FL FR RR RL.
        self.offsets=next(self.teacher.parameters()).new_tensor([
            [.0031381,-.0020864,-.0093571,-.0041197],
            [-.21198,-.21229,-.21179,-.21196],
            [.010478,.0036099,.0083461,.0034722],
            [-.224907609,-.221027458,-.234984818,-.225832115]])

    def fore_aft(self,act):
        thigh=.8+.5*act[:,1:12:3]
        calf=thigh-1.5+.5*act[:,2:12:3]
        a,b,c,d=self.offsets
        return a*thigh.cos()+b*thigh.sin()+c*calf.cos()+d*calf.sin()


    def compute_loss(self,actor,batch,original_batch_size):
        x=batch.observations['actor'][:original_batch_size]
        h=x[:,SIDE]
        changing=(h[:,-1]-h[:,0]).abs()>.003
        with torch.no_grad():
            goal=self.teacher(x)
        error=(actor.output_mean[:original_batch_size].clamp(-1,1)-goal).square().mean(1)
        side=(h[:,-1].abs()>.15)&(x[:,42].abs()<.03)&(x[:,44].abs()<.03)
        # Penalize sagittal travel over the last five executed action samples.
        pred=self.fore_aft(actor.output_mean[:original_batch_size].clamp(-1,1))
        past=self.fore_aft(x[:,185:201])
        # Ignore common fore/aft weight transfer in the auxiliary loss.
        # The physical wheel-center reward still scores all four legs individually.
        travel=pred-past
        relative=travel-travel.mean(1,keepdim=True)
        squared=(relative/.035).square()
        cost=.65*squared.mean(1)+.35*squared.amax(1)
        anchor=torch.where(side,1200.,3500.)+120.*changing.float()
        return (error*anchor).mean()+.045*(cost*side).sum()/side.sum().clamp_min(1)


def rewards():
    from .builder import shared_rewards, term
    return {
        **shared_rewards(),
        "v31_velocity_error": term(shuffle.velocity_error, -1.0),
        "v31_flat_progress": term(shuffle.flat_progress, 6.0),
        "v31_shuffle_effort": term(shuffle.shuffle_effort, 5.0),
        "v31_flat_contact_hold": term(shuffle.flat_contact_hold, -2.5),
        "v31_leg_direction": term(shuffle.leg_direction, -1.5),
        "v31_limb_phase_balance": term(shuffle.limb_phase_balance, 2.5),
        "v31_straight_posture": term(shuffle.straight_posture, -2.5),
        "v31_turn_drift": term(shuffle.turn_drift, -5.0),
        "v31_pivot_start": term(shuffle.pivot_start, -2.0),
        "v31_wheel_reliance": term(shuffle.wheel_reliance, -20.0),
        "v31_jitter": term(shuffle.jitter, -0.8),
        "v31_flat_tilt": term(shuffle.flat_tilt, -1.5),
        "stride_axis": term(stride_cost,-4.),
        "start_continuity": term(start_continuity, -6.),
        "side_line": term(lateral_line, -1.),
        "side_match": term(component, 2.5, key="side_match"),
        "side_level": term(component, -.85, key="side_level"),
    }


def recipe():
    from .builder import Recipe
    from ..training.transfer import TransferLegCfg, TransferWheelCfg
    from ..training.proprio import executed
    return Recipe(version=33,command=StartCfg,leg_action=TransferLegCfg,
                  wheel_action=TransferWheelCfg,teacher=StartTeacher,mask=(),
                  last_action=executed,rewards=rewards,randomize=shuffle._randomization,
                  corridor=corridor,width=16.,zero_wheels=False,std=.041,adapt=adapt,lateral_handover=.55)


def configure_v33(cfg):
    from .builder import build
    return build(cfg,recipe())
