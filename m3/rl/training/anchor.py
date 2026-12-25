"""Training-only V26 anchor: keep V25 behavior outside backward commands."""
import torch


class RetainOriginal:
    """Add an imitation loss to the existing PPO auxiliary-loss hook."""
    use_mirror_loss = True
    mirror_loss_coeff = 1.

    def __init__(self, symmetry, source, device):
        from ...runtime.deploy.policy import Actor
        self.symmetry = symmetry
        self.teacher = Actor(source).to(device).requires_grad_(False)

    def augment_batch(self, batch, original_batch_size):
        self.symmetry.augment_batch(batch, original_batch_size)

    def compute_loss(self, actor, batch, original_batch_size):
        x = batch.observations['actor'][:original_batch_size]
        mean = actor.output_mean[:original_batch_size]
        cmd = x[:, 42:45]
        backward = (cmd[:, 0] < -.05) & (cmd[:, 1:].abs().amax(1) < .03)
        keep = ~backward
        with torch.no_grad():
            target = self.teacher(x)
        mse = (mean.clamp(-1, 1) - target).square().mean(1)
        anchor = (mse * keep).sum() / keep.sum().clamp_min(1)
        mirror = self.symmetry.compute_loss(actor, batch, original_batch_size)
        return self.symmetry.mirror_loss_coeff * mirror + 12. * anchor
