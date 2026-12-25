"""Legacy V20 actor output layer. Used only when a checkpoint carries stride_v20 metadata."""
import torch


def stride_policy(x, y, params):
    high, reach, rate, low, damp, gain, boost, brake = params.unbind(1)
    cmd = x[:, 42:45]
    # Forward, nose up, front knee flexed. Blend independently for FL and FR.
    forward = (cmd[:, 0]/.15).clamp(0, 1) * (1-cmd[:, 1:].abs().amax(1)/.05).clamp(0, 1)
    pitch = (-x[:, 27]/.10).clamp(0, 1)
    g = (forward*pitch)[:, None] * ((x[:, 95:99:3]+.48)/.18).clamp(0, 1)
    front = y[:, :6].reshape(-1, 2, 3)
    old = x[:, 249:255].reshape(-1, 2, 3)
    # Thigh + half knee approximates leg direction. Limit extension as well
    # as how fast the target can fold back in a 20 ms policy tick.
    angle = front[:, :, 1]+.5*front[:, :, 2]
    prev = old[:, :, 1]+.5*old[:, :, 2]
    target = torch.minimum(torch.maximum(angle, reach[:, None]), (prev+rate[:, None]).clamp_max(1.1))
    thigh = front[:, :, 1]+(target-angle)*g
    w = y[:, 12:14]
    drive = w+(torch.minimum(torch.maximum(w, low[:, None]), high[:, None])-w)*g
    # Dampen retraction when the front hub is slowing or reversing.
    reverse = ((.12-x[:, 181:183])/.18).clamp(0, 1)
    retract = (x[:, 154:158:3]+.5*x[:, 155:159:3]).clamp(0, .6)
    thigh = thigh-g*reverse*(retract*damp[:, None]).clamp_max(.48)
    drive = drive+g*reverse*.22
    legs = torch.stack((front[:, :, 0], thigh, front[:, :, 2]), 2).flatten(1)
    wheels = torch.cat((drive, y[:, 14:]), 1).clamp(-1, 1)

    # Positive yaw only. Estimate longitudinal drift over 3 samples
    # from wheel, sagittal joint and pitch rates, with bounded influence.
    yaw = cmd[:, 2]
    rising = ((yaw-x[:, 32])/.024).clamp(0, 1)
    pivot = (1-cmd[:, :2].abs().amax(1)/.04).clamp(0, 1)*(yaw/.30).clamp(0, 1)
    dq = x[:, 105:165].reshape(-1, 5, 4, 3)[:, 2:]*10.
    hubs = x[:, 165:185].reshape(-1, 5, 4)[:, 2:]*20.
    gyro = x[:, 1:15:3][:, 2:]*4.
    speed = (.07*hubs+.33*dq[:, :, :, 1]+.20*dq[:, :, :, 2]+.31*gyro[:, :, None]).clamp(-.3, .3).mean((1, 2))
    assist = boost*(-wheels.mean(1)).clamp(0, .25)+gain*(-speed).clamp(0, .2)
    shift = (rising*assist-brake*speed.clamp(0, .2)*(1-rising)).clamp(-.22, .65)
    wheels = wheels+(pivot*shift)[:, None]
    return torch.cat((legs, y[:, 6:12], wheels), 1).clamp(-1, 1)
