"""Legacy V19 actor output layer. Used only when a checkpoint carries rolling_v19 metadata."""
import torch


def rolling_policy(obs, action, params):
    # 5 frames per field. No terrain, pose, estimated contact or air-time inputs.
    pitch, lag, hold, sweep, offset, fold, rear, damp, reach, pivot = params.unbind(-1)
    vx, vy, yaw = obs[:,42:45].unbind(-1)
    # Previous motor targets are FL FR RR RL, encoders FL FR RL RR.
    hist = obs[:,185:265].reshape(-1,5,16)
    wheels = obs[:,165:185].reshape(-1,5,4)
    target = hist[:,2:,12:16]*10.
    measured = torch.cat((wheels[:,2:,:2],wheels[:,2:,3:],wheels[:,2:,2:3]),2)*20.
    blocked = (target-measured).mean(1).abs().amax(1)
    grade = obs[:,27].abs()
    # A spread in knee targets keeps the actor active during a step.
    calf = hist[:,-1,2:12:3]
    split = calf.amax(1)-calf.amin(1)
    evidence = torch.maximum((grade-pitch)/.045,(blocked-lag)/1.25)
    evidence = torch.maximum(evidence,(split-hold)/.20)
    step = evidence.clamp(0,1)
    maneuver = (torch.maximum(vy.abs(),yaw.abs())/.025).clamp(0,1)
    step = torch.maximum(step,maneuver)
    # Soft left/right coupling of sagittal joint targets, independent of lead side.
    legs = action[:,:12].reshape(-1,4,3)
    gain = torch.stack((rear*0.,rear*0.,rear,rear),1)*(1-maneuver[:,None])
    q = legs[:,:,1:]
    q = q + gain[:,:,None]*(q[:,[1,0,3,2]]-q)
    old = hist[:,-1,:6].reshape(-1,2,3)
    previous = old[:,:,1]+.5*old[:,:,2]
    # Ease the limit for a retracted leg so it can catch up.
    trail = ((previous-previous.flip(1))/.5).clamp(0,1)
    shift = offset[:,None]*(1-maneuver[:,None])*(1-trail)
    thigh = torch.cat((q[:,:2,0]+shift,q[:,2:,0]),1)
    # Encoder sagittal speed and forward excursion. Dampen the forward swing only.
    dq = obs[:,153:159].reshape(-1,2,3)
    fast = (-dq[:,:,1]-.5*dq[:,:,2]-.13).clamp(0,.5)
    correction = (fast*damp[:,None]).clamp(0,.32)
    thigh = torch.cat((thigh[:,:2]+correction*(1-maneuver[:,None]),thigh[:,2:]),1)
    action = torch.cat((torch.stack((legs[:,:,0],thigh,q[:,:,1]),2).flatten(1),action[:,12:]),1)
    # Preserve leg length while slowing abrupt sagittal sweeps of either front leg.
    front = action[:,:6].reshape(-1,2,3)
    angle = front[:,:,1]+.5*front[:,:,2]
    lo = torch.maximum(-reach[:,None],previous-sweep[:,None]-.06*trail)
    correction = (torch.minimum(torch.maximum(angle,lo),fold[:,None])-angle)*(1-maneuver[:,None])
    front = torch.stack((front[:,:,0],front[:,:,1]+correction,front[:,:,2]),2)
    full = torch.cat((front.flatten(1),action[:,6:]),1)
    drive = torch.cat((torch.zeros_like(action[:,:12]),(vx[:,None]/.70).expand(-1,4)),1)
    out = drive + step[:,None]*(full-drive)
    # Common-mode wheel trim only on pure positive yaw, zero on translations.
    trim = pivot*(yaw/.30).clamp(0,1)*(1-(vx.abs()+vy.abs())/.04).clamp(0,1)
    return torch.cat((out[:,:12],out[:,12:]+trim[:,None]),1).clamp(-1,1)
