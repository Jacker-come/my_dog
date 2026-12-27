"""Read-only replay diagnostics. No return path into observations or commands."""
import math


class PathTrace:
    def __init__(self):
        self.reset()

    def reset(self):
        self.mode = None
        self.last = None

    def record(self,writer,tick,cmd,xy,yaw,roll,pitch,wheels,targets):
        x,y = xy
        axis = max(range(3),key=lambda i:abs(cmd[i]))
        mode = 0 if abs(cmd[axis])<.03 else (axis+1)*(1 if cmd[axis]>0 else -1)
        if self.last is not None and math.dist(xy,self.last)>.35:
            self.reset()
        if self.mode is None or (mode and mode!=self.mode):
            self.x,self.y,self.heading,self.delta = x,y,yaw,0.
        self.last = (x,y)
        if mode:
            self.delta += math.atan2(math.sin(yaw-self.heading),math.cos(yaw-self.heading))
            self.heading = yaw
            self.mode = mode
        else:
            self.mode = None
        angle = self.heading-self.delta
        dx,dy = x-self.x,y-self.y
        fields = {'roll_deg':math.degrees(roll),'pitch_deg':math.degrees(pitch),
                  'yaw_change_deg':math.degrees(self.delta),
                  'lateral_drift_m':dx*math.cos(angle)+dy*math.sin(angle) if abs(mode)==2 else 0.,
                  'pivot_radius_m':math.hypot(dx,dy) if abs(mode)==3 else 0.}
        for key,value in fields.items():
            writer.add_scalar('Path/'+key,value,tick)
        for leg,dq,target in zip(('FL','FR','RL','RR'),wheels,targets,strict=True):
            writer.add_scalar('Wheel/'+leg+'_actual_rad_s',dq,tick)
            writer.add_scalar('Wheel/'+leg+'_target_rad_s',target,tick)
