"""Version 5A: preserve navigation and spiking controller; add compliant wall mechanics."""
import numpy as np
from shapely.geometry import LineString
from locomotion_v1 import BODY_RADIUS
from snake_maze_v4 import ContinuousSnake, ContinuousSimulation, WallCollision
from contact_mechanics import ContactMechanics, stage_entrance

class CompliantSnake(ContinuousSnake):
    def __init__(self,maze,neural_dt=.001,gain=.9,steering_limit=.60,n_joints=4,stiffness=35.,damping=.08):
        super().__init__(neural_dt,gain,steering_limit,n_joints)
        self.actual=np.zeros(n_joints); self.mechanics=ContactMechanics(maze,n_joints,stiffness,damping)
        self.contact_trace=[]
    def desired(self):return self.bias+self.drive*self.hco.shape()
    def shape(self):return self.actual.copy()
    def step(self,dt):
        self.advance_controller(dt);target=self.desired()
        self.z,self.actual=self.mechanics.step(self.z,self.actual,target,dt)
        loads=np.zeros(self.hco.n_joints+1)
        for c in self.mechanics.forces:loads[c['link']]=c['load']
        self.trace.append(np.r_[self.hco.t,self.run,self.drive,self.bias,self.z,self.actual,int(self.pulse_left>0),self.command])
        self.contact_trace.append(np.r_[self.hco.t,target,loads])

class ContactSimulation(ContinuousSimulation):
    def __init__(self,dt=.02,net_dt=.002,neural_dt=.001,gain=.9,steering_limit=.60,maze=None,n_joints=4,stop_on_contact=False,stiffness=35.,damping=.08):
        from locomotion_v1 import Maze
        maze=stage_entrance(Maze() if maze is None else maze,n_joints)
        super().__init__(dt,net_dt,neural_dt,gain,steering_limit,maze,n_joints,stop_on_contact)
        self.snake=CompliantSnake(maze,neural_dt,gain,steering_limit,n_joints,stiffness,damping)
        self.snake.z[:2]=maze.xy[maze.start]
        self.contact_steps=0;self.first_contact=None;self.self_overlap=None
    def record(self,force=False):
        count=len(self.frames);super().record(force)
        if len(self.frames)>count:self.frames[-1]['contact_forces']=self.snake.mechanics.forces.copy()
    def check_geometry(self):
        # Wall reaction is not wall penetration. Maintain distinct statistics.
        verts=self.snake.verts();line=LineString(verts);self.check_steps+=1
        clearance=line.distance(self.maze.boundary)-BODY_RADIUS
        self.clearance=min(self.clearance,clearance,self.snake.mechanics.min_clearance)
        if not self.snake.mechanics.valid(verts):
            self.collision_steps+=1;self.done=False;self.mode='Invalid wall geometry / stopped';self.record(True)
            raise WallCollision('Wall nonpenetration check failed.')
        old=self.wall_contact;self.wall_contact=bool(self.snake.mechanics.forces)
        if self.wall_contact:
            self.contact_steps+=1
            if self.first_contact is None:
                self.first_contact=dict(t=float(self.t),current=self.current,target=self.target,mode=self.mode,position=self.snake.z[:2].tolist())
                self.record(True)
            if self.stop_on_contact:
                self.done=False;self.mode='Wall reaction / stopped';self.record(True);raise WallCollision(f'First wall reaction at {self.t:.3f} s.')
        if self.wall_contact or old: self.record(True)
        # No self-contact forces yet: stop rather than continue through the body.
        # Vectorized broad phase for the usual non-contact case.
        lo=np.minimum(verts[:-1],verts[1:]);hi=np.maximum(verts[:-1],verts[1:]);i,j=np.triu_indices(len(lo),2)
        nearby=np.all(hi[i]+2*BODY_RADIUS>=lo[j],axis=1)&np.all(hi[j]+2*BODY_RADIUS>=lo[i],axis=1)
        for a,b in zip(i[nearby],j[nearby]):
            if LineString(verts[a:a+2]).distance(LineString(verts[b:b+2]))<2*BODY_RADIUS-1e-6:
                self.self_overlap=dict(t=float(self.t),links=[int(a),int(b)]);self.done=False;self.mode='Self-contact / stopped';self.record(True)
                raise WallCollision('Nonadjacent links touch; self-contact forces are not modeled in V5A.')
    def summary(self):
        s=super().summary();m=self.snake.mechanics
        s.update(contact_steps=self.contact_steps,peak_contact_load=m.peak_force,mechanical_substeps=m.substeps,contact_substeps=m.contact_substeps,rejected_steps=m.rejected,self_overlap=self.self_overlap,staging_length=self.maze.staging_length,stiffness=m.k,damping=m.c)
        return s
