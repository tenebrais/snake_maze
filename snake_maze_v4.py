#!/usr/bin/env python3
"""V4: continuous CPG and body evolution, dynamical motor recruitment.
V2 navigation unchanged; ideal sensor and command transducers remain."""
import argparse,csv,json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from locomotion_v1 import geometry,rft,rot,wrap,mem_read,SAMPLE,PORTS,TAUM,AWRITE
from snake_maze_v2 import PlantSimulation,diagnostics,onehot
from snake_maze_v3 import SpikingSimulation
from neural_hco import NeuralHCO

class WallCollision(RuntimeError):
    """Stop at the first sampled wall intersection; no contact-force model."""

class ContinuousSnake:
    def __init__(self,neural_dt=.001,gain=.9,steering_limit=.60,n_joints=4):
        self.z=np.zeros(3);self.bias=0.;self.hco=NeuralHCO(dt=neural_dt,gain=gain,n_joints=n_joints)
        self.warmup=0.;self.run=-1.;self.drive=0.;self.command=0.;self.pulse_left=0.;self.src=None;self.dst=None;self.gate_tau=.075;self.steer_tau=.22
        self.trace=[];self.write_events=[];self.steering_limit=steering_limit
    def event(self,enable,t,src=None,dst=None):
        self.command=AWRITE if enable else -AWRITE;self.pulse_left=.32
        if enable:self.src=np.array(src);self.dst=np.array(dst)
        self.write_events.append((t,int(enable)))
    def shape(self):return self.bias+self.drive*self.hco.shape()
    def verts(self):return geometry(self.shape(),np.zeros(self.hco.n_joints))[-1]@rot(self.z[2]).T+self.z[:2]
    def advance_controller(self,dt):
        for _ in range(round(dt/self.hco.dt)):
            d=self.hco.dt;u=self.command if self.pulse_left>1e-10 else 0.
            f=lambda x:(x-x**3+u)/TAUM
            x=self.run;k1=f(x);k2=f(x+d*k1/2);k3=f(x+d*k2/2);k4=f(x+d*k3)
            self.run+=d*(k1+2*k2+2*k3+k4)/6;self.pulse_left=max(0.,self.pulse_left-d)
            m=float(mem_read(self.run));self.drive=m+(self.drive-m)*np.exp(-d/self.gate_tau)
            self.hco.step()
        bcmd=0.
        if self.src is not None:
            direction=(self.dst-self.src)/np.linalg.norm(self.dst-self.src);dist=np.linalg.norm(self.dst-self.src);pos=self.z[:2];along=(pos-self.src)@direction
            target=self.src+direction*np.clip(along+.85,.4,dist)
            err=wrap(np.arctan2(*(target-pos)[::-1])-self.z[2]);bcmd=np.clip(-err,-self.steering_limit,self.steering_limit)
        self.bias=self.drive*bcmd+(self.bias-self.drive*bcmd)*np.exp(-dt/self.steer_tau)
    def step(self,dt):
        old=self.shape();self.advance_controller(dt)
        new=self.shape();vel,_=rft((old+new)/2,(new-old)/dt)
        self.z[:2]+=dt*(rot(self.z[2]+dt*vel[2]/2)@vel[:2]);self.z[2]+=dt*vel[2]
        self.trace.append(np.r_[self.hco.t,self.run,self.drive,self.bias,self.z,new,int(self.pulse_left>0),self.command])

class ContinuousSimulation(SpikingSimulation):
    def __init__(self,dt=.02,net_dt=.002,neural_dt=.001,gain=.9,steering_limit=.60,maze=None,n_joints=4,stop_on_contact=False):
        PlantSimulation.__init__(self,dt,net_dt,maze)
        self.snake=ContinuousSnake(neural_dt,gain,steering_limit,n_joints)
        self.snake.z[:2]=self.maze.xy[self.maze.start]
        self.stop_on_contact=stop_on_contact;self.first_contact=None;self.wall_contact=False
        self.decision_motion=[];self.goal_event_time=None;self.motion_steps=0;self.decision_steps=0
    def record(self,force=False):
        n=len(self.frames);super().record(force)
        if len(self.frames)>n:self.frames[-1].update(drive=self.snake.drive,run=self.snake.run,wall_contact=self.wall_contact)
    def check_geometry(self):
        old=self.collision_steps
        super().check_geometry()
        self.wall_contact=self.collision_steps>old
        if self.wall_contact and self.first_contact is None:
            self.first_contact=dict(t=float(self.t),current=self.current,target=self.target,mode=self.mode,position=self.snake.z[:2].tolist())
            if not self.stop_on_contact:self.record(True)
        if self.wall_contact and self.stop_on_contact:
            self.done=False
            self.mode='Wall contact at initialization' if self.t==0 else 'Wall contact / stopped'
            self.record(True)
            raise WallCollision(f'Wall contact at {self.t:.3f} s'+(' (initial configuration does not fit).' if self.t==0 else '.'))
    def advance_plant(self,duration,decision=False):
        count=round(duration/self.snake.hco.dt);m=max(1,round(self.step_dt/self.snake.hco.dt))
        while count>0:
            k=min(m,count);d=k*self.snake.hco.dt;self.snake.step(d);self.t+=d;count-=k;self.check_geometry();self.record()
            if decision:self.decision_steps+=1
            else:self.motion_steps+=1
    def run(self,on_progress=None):
        """Simulate a run and report each completed traversal to on_progress(self)."""
        self.check_geometry();self.record(True)
        for _ in range(2*len(self.maze.edges)+2):
            avail,goal=self.maze.sense(self.current);t0=self.t;pos0=self.snake.z[:2].copy();neural0=self.snake.hco.t;last=[0.]
            def cb(elapsed,stage):
                self.mode=(['Capture / incoming tag','Confirm / clear','Spiking competition','Store mode','Launch'] if hasattr(self.net,'plasticity_trace') else ['Capture','Write memory','Compete','Store command','Launch'])[stage]
                self.advance_plant(elapsed-last[0],True);last[0]=elapsed
                self.record(stage==4)
            out,mode,elapsed=self.net.cycle(self.current,avail,self.incoming,goal,t0,cb)
            self.advance_plant(elapsed-last[0],True)
            assert abs(self.t-(t0+elapsed))<1e-7
            self.decision_motion.append(dict(address=self.current,start=t0,end=self.t,neural_elapsed=self.snake.hco.t-neural0,displacement=float(np.linalg.norm(self.snake.z[:2]-pos0)),drive_end=self.snake.drive))
            channel=int(np.flatnonzero(out>.5)[0]);name=['Explore','Loop return','Backtrack','Goal reached','Exhausted'][int(np.flatnonzero(mode>.5)[0])]
            self.last_winner=self.net.decisions[-1]['winner'];self.last_elig=np.array(self.net.decisions[-1]['eligible'])>.5;self.mode=name;self.record(True)
            if channel>=4:
                self.done=channel==4;self.goal_event_time=self.t;self.advance_plant(2.,True);self.net.idle(2.);self.record(True);break
            src=self.current;dst,a,b=self.maze.corridor(src,channel);self.target=dst;start=self.t;self.snake.event(True,self.t,a,b);self.record(True)
            while np.linalg.norm(self.snake.z[:2]-b)>self.maze.arrival_radius:
                self.advance_plant(self.step_dt);self.net.idle(self.step_dt)
                if self.t-start>85:raise RuntimeError('Traversal timeout '+src+' '+dst+' '+str(self.snake.z))
            self.snake.event(False,self.t);self.current=dst;self.route.append(dst);self.incoming=onehot((channel+2)%4,4);self.target=None;self.mode='Arrival / stop';self.record(True)
            self.events.append(dict(src=src,dst=dst,port=PORTS[channel],mode=name,start=start,arrival=self.t,duration=self.t-start,min_clearance_so_far=float(self.clearance)))
            if on_progress is not None:
                on_progress(self)
        else:raise RuntimeError('Simulation watchdog')
        return self
    def summary(self):
        summary=super().summary()
        neural=self.snake.hco
        summary['total_spikes']=summary.pop('spikes_during_locomotion')
        summary['total_burst_onsets']=summary.pop('burst_onsets_during_locomotion')
        summary.update(
            steering_limit_rad=self.snake.steering_limit,
            joint_count=neural.n_joints,
            corridor_width_m=self.maze.corridor_width,
            first_wall_contact=self.first_contact,
            stop_on_contact=self.stop_on_contact,
            goal_event_time=self.goal_event_time,
            neural_clock_error=abs(neural.t-self.t),
            decision_steps=self.decision_steps,
            locomotion_steps=self.motion_steps,
            decision_intervals=self.decision_motion,
            max_decision_displacement=max((d['displacement'] for d in self.decision_motion),default=None),
            max_decision_end_drive=max((d['drive_end'] for d in self.decision_motion),default=None),
            final_drive=self.snake.drive,
            final_run_latch=self.snake.run,
            start_events=sum(enable for _,enable in self.snake.write_events),
            stop_events=sum(1-enable for _,enable in self.snake.write_events),
            final_goal_distance=float(np.linalg.norm(self.snake.z[:2]-self.maze.xy[self.maze.goal])),
            spikes_during_decisions=sum(
                sum(d['start']<t<=d['end'] for d in self.decision_motion)
                for t,_,_ in neural.spikes
            ),
        )
        return summary

def plots(sim,out):
    tr=np.asarray(sim.snake.trace);n=sim.snake.hco;sp=np.asarray(n.spikes);f=sim.events[0];a=f['arrival']-1;b=sim.events[1]['start']+2;m=(tr[:,0]>=a)&(tr[:,0]<=b)
    fig,ax=plt.subplots(4,1,figsize=(10,8),sharex=True,layout='constrained')
    for i in range(4):
        for j in range(2):
            ts=sp[(sp[:,0]>=a)&(sp[:,0]<=b)&(sp[:,1]==i)&(sp[:,2]==j),0];ax[0].vlines(ts,7-2*i-j-.35,7-2*i-j+.35,color=['#087e83','#7356a5'][j],lw=.8)
    ax[0].set(yticks=range(8),yticklabels=[f'J{i} {j}' for i in [4,3,2,1] for j in ['R','L']],title='CPG spikes continue through arrival and navigation transaction')
    ax[1].plot(tr[m,0],tr[m,1],label='Run latch');ax[1].plot(tr[m,0],tr[m,2],label='Motor recruitment');ax[1].legend();ax[1].set_ylabel('Activation')
    for i in range(4):ax[2].plot(tr[m,0],tr[m,7+i],label=f'Joint {i+1}')
    ax[2].legend(ncol=4);ax[2].set_ylabel('Joint angle (rad)')
    ax[3].plot(tr[m,0],tr[m,4],label='x');ax[3].plot(tr[m,0],tr[m,5],label='y');ax[3].legend();ax[3].set(ylabel='Position (m)',xlabel='Global simulation time (s)')
    for x in ax:x.axvspan(f['arrival'],sim.events[1]['start'],color='#d99706',alpha=.13);x.grid(alpha=.15)
    fig.savefig(out/'interface_dynamics.png',dpi=150);plt.close(fig)

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',default='.');p.add_argument('--dt',type=float,default=.02);p.add_argument('--net-dt',type=float,default=.002);p.add_argument('--neural-dt',type=float,default=.001);p.add_argument('--steering-limit',type=float,default=.60);p.add_argument('--video',action='store_true');a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    sim=ContinuousSimulation(a.dt,a.net_dt,a.neural_dt,steering_limit=a.steering_limit).run();s=sim.summary();print(json.dumps(s,indent=2),flush=True);(out/'summary.json').write_text(json.dumps(s,indent=2)+'\n');(out/'network_events.json').write_text(json.dumps(sim.net.decisions,indent=2)+'\n')
    with (out/'events.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(sim.events[0]));w.writeheader();w.writerows(sim.events)
    np.savez_compressed(out/'traces.npz',interface=np.asarray(sim.snake.trace),spikes=np.asarray(sim.snake.hco.spikes),onsets=np.asarray(sim.snake.hco.onsets),offsets=np.asarray(sim.snake.hco.offsets),neural_trace=np.asarray(sim.snake.hco.trace),run_events=np.asarray(sim.snake.write_events))
    plots(sim,out);diagnostics(sim,out)
    if a.video:
        from render_v4 import animate
        animate(sim,out)
if __name__=='__main__':main()
