#!/usr/bin/env python3
"""Version 3: reuse V2 navigation, replace the phase locomotion model with spiking HCOs."""
import argparse,csv,json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from locomotion_v1 import geometry,rft,rot,wrap,mem_read,SAMPLE,PORTS,EDGES,NODES,draw_maze
from snake_maze_v2 import PlantSimulation,diagnostics
from neural_hco import NeuralHCO

class SpikingSnake:
    def __init__(self,neural_dt=.001,gain=.9):
        self.z=np.zeros(3);self.bias=0.;self.hco=NeuralHCO(dt=neural_dt,gain=gain)
        self.hco.advance(8.) # one initial burst, no imposed oscillator phase; settle the traveling wave
        self.warmup=self.hco.t
    def shape(self):return self.bias+self.hco.shape()
    def verts(self):return geometry(self.shape(),np.zeros(4))[-1]@rot(self.z[2]).T+self.z[:2]
    def step(self,src,dst,dt):
        direction=(dst-src)/np.linalg.norm(dst-src);dist=np.linalg.norm(dst-src);pos=self.z[:2];along=(pos-src)@direction
        target=src+direction*np.clip(along+.85,.4,dist)
        err=wrap(np.arctan2(*(target-pos)[::-1])-self.z[2]);bcmd=np.clip(-err,-.85,.85)
        old=self.shape();self.hco.advance(dt);self.bias=bcmd+(self.bias-bcmd)*np.exp(-dt/.22);new=self.shape()
        vel,_=rft((old+new)/2,(new-old)/dt)
        self.z[:2]+=dt*(rot(self.z[2]+dt*vel[2]/2)@vel[:2]);self.z[2]+=dt*vel[2]

class SpikingSimulation(PlantSimulation):
    def __init__(self,dt=.02,net_dt=.002,neural_dt=.001,gain=.9):
        super().__init__(dt,net_dt);self.snake=SpikingSnake(neural_dt,gain)
    def record(self,force=False):
        if not force and self.t+1e-8<self.next_frame:return
        self.next_frame=self.t+SAMPLE
        self.frames.append(dict(t=self.t,verts=self.snake.verts().copy(),pos=self.snake.z[:2].copy(),bias=float(self.snake.bias),bits=(mem_read(self.mem.x)>.5).copy(),current=self.current,target=self.target,mode=self.mode,elig=self.last_elig.copy(),winner=self.last_winner,route=self.route.copy(),q=self.net.q.copy(),h=self.net.h.copy(),neural_t=self.snake.hco.t,burst=self.snake.hco.b.copy(),joint=self.snake.shape().copy()))
    def summary(self):
        s=super().summary();n=self.snake.hco
        s.update(neural_dt=n.dt,spikes_during_locomotion=sum(t>self.snake.warmup for t,_,_ in n.spikes),burst_onsets_during_locomotion=sum(t>self.snake.warmup for t,_,_ in n.onsets),neural_time_excluding_warmup=n.t-self.snake.warmup,neural_metrics=neural_metrics(n,self.snake.warmup));return s

def neural_metrics(n,start=3.):
    count=n.n_joints
    on=np.asarray(n.onsets).reshape(-1,3)
    off=np.asarray(n.offsets).reshape(-1,3)
    sp=np.asarray(n.spikes).reshape(-1,3)
    on=on[on[:,0]>=start]
    tr=np.asarray(n.trace).reshape(-1,1+7*count)
    tr=tr[tr[:,0]>=start]
    periods=[];lags=[];altern=[];overlap=[];spikes_per_burst=[]
    for i in range(count):
        oi=on[on[:,1]==i]
        intervals=np.diff(oi[oi[:,2]==0,0])
        periods.append(float(np.mean(intervals)) if len(intervals) else None)
        altern.append(int(np.sum(np.diff(oi[:,2])==0)))
        overlap.append(float(np.mean((tr[:,1+2*count+2*i]>0)&(tr[:,2+2*count+2*i]>0))) if len(tr) else None)
        if i:
            ds=[]
            for t,_,j in oi:
                prev=on[(on[:,1]==i-1)&(on[:,2]==j)&(on[:,0]<=t),0]
                if len(prev):ds.append(t-prev[-1])
            lags.append(float(np.median(ds)) if ds else None)
        for t,_,j in oi:
            ends=off[(off[:,1]==i)&(off[:,2]==j)&(off[:,0]>t),0]
            if len(ends):spikes_per_burst.append(int(np.sum((sp[:,1]==i)&(sp[:,2]==j)&(sp[:,0]>=t)&(sp[:,0]<ends[0]))))
    return dict(period_s=periods,neighbor_onset_lag_s=lags,alternation_violations=altern,simultaneous_plateau_fraction=overlap,spikes_per_complete_burst_min=min(spikes_per_burst,default=None),spikes_per_complete_burst_max=max(spikes_per_burst,default=None),joint_wave_min=tr[:,-count:].min(0).tolist() if len(tr) else [None]*count,joint_wave_max=tr[:,-count:].max(0).tolist() if len(tr) else [None]*count)

def neural_plot(sim,out):
    n=sim.snake.hco;tr=np.array(n.trace);sp=np.array(n.spikes);start=sim.snake.warmup+1;end=start+3;mask=(tr[:,0]>=start)&(tr[:,0]<=end);x=tr[mask,0]-start
    fig,ax=plt.subplots(3,1,figsize=(10,8),sharex=True,layout='constrained',gridspec_kw={'height_ratios':[1.4,1,1.3]})
    for i in range(4):
        for j in range(2):
            z=sp[(sp[:,0]>=start)&(sp[:,0]<=end)&(sp[:,1]==i)&(sp[:,2]==j),0]-start;y=7-2*i-j
            ax[0].vlines(z,y-.32,y+.32,color=['#087e83','#7356a5'][j],lw=.9)
    ax[0].set(yticks=np.arange(8),yticklabels=[f'J{i} {j}' for i in [4,3,2,1] for j in ['R','L']],title='Spike raster: eight rebound half-centre neurons',ylim=(-.6,7.6))
    for j in range(2):ax[1].plot(x,tr[mask,1+j],color=['#087e83','#7356a5'][j],label=['J1 left','J1 right'][j],lw=.9)
    ax[1].set(ylabel='Normalized voltage',title='Leader membrane dynamics (threshold/reset spikes)');ax[1].legend(loc='upper right')
    for i in range(4):ax[2].plot(x,tr[mask,-4+i],label=f'Joint {i+1}')
    ax[2].set(title='Spike-driven muscle filter outputs (before steering bias)',xlabel='Time from diagnostic window (s)',ylabel='Joint angle (rad)');ax[2].legend(ncol=4)
    fig.savefig(out/'neural_dynamics.png',dpi=150);plt.close(fig)

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',default='.');p.add_argument('--dt',type=float,default=.02);p.add_argument('--net-dt',type=float,default=.002);p.add_argument('--neural-dt',type=float,default=.001);p.add_argument('--gain',type=float,default=.9);p.add_argument('--video',action='store_true');a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    sim=SpikingSimulation(a.dt,a.net_dt,a.neural_dt,a.gain).run();s=sim.summary();print(json.dumps(s,indent=2),flush=True);(out/'summary.json').write_text(json.dumps(s,indent=2)+'\n');(out/'network_events.json').write_text(json.dumps(sim.net.decisions,indent=2)+'\n')
    with (out/'events.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(sim.events[0]));w.writeheader();w.writerows(sim.events)
    np.savez_compressed(out/'neural_events.npz',spikes=np.asarray(sim.snake.hco.spikes),onsets=np.asarray(sim.snake.hco.onsets),offsets=np.asarray(sim.snake.hco.offsets),trace=np.asarray(sim.snake.hco.trace))
    diagnostics(sim,out);neural_plot(sim,out)
    if a.video:
        from render_v3 import animate
        animate(sim,out)
if __name__=='__main__':main()
