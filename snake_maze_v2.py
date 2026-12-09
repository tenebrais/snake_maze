#!/usr/bin/env python3
"""Fixed-wiring hybrid dynamical navigation. Ideal sensor/actuator boundary."""
import argparse,csv,json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from locomotion_v1 import (Maze,Simulation,NODES,EDGES,PORTS,DIRS,mem_read,smoothstep,hold_memory,AWRITE,TAUM,AREG,PRIOR,K,THETA,DELTA,TAUC,ARRIVAL_R,animate)
WINDOW=np.array([.32,.32,.35,.32]); RELAY_TAU=WINDOW/np.log(2)
NET_DT=.002

def onehot(i,n):
    z=np.zeros(n);z[i]=1;return z

class NavigationNetwork:
    def __init__(self,names,dt=NET_DT):
        self.names=list(names);self.idx={v:i for i,v in enumerate(names)};self.n=len(names);self.dt=dt
        self.x=-np.ones((self.n,9));self.l=-np.ones(3+self.n+4);self.q=np.zeros(5);self.h=np.zeros(4)
        self.trace=[];self.decisions=[];self.write_count=0;self.peak_loser=0.
    def read(self):return mem_read(self.x)
    def signals(self,x,l,q):
        a,available,incoming,goal=self.sensor
        local=a@mem_read(x);nov,rev,prev=mem_read(l[:3]);src=mem_read(l[3:3+self.n]);port=mem_read(l[3+self.n:]);parent=local[5:9]
        gamma=(1-goal)*np.r_[(1-rev)*available*(1-local[1:5])+rev*incoming*available,1-rev]
        win=smoothstep((q-THETA)/DELTA);direct=win[:4];fallback=win[4]
        move=(direct+fallback*parent)*available*(1-goal)
        mode=np.array([(1-rev)*direct.sum()*(1-goal),rev*direct.sum()*(1-goal),fallback*parent.sum()*(1-goal),goal,fallback*(1-parent.sum())*(1-goal)])
        return local,nov,rev,prev,src,port,gamma,win,move,mode
    def field(self,x,l,q,gates):
        capture,write,compete,store=gates;a,avail,incoming,goal=self.sensor
        local,nov,rev,prev,src,port,gamma,win,move,mode=self.signals(x,l,q)
        ul=np.zeros_like(l);ul[:2]=capture*AWRITE*(2*np.array([1-local[0],local[0]*prev*incoming.sum()])-1)
        u=np.zeros_like(x);u[:,0]=a;u[:,1:5]=a[:,None]*incoming[None,:]+src[:,None]*port[None,:];u[:,5:9]=nov*a[:,None]*incoming[None,:];u=write*AWRITE*np.clip(u,0,1)
        ul[2:]=store*AWRITE*(2*np.r_[mode[0],a,move]-1)
        dq=(-q+np.maximum(0,compete*PRIOR*gamma-K*(win.sum()-win)))/TAUC
        return (x-x**3+u)/TAUM,(l-l**3+ul)/TAUM,dq
    def advance(self):
        h=(self.h>=.5).astype(float);gates=np.array([1-h[0],h[0]*(1-h[1]),h[1],h[2]*(1-h[3])]);d=self.dt
        state=(self.x,self.l,self.q);k1=self.field(*state,gates);k2=self.field(*(v+d*k/2 for v,k in zip(state,k1)),gates);k3=self.field(*(v+d*k/2 for v,k in zip(state,k2)),gates);k4=self.field(*(v+d*k for v,k in zip(state,k3)),gates)
        self.x,self.l,self.q=(v+d*(a+2*b+2*c+e)/6 for v,a,b,c,e in zip(state,k1,k2,k3,k4))
        drive=np.r_[1,h[:3]];self.h=drive+(self.h-drive)*np.exp(-d/RELAY_TAU)
    def cycle(self,address,available,incoming,goal,t0,callback=None):
        self.sensor=(onehot(self.idx[address],self.n),np.array(available,float),np.array(incoming,float),float(goal));assert np.max(self.h)<.01 and np.max(self.q)<.01
        t=0.;laststage=-1;old=self.read().copy();crossings=[];history=[];marks=[]
        while self.h[-1]<.5:
            prev=self.q.copy();self.advance();t+=self.dt;stage=int(np.sum(self.h>=.5))
            for i in np.flatnonzero((prev<THETA)&(self.q>=THETA)):crossings.append((float(t),int(i)))
            local,nov,rev,pe,src,port,gamma,win,move,mode=self.signals(self.x,self.l,self.q)
            if stage!=laststage:marks.append((float(t),stage));laststage=stage
            if len(history)==0 or round(t/self.dt)%5==0 or stage==4:
                history.append(np.r_[t,self.h,self.q,nov,rev,pe,mode]);
                if callback:callback(t,stage)
            if t>2:raise RuntimeError('relay protocol failed')
        local,nov,rev,pe,src,port,gamma,win,move,mode=self.signals(self.x,self.l,self.q)
        # Monitors, not decision inputs.
        assert np.all(np.abs(self.x)>=AREG-1e-8) and np.all(np.abs(self.l)>=AREG-1e-8)
        assert np.sum(mode>.5)==1,mode
        assert len(crossings)==(0 if goal else 1),crossings
        out=np.r_[mem_read(self.l[3+self.n:])*move,mode[3:]];assert np.sum(out>.5)==1,out
        if np.any(out[:4]>.5):
            assert np.array_equal(mem_read(self.l[3:3+self.n])>.5,self.sensor[0]>.5)
            assert np.array_equal(mem_read(self.l[3+self.n:])>.5,move>.5)
        self.write_count+=int(np.sum((old<.5)&(self.read()>.5)))
        hist=np.array(history);winner=crossings[0][1] if crossings else -1;loser=float(np.max(np.delete(hist[:,5:10],winner,axis=1))) if winner>=0 else 0.;self.peak_loser=max(self.peak_loser,loser)
        self.trace.append(hist);self.decisions.append(dict(address=address,t=t0,duration=t,stage_times=marks,eligible=gamma.tolist(),winner=winner,crossings=crossings,novelty=float(nov),revisit=float(rev),output=out.tolist(),mode=mode.tolist(),max_loser=loser));return out,mode,t
    def idle(self,dt):
        self.x=hold_memory(self.x,dt);self.l=hold_memory(self.l,dt);self.q*=np.exp(-dt/TAUC);self.h*=np.exp(-dt/RELAY_TAU)

class PlantSimulation(Simulation):
    def __init__(self,dt=.02,net_dt=NET_DT,maze=None):
        super().__init__(maze);self.net=NavigationNetwork(self.maze.xy,net_dt);self.mem=self.net;self.step_dt=dt;self.incoming=np.zeros(4);self.done=False
    def record(self,force=False):
        n=len(self.frames);super().record(force)
        if len(self.frames)>n:
            self.frames[-1]['q']=self.net.q.copy();self.frames[-1]['h']=self.net.h.copy()
    def run(self):
        self.check_geometry();self.record(True)
        # Generic sensor/actuator dispatcher, no DFS decisions or memory updates.
        for _ in range(2*len(self.maze.edges)+2):
            avail,goal=self.maze.sense(self.current);t0=self.t
            def cb(elapsed,stage):
                self.t=t0+elapsed;self.mode=['Capture','Write memory','Compete','Store command','Launch'][stage];self.record(stage==4)
            out,mode,elapsed=self.net.cycle(self.current,avail,self.incoming,goal,t0,cb);self.t=t0+elapsed
            channel=int(np.flatnonzero(out>.5)[0]);name=['Explore','Loop return','Backtrack','Goal reached','Exhausted'][int(np.flatnonzero(mode>.5)[0])]
            self.last_winner=self.net.decisions[-1]['winner'];self.last_elig=np.array(self.net.decisions[-1]['eligible'])>.5;self.mode=name;self.record(True)
            if channel>=4:self.done=channel==4;break
            src=self.current;dst,a,b=self.maze.corridor(src,channel);self.target=dst;start=self.t;self.record(True)
            while np.linalg.norm(self.snake.z[:2]-b)>self.maze.arrival_radius:
                self.snake.step(a,b,self.step_dt);self.net.idle(self.step_dt);self.t+=self.step_dt;self.check_geometry();self.record()
                if self.t-start>70:raise RuntimeError('Traversal timeout')
            self.current=dst;self.route.append(dst);self.incoming=onehot((channel+2)%4,4);self.target=None;self.mode='Arrival';self.record(True)
            self.events.append(dict(src=src,dst=dst,port=PORTS[channel],mode=name,start=start,arrival=self.t,duration=self.t-start,min_clearance_so_far=float(self.clearance)))
        else:raise RuntimeError('Simulation watchdog')
        return self
    def summary(self):
        return dict(goal_reached=self.done,route=self.route,traversals=len(self.route)-1,time_seconds=self.t,minimum_body_wall_clearance_m=self.clearance,collision_steps=self.collision_steps,geometry_checks=self.check_steps,persistent_bits=self.net.x.size,transaction_latches=self.net.l.size,delay_relays=4,competitive_states=5,network_cycles=len(self.net.decisions),wta_events=sum(len(d['crossings']) for d in self.net.decisions),new_memory_bits=self.net.write_count,max_loser_activation=self.net.peak_loser,controller_dt=self.net.dt,mechanical_dt=self.step_dt)

def graph_test(edges,start='S',goal='G',dt=NET_DT):
    names=sorted({v for e in edges for v in e});adj={v:{} for v in names}
    for a,b in edges:
        p=int(np.argmax(DIRS@(np.array(NODES[b])-np.array(NODES[a]))));assert p not in adj[a] and (p+2)%4 not in adj[b];adj[a][p]=b;adj[b][(p+2)%4]=a
    net=NavigationNetwork(names,dt);v=start;inc=np.zeros(4);route=[v];time=0
    for _ in range(2*len(edges)+1):
        out,mode,d=net.cycle(v,[p in adj[v] for p in range(4)],inc,v==goal,time);time+=d;ch=int(np.flatnonzero(out>.5)[0])
        if ch>=4:return dict(goal=ch==4,exhausted=ch==5,route=route,traversals=len(route)-1,bound=2*len(edges),cycles=len(net.decisions))
        v=adj[v][ch];route.append(v);inc=onehot((ch+2)%4,4);net.idle(5);time+=5
    raise RuntimeError('graph watchdog')

def diagnostics(sim,out):
    ds=sim.net.decisions;idx=[0,next(i for i,d in enumerate(ds) if d['revisit']>.5),next(i for i,d in enumerate(ds) if d['mode'][2]>.5),len(ds)-1]
    fig,ax=plt.subplots(4,2,figsize=(11,9),layout='constrained')
    for r,i in enumerate(idx):
        z=sim.net.trace[i];d=ds[i];title=['Initial selection','Loop detected','Fallback / parent routing','Goal inhibits competition'][r]
        for j in range(4):ax[r,0].plot(z[:,0],z[:,1+j],label=['Capture','Write','Decide','Store'][j])
        ax[r,0].axhline(.5,ls='--',lw=.8,c='k');ax[r,0].set(title=f'{title}: relays ({d["address"]})',ylabel='Activation',ylim=(-.05,1.05))
        for j in range(5):ax[r,1].plot(z[:,0],z[:,5+j],label=[*PORTS,'Fallback'][j])
        ax[r,1].axhline(THETA,ls='--',lw=.8,c='k');ax[r,1].set(title=f'WTA — winner {d["winner"]}',ylabel='Activation',ylim=(-.05,2.1))
    ax[0,0].legend(fontsize=8,ncol=2);ax[0,1].legend(fontsize=8,ncol=3);ax[-1,0].set_xlabel('Time from arrival (s)');ax[-1,1].set_xlabel('Time from arrival (s)');fig.savefig(out/'network_dynamics.png',dpi=150);plt.close(fig)

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',default='.');p.add_argument('--video',action='store_true');p.add_argument('--dt',type=float,default=.02);p.add_argument('--net-dt',type=float,default=NET_DT);p.add_argument('--verify',action='store_true');a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    sim=PlantSimulation(dt=a.dt,net_dt=a.net_dt).run();s=sim.summary();print(json.dumps(s,indent=2),flush=True);(out/'summary.json').write_text(json.dumps(s,indent=2)+'\n');(out/'network_events.json').write_text(json.dumps(sim.net.decisions,indent=2)+'\n')
    with (out/'events.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(sim.events[0]));w.writeheader();w.writerows(sim.events)
    diagnostics(sim,out)
    if a.verify:
        tests={'loop':graph_test(EDGES),'tree':graph_test([e for e in EDGES if e!=('D','E')]),'no_goal':graph_test(EDGES,goal='not_present')}
        assert all(t['traversals']<=t['bound'] for t in tests.values());assert tests['loop']['goal'] and tests['tree']['goal'] and tests['no_goal']['exhausted'];print(json.dumps(tests,indent=2),flush=True);(out/'verification.json').write_text(json.dumps(tests,indent=2)+'\n')
    if a.video:animate(sim,out)
if __name__=='__main__':main()
