"""Level III explored-corridor memory, integrated with the maze event contract.
Only the plant supplies landmarks, availability, incoming port and arrival.
Departure tags are formed by local pre/post spikes; arrival-side tags by
landmark/incoming sensory coincidence. Confirmation and clear are broadcasts.
Visited and parent memories remain bistable addressed registers.
"""
import numpy as np
from numba import njit
from locomotion_v1 import mem_read, hold_memory
from snake_maze_v2 import onehot

DRIVES=np.array([2.4,1.9,1.55,1.3,1.10])
@njit(cache=True)
def sat(x):
    y=max(0.,min(1.,x+.5));return y*y*(3-2*y)

@njit(cache=True)
def advance(x,e,l,v,h,s,ref,cr,dt,steps,packet_offset,landmark,spiking,avail,incoming,phase,goal,nov,rev,store_explore):
    """Phase 0 capture/tag incoming; 1 commit; 2 clear; 3 compete; 4 store.
    Phase 5 idle. Packet offset is a local clock, not a memory address.
    """
    ds=np.exp(-dt/.04);dh=np.exp(-dt/.05);dw=np.exp(-dt/.008)
    sp=np.zeros((steps,5),np.uint8)
    for k in range(steps):
        t=(packet_offset+k)*dt
        s*=ds;h*=dh
        if spiking and t<.40 and (packet_offset+k)%round(.02/dt)==round(.005/dt):s[landmark]+=.5
        c=1. if phase==1 and t<.32 else 0.
        r=1. if phase==2 and t<.32 else 0.
        cr[0]=cr[0]*dw+(1-dw)*c;cr[1]=cr[1]*dw+(1-dw)*r
        for a in range(len(s)):
            for p in range(4):
                # Incoming direction is a local sensory neuron, not an addressed write.
                post=incoming[p] if phase==0 else min(1.,h[p]/.75) if phase==3 and not rev else 0.
                chi=min(1.,s[a]/.5)*post
                z=e[a,p];e[a,p]+=dt/.04*(z-z**3+chi-1.3*cr[1])
                z=x[a,p+1];x[a,p+1]+=dt/.06*(z-z**3+.9*sat(e[a,p])*cr[0])
            # Residual addressed visitation and parent states. Capture precedes write.
            for j in (0,5,6,7,8):
                u=0.
                if phase==1 and t<.32 and a==landmark:
                    u=.8 if j==0 else .8*nov*incoming[j-5]
                z=x[a,j];x[a,j]+=dt/.06*(z-z**3+u)
        for j in range(3):
            u=0.
            if phase==0 and j<2:u=.8*(2*(nov if j==0 else rev)-1)
            if phase==4 and j==2:u=.8*(2*store_explore-1)
            z=l[j];l[j]+=dt/.06*(z-z**3+u)
        hs=h.sum()
        for p in range(5):
            mem=0.
            if p<4 and not (phase==3 and rev):
                for a in range(len(s)):mem+=6*sat(x[a,p+1])*s[a]
            inh=mem+8*(hs-h[p]);exc=0.
            if phase==3 and not goal and .105<=t<.405:
                if rev:
                    if p<4:exc=DRIVES[p]*avail[p]*incoming[p]
                else:exc=DRIVES[p]*(avail[p] if p<4 else 1.)
            total=1+exc+inh;vinf=(2*exc-.5*inh)/total
            if ref[p]>0:ref[p]-=dt;v[p]=0.
            else:
                v[p]=vinf+(v[p]-vinf)*np.exp(-dt*total/.04)
                if v[p]>=1.:sp[k,p]=1;v[p]=0.;ref[p]=.003
        for p in range(5):h[p]+=sp[k,p]
    return sp

class SynapticNavigation:
    def __init__(self,names,dt=.002):
        self.names=list(names);self.idx={v:i for i,v in enumerate(names)};self.n=len(names)
        # Four substeps of original nominal nav step; refined runs halve it.
        self.dt=dt/4;self.x=-np.ones((self.n,9));self.e=-np.ones((self.n,4));self.l=-np.ones(3)
        self.v=np.zeros(5);self.post=np.zeros(5);self.pre=np.zeros(self.n);self.ref=np.zeros(5);self.cr=np.zeros(2)
        self.q=np.zeros(5);self.h=np.zeros(4);self.trace=[];self.plasticity_trace=[];self.decisions=[];self.write_count=0;self.peak_loser=0.;self.action_spikes=[]
    def read(self):return mem_read(self.x)
    def conductances(self):return 6*mem_read(self.x[:,1:5])
    def cycle(self,address,available,incoming,goal,t0,callback=None):
        a=self.idx[address];avail=np.array(available,float);inc=np.array(incoming,float)
        old=self.read().copy();nov=float(1-old[a,0]>.5);rev=float(old[a,0]>.5 and self.l[2]>0 and inc.sum()>.5)
        # Capture is a held ideal comparator; no explored memory read is used for control.
        # The comparator drives capture pulses, not assignments to latch states.
        times=[];plastic=[];cross=[];counts=np.zeros(5,int);t=0.;marks=[]
        # Capture/incoming tag, broadcast commit, broadcast clear, competition, store.
        # Fixed-duration event windows; the driver advances all plant dynamics in parallel.
        stages=[(0,.32,0),(1,.48,1),(2,.48,1),(3,.72,2),(4,.32,3)]
        for phase,duration,stage in stages:
            marks.append((t,phase));steps=round(duration/self.dt);chunk=round(.01/self.dt)
            for offset in range(0,steps,chunk):
                count=min(chunk,steps-offset)
                sp=advance(self.x,self.e,self.l,self.v,self.post,self.pre,self.ref,self.cr,self.dt,count,offset,a,phase in (0,3),avail,inc,phase,goal,nov,rev,float(not goal and not rev and counts[:4].sum()>0))
                for k,p in np.argwhere(sp):
                    st=t+(k+1)*self.dt;self.action_spikes.append((t0+st,int(p)))
                    if not counts[p]:cross.append((float(st),int(p)))
                    counts[p]+=1
                t+=count*self.dt
                self.q=np.minimum(1.,self.post/.75);self.h=(np.arange(4)<stage).astype(float)
                times.append(np.r_[t,self.h,self.q,nov,rev,float(self.l[2]>0),np.zeros(5)])
                plastic.append(np.r_[t,self.cr,self.e.ravel(),self.conductances().ravel(),self.v])
                if callback:callback(t,stage)
            if phase==0:
                # At arrival at most the departure tag and the incoming endpoint tag may be active.
                if inc.sum():
                    assert self.e[a,int(np.argmax(inc))]>.5,'Incoming eligibility not established'
            if phase==2:assert np.max(self.e)<-.5,'Clearance failed'
        if goal:
            assert not counts.any();win=-1;modeidx=3;channel=4
        else:
            winners=np.flatnonzero(counts);assert len(winners)==1,('Ambiguous spiking competition',address,counts)
            win=int(winners[0])
            if win<4:channel=win;modeidx=1 if rev else 0
            else:
                parent=np.flatnonzero(mem_read(self.x[a,5:9])>.5)
                assert len(parent)<=1
                channel=int(parent[0]) if len(parent) else 5;modeidx=2 if len(parent) else 4
            if modeidx==0:
                expected=np.zeros_like(self.e,dtype=bool);expected[a,win]=True
                assert np.array_equal(self.e>.5,expected),'Incorrect departure tag'
            else:assert np.max(self.e)<-.5,'Unexpected tag on nonexploratory action'
        assert (self.l[2]>.5)==(modeidx==0) and abs(self.l[2])>.5
        out=onehot(channel,6);mode=onehot(modeidx,5);self.h[:]=1.;self.write_count+=int(np.sum((old<.5)&(self.read()>.5)))
        self.trace.append(np.array(times));self.plasticity_trace.append(np.array(plastic))
        hist=self.trace[-1];loser=float(np.max(np.delete(hist[:,5:10],win,axis=1))) if win>=0 else 0.;self.peak_loser=max(self.peak_loser,loser)
        # Eligibility is a diagnostic only; no binary explored-mask enters neuron dynamics.
        elig=np.r_[avail*(1-self.read()[a,1:5]),1.] if not rev else np.r_[avail*inc,0.]
        if goal:elig[:]=0
        self.decisions.append(dict(address=address,t=t0,duration=t,stage_times=marks,eligible=elig.tolist(),winner=win,crossings=cross,novelty=nov,revisit=rev,output=out.tolist(),mode=mode.tolist(),max_loser=loser,spike_counts=counts.tolist(),tags=np.argwhere(self.e>.5).tolist(),conductances=self.conductances().tolist()))
        if callback:callback(t,4)
        return out,mode,t
    def idle(self,dt):
        # Exact autonomous bistable flows and decaying traces. No tagging outside decision/arrival packets.
        self.x=hold_memory(self.x,dt);self.l=hold_memory(self.l,dt);self.e=self.e/np.sqrt(self.e*self.e+(1-self.e*self.e)*np.exp(-2*dt/.04));self.pre*=np.exp(-dt/.04);self.post*=np.exp(-dt/.05);self.cr*=np.exp(-dt/.008);self.v*=np.exp(-dt/.04);self.ref=np.maximum(0,self.ref-dt);self.q=np.minimum(1.,self.post/.75);self.h*=np.exp(-dt/.15)
