"""Hybrid spiking half-centres with post-inhibitory rebound and slow burst termination.
No phase variables, imposed periodic clock, or sinusoidal joint commands.
Voltage is a normalized conductance-based LIF reduction; plateau onset and spike reset are hybrid events.
"""
import numpy as np
from numba import njit

@njit(cache=True)
def tick(v,a,r,b,s,f1,f2,ref,history,idx,dt,delay_steps,gain):
    # history is the causal delay line for spike-triggered synaptic traces
    old=s.copy(); 
    n=v.shape[0]
    spike=np.zeros((n,2),np.uint8); onset=np.zeros((n,2),np.uint8)
    off=np.zeros((n,2),np.uint8)
    for i in range(n):
        for j in range(2):
            inh=old[i,1-j]
            if i>0: inh=max(inh,history[(idx-delay_steps[i-1])%history.shape[0],i-1,1-j])
            inhibited=inh>=.25
            # rebound availability charges during hyperpolarizing synaptic input
            r[i,j]+=dt*((1. if inhibited else 0.)-r[i,j])/(.11 if inhibited else .24)
            if b[i,j]:
                a[i,j]+=dt/(.565 if i==0 else .505)
                if a[i,j]>=1. or inhibited:
                    b[i,j]=0;off[i,j]=1
            else:
                a[i,j]*=np.exp(-dt/.10)
                # release after inhibition, with a slow regenerative plateau
                if not inhibited and r[i,j]>.65 and a[i,j]<.35:
                    b[i,j]=1;r[i,j]=0.;onset[i,j]=1
            # conductance-based LIF voltage: E_L=0, E_exc=2, E_inh=-.4
            ge=2.2*b[i,j];gi=5.*inh
            if ref[i,j]>0:
                ref[i,j]=max(0.,ref[i,j]-dt);v[i,j]=0.
            else:
                total=1.+ge+gi; vinf=(2.*ge-.4*gi)/total
                v[i,j]=vinf+(v[i,j]-vinf)*np.exp(-dt*total/.045)
                if v[i,j]>=1.:
                    spike[i,j]=1;v[i,j]=0.;ref[i,j]=.005
            s[i,j]=old[i,j]*np.exp(-dt/.035)+.6*spike[i,j]
    # Two low-pass stages decode synaptic bursts into continuous joint angles.
    # No phase estimation or sinusoid synthesis.
    d=s[:,0]-s[:,1]
    f1+=dt*(d-f1)/.13
    f2+=dt*(f1-f2)/.13
    history[idx%history.shape[0]]=s
    return spike,onset,off

class NeuralHCO:
    def __init__(self,dt=.001,delay=None,gain=.90,n_joints=4):
        if type(n_joints) is not int or not 2 <= n_joints <= 12:
            raise ValueError('Joint count must be an integer from 2 to 12.')
        self.n_joints=n_joints
        if delay is None: delay=(.23,)+(.28,)*(n_joints-2)
        if len(delay)!=n_joints-1: raise ValueError('One delay is required per neighboring HCO pair.')
        self.dt=dt;self.delay=delay;self.gain=gain;self.delay_steps=np.rint(np.asarray(delay)/dt).astype(np.int64)
        self.v=np.zeros((n_joints,2));self.a=self.v.copy();self.r=self.v.copy();self.b=np.zeros((n_joints,2),np.uint8);self.b[0,0]=1
        self.s=self.v.copy();self.ref=self.v.copy();self.f1=np.zeros(n_joints);self.f2=np.zeros(n_joints)
        self.history=np.zeros((int(self.delay_steps.max())+2,n_joints,2));self.idx=0;self.t=0.;self.spikes=[];self.onsets=[(0.,0,0)];self.offsets=[];self.trace=[]
    def step(self,record=True):
        sp,on,off=tick(self.v,self.a,self.r,self.b,self.s,self.f1,self.f2,self.ref,self.history,self.idx,self.dt,self.delay_steps,self.gain)
        self.idx+=1;self.t+=self.dt
        if record:
            for arr,log in [(sp,self.spikes),(on,self.onsets),(off,self.offsets)]:
                for i,j in zip(*np.nonzero(arr)):log.append((self.t,int(i),int(j)))
            if self.idx%max(1,round(.005/self.dt))==0:self.trace.append(np.r_[self.t,self.v.ravel(),self.b.ravel(),self.s.ravel(),self.gain*self.f2])
    def advance(self,duration,record=True):
        for _ in range(round(duration/self.dt)):self.step(record)
    def shape(self):return self.gain*self.f2.copy()
