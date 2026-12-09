#!/usr/bin/env python3
"""Hybrid event-centered maze snake. No learning, no precomputed route.
Run: python snake_maze.py --output . --video
Dependencies: numpy scipy matplotlib shapely; ffmpeg for video.
"""
import argparse, csv, json
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from shapely.geometry import LineString, Point
from shapely.ops import unary_union
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.patches import Polygon
from math import pi

NODES = dict(S=(0,0),A=(3,0),B=(6,0),C=(9,0),D=(9,3),E=(9,6),F=(6,6),H=(3,6),I=(3,3),G=(6,3))
EDGES = [('S','A'),('A','B'),('B','C'),('C','D'),('D','E'),('E','F'),('F','H'),('H','I'),('I','A'),('F','G')]
PORTS = ('N','E','S','W')  # fixed compass order, not a learned route
DIRS = np.array([[0,1],[1,0],[0,-1],[-1,0]])
PRIOR = np.array([2.0,1.6,1.3,1.1,.9])
THETA=.5; DELTA=.02; K=2.5; TAUC=.15
B=1.4; AWRITE=.8; AREG=.5; TAUM=.06; WRITE_TIME=.30
L=.25; NL=5; AMP=.65; LAG=1.2; OMEGA=2*pi/1.2; DT=.02
BODY_RADIUS=.075; CORRIDOR_R=.78; JUNCTION_R=1.0; ARRIVAL_R=.24
SAMPLE=.10

def smoothstep(z):
    z=np.clip(z,0,1); return z*z*(3-2*z)

def mem_read(x): return smoothstep((x+AREG)/(2*AREG))

def hold_memory(x,t):
    # exact flow of dx/dt=(x-x^3)/tau, for nonzero signed states
    return x/np.sqrt(x*x+(1-x*x)*np.exp(-2*t/TAUM))

class Maze:
    """Environment supplies only local port availability and a unique landmark.
    Local corridor direction and centerline supplied to low-level guidance.
    """
    def __init__(self, nodes=None, edges=None, *, start='S', goal='G', corridor_width=2*CORRIDOR_R):
        self.xy={name: np.array(point, dtype=float) for name, point in (NODES if nodes is None else nodes).items()}
        self.edges=tuple(EDGES if edges is None else edges)
        self.start=start
        self.goal=goal
        self.arrival_radius=ARRIVAL_R
        self.corridor_width=float(corridor_width)
        if not np.isfinite(self.corridor_width) or not .50 <= self.corridor_width <= 2.20:
            raise ValueError('Corridor width must be between 0.50 and 2.20 m.')
        self.corridor_radius=self.corridor_width/2
        # Preserve the original ratio of junction radius to corridor radius.
        self.junction_radius=JUNCTION_R*self.corridor_radius/CORRIDOR_R
        if start not in self.xy or goal not in self.xy:
            raise ValueError('The start and goal must be maze landmarks.')

        self.adj={name: {} for name in self.xy}
        for a,b in self.edges:
            delta=self.xy[b]-self.xy[a]
            if np.count_nonzero(delta) != 1:
                raise ValueError(f'Corridor {a}–{b} must run along a single compass direction.')
            port=int(np.argmax(DIRS @ delta))
            opposite=(port+2)%4
            if port in self.adj[a] or opposite in self.adj[b]:
                raise ValueError(f'Corridor {a}–{b} shares a compass port with another corridor.')
            self.adj[a][port]=b
            self.adj[b][opposite]=a

        corridors=[LineString([self.xy[a],self.xy[b]]).buffer(self.corridor_radius) for a,b in self.edges]
        junctions=[Point(point).buffer(self.junction_radius) for point in self.xy.values()]
        self.free=unary_union(corridors+junctions)
        self.boundary=self.free.boundary
    def sense(self,v):
        return np.array([i in self.adj[v] for i in range(4)],dtype=bool),v==self.goal
    def corridor(self,v,p):
        dst=self.adj[v][p]; return dst,self.xy[v],self.xy[dst]



# Five-link planar resistive-force model. Shape actuation is ideal, not torque dynamics.
def geometry(q,qd):
    p=np.r_[0,np.cumsum(q)]; p-=p.mean(); pd=np.r_[0,np.cumsum(qd)];pd-=pd.mean()
    u=np.stack([np.cos(p),np.sin(p)],axis=1); n=np.stack([-u[:,1],u[:,0]],axis=1)
    ud=n*pd[:,None]
    verts=np.vstack([np.zeros(2),-L*np.cumsum(u,axis=0)])
    vd=np.vstack([np.zeros(2),-L*np.cumsum(ud,axis=0)])
    r=(verts[:-1]+verts[1:])/2;rd=(vd[:-1]+vd[1:])/2
    c=r.mean(axis=0);cd=rd.mean(axis=0);r-=c;rd-=cd;verts-=c
    return p,pd,u,n,r,rd,verts

def rft(q,qd):
    p,pd,u,n,r,rd,verts=geometry(q,qd)
    nl=len(q)+1
    J=np.zeros((nl,2,3));J[:,:,0:2]=np.eye(2);J[:,:,2]=np.stack([-r[:,1],r[:,0]],axis=1)
    D=L*(u[:,:,None]*u[:,None,:]+8*n[:,:,None]*n[:,None,:]); dr=8*L**3/12
    H=np.einsum('nai,nab,nbj->ij',J,D,J); H[2,2]+=nl*dr
    h=np.einsum('nai,nab,nb->i',J,D,rd);h[2]+=dr*pd.sum()
    return np.linalg.solve(H,-h),verts

def rot(th):return np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]])
def wrap(a):return np.arctan2(np.sin(a),np.cos(a))

class Snake:
    """Four coupled phase-reduced HCOs with opposite half-wave outputs.
    Their difference drives ideal joint-angle actuation. Steering is a slow bias.
    The body velocity is computed from zero total viscous force and torque.
    """
    def __init__(self):
        self.z=np.array([0.,0.,0.]); self.phi=-LAG*np.arange(4);self.bias=0.
    def shape(self):return self.bias+AMP*np.sin(self.phi)
    def verts(self):return geometry(self.shape(),np.zeros(4))[-1]@rot(self.z[2]).T+self.z[:2]
    def step(self,src,dst,dt):
        direction=(dst-src)/np.linalg.norm(dst-src);dist=np.linalg.norm(dst-src)
        pos=self.z[:2]; along=(pos-src)@direction
        target=src+direction*np.clip(along+.85,.4,dist)
        err=wrap(np.arctan2(*(target-pos)[::-1])-self.z[2]);bcmd=np.clip(-err,-.85,.85)
        def field(state):
            z=state[:3];phi=state[3:7];b=state[7]
            # phase locking via feedforward coupling; steering feedback updated per step
            pd=np.r_[OMEGA,OMEGA+2*np.sin(phi[:-1]-phi[1:]-LAG)]
            bd=(bcmd-b)/.22
            q=b+AMP*np.sin(phi);qd=bd+AMP*pd*np.cos(phi)
            vel,_=rft(q,qd)
            return np.r_[rot(z[2])@vel[:2],vel[2],pd,bd]
        state=np.r_[self.z,self.phi,self.bias]
        # midpoint integration, no position projection or externally imposed motion
        k1=field(state);state+=dt*field(state+.5*dt*k1)
        self.z=state[:3];self.phi=state[3:7];self.bias=state[7]

class Simulation:
    def __init__(self, maze=None):
        self.maze=Maze() if maze is None else maze
        self.mem=None;self.snake=Snake();self.t=0.;self.frames=[];self.events=[];self.route=[self.maze.start];self.clearance=np.inf;self.collision_steps=0;self.check_steps=0;self.step_dt=DT
        self.snake.z[:2]=self.maze.xy[self.maze.start]
        self.current=self.maze.start;self.target=None;self.mode='Initialize';self.last_elig=np.zeros(5,dtype=bool);self.last_winner=-1;self.next_frame=0.;self.last_decision=None
    def record(self,force=False):
        if not force and self.t+1e-8<self.next_frame:return
        self.next_frame=self.t+SAMPLE
        bits=(mem_read(self.mem.x)>.5)
        self.frames.append(dict(t=self.t,verts=self.snake.verts().copy(),pos=self.snake.z[:2].copy(),phi=self.snake.phi.copy(),bias=float(self.snake.bias),bits=bits.copy(),current=self.current,target=self.target,mode=self.mode,elig=self.last_elig.copy(),winner=self.last_winner,route=self.route.copy()))
    def check_geometry(self):
        line=LineString(self.snake.verts());self.check_steps+=1
        inside=self.maze.free.covers(line.buffer(BODY_RADIUS))
        if not inside:self.collision_steps+=1
        c=line.distance(self.maze.boundary)-BODY_RADIUS if self.maze.free.covers(line) else -BODY_RADIUS
        self.clearance=min(self.clearance,c)

def draw_maze(ax,maze):
    # render free region, including hole boundaries
    from matplotlib.path import Path as MPath
    from matplotlib.patches import PathPatch
    polys=[maze.free] if maze.free.geom_type=='Polygon' else list(maze.free.geoms)
    for poly in polys:
        rings=[poly.exterior,*poly.interiors];verts=[];codes=[]
        for ring in rings:
            a=np.asarray(ring.coords);verts.extend(a);codes.extend([MPath.MOVETO]+[MPath.LINETO]*(len(a)-2)+[MPath.CLOSEPOLY])
        ax.add_patch(PathPatch(MPath(verts,codes),facecolor='#f4f4ef',edgecolor='#89949b',lw=1.4,zorder=1))
    for a,b in maze.edges:
        xy=np.array([maze.xy[a],maze.xy[b]]);ax.plot(*xy.T,color='#c4cbd0',lw=.8,ls=':',zorder=2)
    for v,(x,y) in maze.xy.items():
        ax.scatter(x,y,s=28,color='#aeb8bf',zorder=3)
        ax.text(x,y+.28,v,ha='center',va='bottom',fontsize=9,color='#53606b',zorder=6)
    ax.scatter(*maze.xy[maze.goal],marker='*',s=200,c='#e1a332',edgecolor='white',linewidth=.9,zorder=5)
    x0,y0,x1,y1=maze.free.bounds
    ax.set(xlim=(x0-.3,x1+.3),ylim=(y0-.3,y1+.3),aspect='equal');ax.set_facecolor('#dce2e5');ax.set_xticks([]);ax.set_yticks([])
    for s in ax.spines.values():s.set_visible(False)

def animate(sim,out):
    # time-uniform playback, including brief decision events, 6x faster than physical time
    fps=15;speed=6; times=np.arange(0,sim.t+speed/fps,speed/fps); ts=np.array([f['t'] for f in sim.frames]); indices=np.minimum(np.searchsorted(ts,times,side='right')-1,len(ts)-1);indices=np.maximum(indices,0);indices=np.r_[indices,[len(ts)-1]*25]
    fig=plt.figure(figsize=(11,6.2),facecolor='white');gs=fig.add_gridspec(1,2,width_ratios=[2.3,1],wspace=.12,left=.04,right=.97,top=.88,bottom=.10)
    ax=fig.add_subplot(gs[0]);panel=fig.add_subplot(gs[1]);draw_maze(ax,sim.maze);panel.axis('off');panel.set_xlim(0,1);panel.set_ylim(0,1)
    fig.text(.04,.956,'Neuromorphic maze navigation — Version 2',fontsize=19,weight='bold',color='#173344');fig.text(.04,.915,'5-link snake  |  bistable memory + local delay relays + continuous WTA  |  playback 6×',fontsize=10,color='#53606b')
    trace,=ax.plot([],[],color='#237e83',alpha=.44,lw=1.6,zorder=3)
    edgemarks={}
    for a,b in sim.maze.edges:
        xy=np.array([sim.maze.xy[a],sim.maze.xy[b]]);line,=ax.plot(*xy.T,color='#4aa7a1',lw=7,alpha=0,zorder=2.5,solid_capstyle='round');edgemarks[(a,b)]=line
    body=[]
    for j in range(5):
        line,=ax.plot([],[],lw=10,color='#24636c',solid_capstyle='round',zorder=7);body.append(line)
    joints,=ax.plot([],[],'o',ms=4,color='#e8f4f2',mec='#24636c',mew=.7,zorder=8)
    head,=ax.plot([],[],'o',ms=8,color='#e1a332',mec='white',mew=1,zorder=9)
    status=panel.text(0,.98,'',va='top',fontsize=14,weight='bold',color='#173344')
    loc=panel.text(0,.89,'',va='top',fontsize=11,color='#53606b')
    panel.text(0,.78,'Exploration memory',fontsize=11,weight='bold',color='#173344')
    panel.text(0,.742,'Current junction · compass ports',fontsize=9,color='#53606b')
    rects=[];txt=[]
    from matplotlib.patches import Rectangle
    for i,p in enumerate(PORTS):
        x=i*.245;panel.text(x+.10,.68,p,ha='center',fontsize=10,color='#53606b');r=Rectangle((x,.57),.20,.085,facecolor='#ebeff0',edgecolor='none');panel.add_patch(r);rects.append(r);txt.append(panel.text(x+.10,.61,'',ha='center',va='center',fontsize=10))
    parenttxt=panel.text(0,.50,'',fontsize=10,color='#53606b')
    panel.text(0,.425,'Competitive activation',fontsize=11,weight='bold',color='#173344')
    bars=[]
    for i in range(5):
        y=.36-.045*i;panel.text(0,y+.014,PORTS[i] if i<4 else 'Return',fontsize=9,va='center',color='#53606b');panel.plot([.20,.94],[y+.014,y+.014],color='#e4eaec',lw=5,solid_capstyle='round');line,=panel.plot([.20,.20],[y+.014,y+.014],lw=6,solid_capstyle='round');bars.append(line)
    panel.plot([.20+.74*.5/2]*2,[.17,.39],ls='--',lw=.8,color='#d97706');relaytxt=panel.text(0,.12,'',fontsize=8,color='#53606b')
    choice=panel.text(0,.07,'',fontsize=10,weight='bold',color='#173344')
    foot=fig.text(.04,.035,'',fontsize=10,color='#53606b')
    poses=np.array([f['pos'] for f in sim.frames]);idxmap=sim.mem.idx
    def update(idx):
        f=sim.frames[idx];v=f['verts'];trace.set_data(poses[:idx+1,0],poses[:idx+1,1]);
        for j,line in enumerate(body):line.set_data(v[j:j+2,0],v[j:j+2,1]);line.set_color('#24636c' if j%2==0 else '#3d8990')
        joints.set_data(v[1:-1,0],v[1:-1,1]);head.set_data([v[0,0]],[v[0,1]])
        bits=f['bits'];cur=f['current'];b=bits[idxmap[cur]];avail,_=sim.maze.sense(cur)
        for (a,d),line in edgemarks.items():
            p=next(p for p,t in sim.maze.adj[a].items() if t==d);line.set_alpha(.48 if bits[idxmap[a],1+p] else 0)
        status.set_text(f['mode']);loc.set_text(f"Junction {cur}"+(f" → {f['target']}" if f['target'] else '')+f"\n{len(f['route'])-1} / {2*len(sim.maze.edges)} traversals (bound)")
        for i in range(4):
            rects[i].set_facecolor('#bde1da' if b[1+i] else '#eef1f2');txt[i].set_text('—' if not avail[i] else 'SET' if b[1+i] else '0');txt[i].set_color('#24636c' if b[1+i] else '#53606b')
        pp=np.flatnonzero(b[5:9]);parenttxt.set_text('Parent: '+(PORTS[pp[0]] if len(pp) else 'none'))
        for i,line in enumerate(bars):
            a=f['q'][i];y=.36-.045*i+.014;line.set_data([.20,.20+.74*a/2],[y,y]);line.set_color('#237e83' if a>=.5 else '#a7b6bd')
        relaytxt.set_text('Relays: '+'  '.join(f'{v:.2f}' for v in f['h']))
        choice.set_text('Selected: '+(PORTS[f['winner']] if 0<=f['winner']<4 else 'fallback' if f['winner']==4 else '—'))
        foot.set_text(f"Simulation t = {f['t']:6.1f} s  |  Marked corridors: {sum(1 for (a,d),line in edgemarks.items() if line.get_alpha()>0)} / {len(sim.maze.edges)}  |  No learned map or precomputed path")
    writer=FFMpegWriter(fps=fps,codec='libx264',bitrate=2200,extra_args=['-pix_fmt','yuv420p'])
    with writer.saving(fig,str(out/'snake_maze_v2.mp4'),dpi=90):
        for idx in indices:update(idx);writer.grab_frame()
    update(len(sim.frames)-1);fig.savefig(out/'final.png',dpi=150,bbox_inches='tight');plt.close(fig)

def diagnostics(sim,out):
    fig,axs=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
    t,q,elig,i=sim.wta.last
    for j in range(5):axs[0].plot(t,q[j],label=PORTS[j] if j<4 else 'fallback',lw=2 if j==i else 1.2)
    axs[0].axhline(THETA,ls='--',c='k',lw=.8);axs[0].set(title='Last decision: continuous WTA',xlabel='Decision time (s)',ylabel='Activation');axs[0].legend(fontsize=8,ncol=2)
    for v,j,t,trace in sim.mem.write_trace[:7]:axs[1].plot(np.linspace(0,WRITE_TIME,len(trace)),trace,label=f'{v}: bit {j}',alpha=.8)
    axs[1].axhline(AREG,ls='--',c='k',lw=.8);axs[1].set(title='Bistable SET transitions',xlabel='Write time (s)',ylabel='Memory state');axs[1].legend(fontsize=8,ncol=2)
    fig.savefig(out/'dynamics.png',dpi=160);plt.close(fig)

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',default='.');p.add_argument('--video',action='store_true');p.add_argument('--dt',type=float,default=DT);args=p.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    sim=Simulation();sim.step_dt=args.dt;sim.run();summary=sim.summary();print(json.dumps(summary,indent=2));(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    with (out/'events.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(sim.events[0]));w.writeheader();w.writerows(sim.events)
    (out/'wta_decisions.json').write_text(json.dumps(sim.wta.log,indent=2)+'\n');diagnostics(sim,out)
    if args.video:animate(sim,out)
if __name__=='__main__':main()
