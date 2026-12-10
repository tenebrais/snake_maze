"""Regenerate figures from released contact-aware model (set PYTHONPATH to simulator directory)."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from snake_maze_synaptic import SynapticContactSimulation as ContactSimulation
from locomotion_v1 import Maze
import argparse
ap=argparse.ArgumentParser();ap.add_argument("--out",type=Path,default=Path(__file__).parent/"figures");args=ap.parse_args()
out=args.out;out.mkdir(exist_ok=True)
s=ContactSimulation(maze=Maze(corridor_width=1.10),n_joints=4).run()
summary=s.summary(); (out.parent/'figure_run_summary.json').write_text(json.dumps(summary,indent=2)); print('RUN',summary['goal_reached'],summary['goal_event_time'],summary['contact_steps'],flush=True)
assert s.done and s.contact_steps>0
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'text.color':'#183b4b'})
frames=s.frames; cf=[f for f in frames if f.get('contact_forces')]; print('contact example',cf[0]['contact_forces'],flush=True)
f=max(cf,key=lambda f:sum(c['load'] for c in f['contact_forces']))
fig,axs=plt.subplots(1,2,figsize=(11,4.7),layout='constrained')
for ax,frame,title in zip(axs,[f,frames[-1]],['Wall-contact maneuver','Goal reached']):
    geom=s.maze.free
    for poly in ([geom] if geom.geom_type=='Polygon' else geom.geoms):
        ax.add_patch(Polygon(np.array(poly.exterior.coords),facecolor='#e4ebe6',edgecolor='#778c82',lw=.8))
        for h in poly.interiors:ax.add_patch(Polygon(np.array(h.coords),facecolor='white',edgecolor='#778c82',lw=.8))
    poses=np.array([p['pos'] for p in frames if p['t']<=frame['t']]);ax.plot(*poses.T,c='#427e88',lw=.9,alpha=.7)
    for k,p in s.maze.xy.items():ax.text(*p,k,ha='center',va='center',fontsize=8,color='#52636d',bbox=dict(facecolor='white',edgecolor='none',alpha=.7,pad=1))
    v=frame['verts'];ax.plot(*v.T,c='#087e83',lw=6,solid_capstyle='round',zorder=4);ax.scatter(*v[1:-1].T,s=12,c='white',zorder=5);ax.scatter(*v[0],s=28,c='#b66a10',zorder=6)
    for c in frame.get('contact_forces',[]):
        point=np.asarray(c['point']);force=np.asarray(c['force']); mag=np.linalg.norm(force)
        if mag>0:ax.annotate('',xy=point+.6*force/mag,xytext=point,arrowprops=dict(arrowstyle='-|>',color='#b66a10',lw=2),zorder=8)
    ax.set(aspect='equal',title=f'{title}\n$t={frame["t"]:.2f}$ s',xlabel='x (m)',ylabel='y (m)',xlim=(-1,10.1),ylim=(-1,7.1))
fig.suptitle('Contact-aware maze navigation | 4 joints, 1.10 m corridors',fontsize=14,fontweight='bold');fig.savefig(out/'maze_contact.png',dpi=180);plt.close(fig)
sp=np.asarray(s.snake.hco.spikes);nt=np.asarray(s.snake.hco.trace);tr=np.asarray(s.snake.trace);ct=np.asarray(s.snake.contact_trace)
labels=[f'J{i} {j}' for i in [4,3,2,1] for j in ['R','L']]
def raster(ax,a,b):
    for i in range(4):
        for j in range(2):
            ts=sp[(sp[:,0]>=a)&(sp[:,0]<=b)&(sp[:,1]==i)&(sp[:,2]==j),0];ax.vlines(ts,7-2*i-j-.35,7-2*i-j+.35,color=['#087e83','#7356a5'][j],lw=.8)
    ax.set(yticks=range(8),yticklabels=labels,ylabel='Neuron')
fig,ax=plt.subplots(2,1,figsize=(10,4.2),sharex=True,layout='constrained');raster(ax[0],4,6.6)
m=(nt[:,0]>=4)&(nt[:,0]<=6.6)
for i in range(4):ax[1].plot(nt[m,0],nt[m,25+i],label=f'Joint {i+1}')
ax[1].set(xlabel='Time (s)',ylabel='CPG output (rad)');ax[1].legend(ncol=4,fontsize=8);fig.savefig(out/'cpg.png',dpi=160);plt.close(fig)
a=s.events[0]['arrival']-1;b=s.events[1]['start']+2;m=(tr[:,0]>=a)&(tr[:,0]<=b);mct=(ct[:,0]>=a)&(ct[:,0]<=b)
fig,ax=plt.subplots(4,1,figsize=(10,8),sharex=True,layout='constrained');raster(ax[0],a,b);ax[0].set_title('Spiking rhythm persists through navigation transaction')
ax[1].plot(tr[m,0],tr[m,1],label='Run latch');ax[1].plot(tr[m,0],tr[m,2],label='Recruitment');ax[1].legend();ax[1].set_ylabel('Activation')
for i in range(4):
    line,=ax[2].plot(tr[m,0],tr[m,7+i],label=f'Joint {i+1}');ax[2].plot(ct[mct,0],ct[mct,1+i],ls='--',lw=.8,color=line.get_color())
ax[2].legend(ncol=4,fontsize=8);ax[2].set_ylabel('Angle (rad)');ax[2].set_title('Actual (solid) and desired (dashed) joint angles',fontsize=10)
ax[3].plot(tr[m,0],tr[m,4],label='x');ax[3].plot(tr[m,0],tr[m,5],label='y');ax[3].legend();ax[3].set(ylabel='Position (m)',xlabel='Time (s)')
for x in ax:x.axvspan(s.events[0]['arrival'],s.events[1]['start'],color='#d99706',alpha=.13);x.grid(alpha=.15)
fig.savefig(out/'interface_dynamics.png',dpi=160);plt.close(fig)
# Actual endpoint consolidation and subsequent action spikes at first arrival.
fig,ax=plt.subplots(4,1,figsize=(10,7),sharex=True,layout='constrained')
source=s.net.idx['S'];dest=s.net.idx['A'];p=1;ip=3;N=s.net.n*4
for i in [0,1]:
    z=s.net.plasticity_trace[i];tt=s.net.decisions[i]['t']+z[:,0]
    for a,j,lab,col in [(source,p,'S:E (departure)','#087e83'),(dest,ip,'A:W (arrival)','#7356a5')]:
        ax[0].plot(tt,z[:,3+4*a+j],color=col,label=lab if i==0 else None)
        ax[1].plot(tt,z[:,3+N+4*a+j],color=col,label=lab if i==0 else None)
    ax[2].plot(tt,z[:,1],color='#b66a10',label='Confirm' if i==0 else None);ax[2].plot(tt,z[:,2],color='#7356a5',label='Clear' if i==0 else None)
# Add actual quiet hold interval (tags and conductances in stable regions).
a=s.net.plasticity_trace[0][-1];b=s.net.plasticity_trace[1][0];t0=s.net.decisions[0]['duration'];t1=s.net.decisions[1]['t']
for j,col in [(4*source+p,'#087e83'),(4*dest+ip,'#7356a5')]:
    ax[0].plot([t0,t1],[a[3+j],b[3+j]],color=col,ls='--');ax[1].plot([t0,t1],[a[3+N+j],b[3+N+j]],color=col,ls='--')
for p in range(5):
    ts=[t for t,k in s.net.action_spikes if k==p and t<=s.net.decisions[1]['t']+s.net.decisions[1]['duration']];ax[3].eventplot(ts,lineoffsets=p,linelengths=.7,colors='#087e83')
ax[3].set(yticks=range(5),yticklabels=['N','E','S','W','Fallback'],xlabel='Time (s)',ylabel='Action spikes');ax[0].set_ylabel('Eligibility');ax[1].set_ylabel('Conductance');ax[2].set_ylabel('Broadcast');
for aa in ax[:3]:aa.legend(loc='center right',fontsize=8)
for aa in ax:aa.axvline(t1,color='#b66a10',ls=':',lw=1);aa.grid(alpha=.15)
fig.suptitle('Departure tag, arrival-side tag, and broadcast consolidation');fig.savefig(out/'network_dynamics.png',dpi=180);plt.close(fig)
(out.parent/'integrated_decisions.json').write_text(json.dumps(s.net.decisions,indent=2))
print('FIGURES COMPLETE',flush=True)
