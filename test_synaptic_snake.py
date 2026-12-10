import argparse,json,time
from pathlib import Path
import numpy as np
from locomotion_v1 import Maze
from maze_generation import generate_maze
from synaptic_navigation import SynapticNavigation
from snake_maze_synaptic import SynapticContactSimulation
from snake_maze_v4 import WallCollision

def graph(maze,goal=True,dt=.002):
    net=SynapticNavigation(maze.xy,dt);node=maze.start;inc=np.zeros(4);route=[node];t=0.;marked=np.zeros((net.n,4),bool);parent={};visited=set();prev=None;previous_explore=False
    for _ in range(2*len(maze.edges)+2):
        available,g=maze.sense(node);a=net.idx[node];new=node not in visited;revisit=not new and previous_explore and prev is not None
        if prev is not None:
            src,p=prev;marked[net.idx[src],p]=True;marked[a,(p+2)%4]=True
        if new and prev is not None:parent[node]=(prev[1]+2)%4
        visited.add(node)
        expected=4 if g and goal else int(np.argmax(inc)) if revisit else next((p for p in range(4) if available[p] and not marked[a,p]),parent.get(node,5))
        out,mode,d=net.cycle(node,available,inc,bool(g and goal),t);ch=int(np.argmax(out));assert ch==expected,(node,ch,expected);assert np.array_equal(net.conductances()>3,marked),(node,'memory mismatch')
        t+=d
        if ch>=4:return dict(route=route,goal=ch==4,exhausted=ch==5,traversals=len(route)-1,bound=2*len(maze.edges),tags=int((net.e>.5).sum()),memory_bits=int(marked.sum()))
        previous_explore=bool(mode[0]);prev=(node,ch);node,*_=maze.corridor(node,ch);inc=np.eye(4)[(ch+2)%4];route.append(node);net.idle(5);t+=5
    raise AssertionError('graph bound')

def physical(width=1.1,n=4,dt=.02,net_dt=.002,neural_dt=.001,maze=None):
    if maze is None:maze=Maze(corridor_width=width)
    sim=SynapticContactSimulation(maze=maze,n_joints=n,dt=dt,net_dt=net_dt,neural_dt=neural_dt);error=None
    try:sim.run()
    except RuntimeError as exc:error=str(exc)
    s=sim.summary();s['error']=error;return sim,s

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--full',action='store_true');ap.add_argument('--output',default='synaptic_results.json');args=ap.parse_args()
    results={'graph':{}}
    for size in ('compact','standard','large'):
        for seed in range(3):
            maze=generate_maze(seed,size,1.56);res=graph(maze);assert res['goal'];results['graph'][f'{size}-{seed}']=res
    results['graph']['fixture']=graph(Maze());results['graph']['no_goal']=graph(Maze(),False);assert results['graph']['no_goal']['exhausted']
    print('graph tests',len(results['graph']),flush=True)
    if args.full:
        results['physical']=[]
        for width,dt,nd,hd in [(1.56,.02,.002,.001),(1.1,.02,.002,.001),(1.1,.01,.001,.0005)]:
            sim,s=physical(width,dt=dt,net_dt=nd,neural_dt=hd);assert s['goal_reached'] and s['traversals']==15 and s['collision_steps']==0 and s['self_overlap'] is None and s['pending_tags']==0 and s['error'] is None,s;assert s['route']==results['graph']['fixture']['route'];results['physical'].append(s);print(width,dt,s['goal_reached'],s['traversals'],s['error'],flush=True)
            Path(args.output).write_text(json.dumps(results,indent=2))
    Path(args.output).write_text(json.dumps(results,indent=2))
