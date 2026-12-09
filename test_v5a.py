"""Tests for V5A. python test_v5a.py [--full]
Full runs are deterministic numerical demonstrations, not safety proofs.
"""
import argparse,json
import numpy as np
from shapely.geometry import LineString
from locomotion_v1 import Maze,L,BODY_RADIUS,geometry,rft
from contact_mechanics import stage_entrance,resistance,project_velocity,ContactMechanics
from maze_generation import generate_maze
from snake_maze_v5a import ContactSimulation
from maze_gui import maze_data,maze_spec,run_data


def basic():
    rng=np.random.default_rng(42)
    for n in range(2,13):
        q=rng.normal(0,.3,n);qd=rng.normal(0,.3,n)
        R,verts,V=resistance(q)
        assert np.min(np.linalg.eigvalsh(R))>0
        assert np.allclose(np.linalg.solve(R[:3,:3],-R[:3,3:]@qd),rft(q,qd)[0])
        assert np.allclose(V[:,:,3:]@qd,(geometry(q+1e-6*qd,qd)[-1]-verts)/1e-6,atol=2e-6)
        for width in (.5,1.1,1.56,2.2):
            for size in ('compact','standard','large'):
                maze=generate_maze(42,size,width);edges=maze.edges;nodes=list(maze.xy)
                stage_entrance(maze,n);assert maze.edges==edges and list(maze.xy)==nodes
                line=LineString(geometry(np.zeros(n),np.zeros(n))[-1]+maze.xy[maze.start])
                assert maze.free.covers(line.buffer(BODY_RADIUS)),(n,width,size)
                assert line.distance(maze.boundary)>=BODY_RADIUS
    # Oblique prescribed free velocity hitting a flat wall: retain tangential component.
    R=np.array([[2.,.2],[.2,1.]]);f=R@np.array([-2.,1.]);J=np.array([[1.,0.]]);lower=np.array([0.]);v,lam=project_velocity(R,f,J,lower)
    assert np.allclose(v,[0.,.6]) and np.allclose(R@v,f+J.T@lam) and lam[0]>0
    assert np.max(abs(lam*(J@v-lower)))<1e-9
    # Corner with two simultaneous normal constraints, plus redundant row.
    J=np.array([[1.,0.],[0.,1.],[1.,0.]]);v,lam=project_velocity(np.eye(2),np.array([-1.,-2.]),J,np.zeros(3))
    assert np.allclose(v,0) and np.all(lam>=0) and np.allclose(J.T@lam,[1.,2.])
    preview=maze_data(42,'compact',12,.5)
    assert preview['stagingLength']>0 and len(preview['nodes'])==12
    for fn in (lambda: generate_maze(42,'original'), lambda: maze_spec(42,'original')):
        try: fn()
        except ValueError: pass
        else: raise AssertionError('Removed layout accepted')
    print('Basic checks passed: 132 initial geometries, removed-layout rejection, full resistance and Jacobians, single and simultaneous QP contacts.')


def run(n,width,dt=.02):
    s=ContactSimulation(maze=Maze(corridor_width=width),n_joints=n,dt=dt,neural_dt=.001 if dt==.02 else .0005,net_dt=.002 if dt==.02 else .001)
    error=None
    try:s.run()
    except RuntimeError as exc:error=str(exc);s.record(True)
    d=run_data(s,error);json.dumps(d,allow_nan=False)
    assert len(d['frames']) and all(len(f['verts'])==n+2 for f in d['frames'])
    assert f'desired_joint_{n}' in d['signals'] and f'contact_link_{n+1}' in d['signals']
    assert s.clearance>=-1e-8 and s.collision_steps==0
    assert all(s.maze.free.covers(LineString(f['verts']).buffer(BODY_RADIUS)) for f in s.frames)
    out=s.summary();out['error']=error;print(n,width,dt,'goal',s.done,'traversals',len(s.events),'reactions',s.contact_steps,'min clearance',s.clearance,'error',error,flush=True)
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--full',action='store_true');p.add_argument('--output');args=p.parse_args();basic()
    if args.full:
        out=[run(4,1.56),run(4,1.10),run(8,1.56),run(12,.50),run(4,1.10,.01)]
        if args.output:open(args.output,'w').write(json.dumps(out,indent=2))
