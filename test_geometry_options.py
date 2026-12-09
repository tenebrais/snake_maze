"""Regression tests for the GUI geometry controls. Run: python test_geometry_options.py [--full]."""
import argparse
import json
import numpy as np
from locomotion_v1 import Maze, geometry, rft, L, BODY_RADIUS
from maze_generation import generate_maze
from maze_gui import maze_spec, maze_data, run_data
from snake_maze_v4 import ContinuousSimulation, WallCollision


def run_case(n, width):
    sim = ContinuousSimulation(maze=Maze(corridor_width=width), n_joints=n, stop_on_contact=True)
    error = None
    try:
        sim.run()
    except WallCollision as exc:
        error = str(exc)
    data = run_data(sim, error)
    json.dumps(data, allow_nan=False)
    summary=sim.summary()
    json.dumps(summary, allow_nan=False)
    assert len(summary['neural_metrics']['period_s'])==n
    assert all(len(f['verts']) == n + 2 for f in data['frames'])
    assert f'voltage_{n}_right' in data['signals']
    assert f'joint_{n}' in data['signals']
    assert f'voltage_{n+1}_right' not in data['signals']
    if sim.first_contact:
        assert data['frames'][-1]['wallContact']
        assert not data['goalReached']
        assert abs(data['frames'][-1]['t'] - sim.first_contact['t']) < .0001
    print(n, width, 'goal:', sim.done, 'traversals:', len(sim.events), 'contact:', sim.first_contact)
    return sim


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full', action='store_true', help='include full fixed-fixture runs')
    args = parser.parse_args()
    for n in (2,4,6,12):
        q = np.zeros(n)
        vertices = geometry(q,q)[-1]
        assert vertices.shape == (n+2,2)
        assert np.allclose(np.linalg.norm(np.diff(vertices,axis=0),axis=1),L)
        assert np.allclose(rft(q,q)[0],0.)
        assert maze_data(42,'standard',n,1.56)['jointCount'] == n
    for n,width in [(1,1.56),(13,1.56),(4,.1),(4,2.21),(4,float('nan'))]:
        try: maze_spec(42,'standard',n,width)
        except ValueError: pass
        else: raise AssertionError('Invalid geometry accepted')
    a,b=generate_maze(42,'standard',1.56),generate_maze(42,'standard',1.1)
    assert a.edges==b.edges and a.free.area>b.free.area
    assert run_case(12,.5).first_contact['t']==0
    if args.full:
        assert run_case(4,1.56).done
        assert run_case(6,1.56).done
        failed=run_case(4,1.1)
        assert not failed.done and failed.first_contact['t']>0
        assert run_case(8,2.).done

if __name__=='__main__':main()
