"""Serve the snake maze simulator and its recorded signals on a local web page."""

import argparse
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from gzip import compress
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from locomotion_v1 import CORRIDOR_R, JUNCTION_R, TAUC, L, BODY_RADIUS
from maze_generation import generate_maze, MAZE_SIZES
from snake_maze_v4 import ContinuousSimulation, WallCollision
from snake_maze_v5a import ContactSimulation
from snake_maze_synaptic import SynapticContactSimulation, SynapticIdealSimulation
from contact_mechanics import stage_entrance


ROOT = Path(__file__).resolve().parent
WEB = ROOT / 'web'
ASSETS = {
    '/': ('index.html', 'text/html; charset=utf-8'),
    '/style.css': ('style.css', 'text/css; charset=utf-8'),
    '/app.js': ('app.js', 'text/javascript; charset=utf-8'),
    '/maze-view.js': ('maze-view.js', 'text/javascript; charset=utf-8'),
    '/scopes.js': ('scopes.js', 'text/javascript; charset=utf-8'),
}
SIZES = frozenset(MAZE_SIZES)
SEED_MAX = 2**32 - 1


def maze_spec(seed, size, n_joints=4, corridor_width=2*CORRIDOR_R):
    if type(seed) is not int or not 0 <= seed <= SEED_MAX:
        raise ValueError(f'Seed must be an integer from 0 to {SEED_MAX}.')
    if size not in SIZES:
        raise ValueError('Choose a supported maze size.')
    if type(n_joints) is not int or not 2 <= n_joints <= 12:
        raise ValueError('Joint count must be an integer from 2 to 12.')
    if type(corridor_width) not in (int,float) or not np.isfinite(corridor_width) or not .50 <= corridor_width <= 2.20:
        raise ValueError('Corridor width must be between 0.50 and 2.20 m.')
    return seed, size, n_joints, float(corridor_width)


def maze_data(seed, size, n_joints=4, corridor_width=2*CORRIDOR_R):
    maze = stage_entrance(generate_maze(seed, size, corridor_width), n_joints)
    return {
        'seed': seed,
        'size': size,
        'nodes': {name: xy.tolist() for name, xy in maze.xy.items()},
        'edges': maze.edges,
        'corridorRadius': maze.corridor_radius,
        'junctionRadius': maze.junction_radius,
        'corridorWidth': maze.corridor_width,
        'jointCount': n_joints,
        'linkLength': L,
        'bodyRadius': BODY_RADIUS,
        'stagingSegment': maze.staging_segment,
        'stagingLength': maze.staging_length,
        'freePolygons': [[list(poly.exterior.coords), *[list(r.coords) for r in poly.interiors]] for poly in ([maze.free] if maze.free.geom_type=='Polygon' else maze.free.geoms)],
    }


def signal_data(sim):
    signals = {}

    def add(key, label, unit, times, values):
        signals[key] = {
            'label': label,
            'unit': unit,
            'times': np.round(times, 4).tolist(),
            'values': np.round(values, 5).tolist(),
        }

    n = sim.snake.hco.n_joints
    interface = np.asarray(sim.snake.trace).reshape(-1, n+9)
    # Retain the final sample even when the run stops between regular scope samples.
    indices = sorted(set(range(0,len(interface),3)) | ({len(interface)-1} if len(interface) else set()))
    interface = interface[indices]
    time = np.r_[0., interface[:, 0]]
    columns = (
        ('run_latch', 'Run latch', '', 1, -1.),
        ('motor_drive', 'Motor recruitment', '', 2, 0.),
        ('steering_bias', 'Steering bias', 'rad', 3, 0.),
        ('body_x', 'Body X position', 'm', 4, sim.maze.xy[sim.maze.start][0]),
        ('body_y', 'Body Y position', 'm', 5, sim.maze.xy[sim.maze.start][1]),
        ('heading', 'Body heading', 'rad', 6, 0.),
        *((f'joint_{i}', f'Joint {i} angle', 'rad', 6 + i, 0.) for i in range(1, n+1)),
    )
    for key, label, unit, column, initial in columns:
        add(key, label, unit, time, np.r_[initial, interface[:, column]])
    if hasattr(sim.snake, 'contact_trace'):
        contact = np.asarray(sim.snake.contact_trace).reshape(-1, 2*n+2)[indices]
        for i in range(n):
            add(f'desired_joint_{i+1}', f'Joint {i+1} desired angle', 'rad', time, np.r_[0.,contact[:,i+1]])
        for i in range(n+1):
            add(f'contact_link_{i+1}', f'Link {i+1} normal contact load', 'force units', time, np.r_[0.,contact[:,1+n+i]])
        add('contact_total', 'Total normal contact load', 'force units', time, np.r_[0.,contact[:,1+n:].sum(axis=1)])
    spike_times = np.array([event[0] for event in sim.snake.hco.spikes])
    rate = 4 * (
        np.searchsorted(spike_times, time, side='right')
        - np.searchsorted(spike_times, time - .25, side='right')
    )
    add('spike_rate', 'CPG spike rate', 'Hz', time, rate)

    neural = np.asarray(sim.snake.hco.trace)
    voltage_times = [0.]
    voltages = np.zeros((1, 2*n))
    if len(neural):
        voltage_times.extend(np.round(neural[:, 0], 4).tolist())
        voltages = np.vstack((voltages, neural[:, 1:1+2*n]))
    for joint in range(1, n+1):
        for side_index, side in enumerate(('left', 'right')):
            column = 2 * (joint - 1) + side_index
            signals[f'voltage_{joint}_{side}'] = {
                'label': f'Joint {joint} {side} neuron voltage',
                'unit': '',
                'values': np.round(voltages[:, column], 5).tolist(),
            }

    if sim.net.trace:
        time_chunks, activity_chunks = [], []
        for index, (decision, trace) in enumerate(zip(sim.net.decisions, sim.net.trace)):
            start = decision['t']
            end = start + trace[-1, 0]
            next_start = sim.net.decisions[index + 1]['t'] if index + 1 < len(sim.net.decisions) else sim.t
            idle_duration = min(.9, max(0., next_start - end))
            idle_times = np.linspace(0., idle_duration, 13)[1:] if idle_duration else np.empty(0)
            if next_start > end + idle_duration:
                idle_times = np.r_[idle_times, next_start - end]
            time_chunks.extend([start + trace[:, 0], end + idle_times])
            activity_chunks.extend([trace[:, 5:10], np.exp(-idle_times[:, None] / (.05 if hasattr(sim.net,'plasticity_trace') else TAUC)) * trace[-1, 5:10]])
        times = np.r_[0., np.concatenate(time_chunks)]
        activity = np.vstack([np.zeros((1, 5)), *activity_chunks])
        for column, port in enumerate(('North', 'East', 'South', 'West', 'Return')):
            add(f'network_{port.lower()}', f'{port} activation', '', times, activity[:, column])
    if getattr(sim.net, 'plasticity_trace', None):
        nsites=sim.net.n*4
        parts=[]; ticks=[]
        for k,(d,tr) in enumerate(zip(sim.net.decisions,sim.net.plasticity_trace)):
            ticks.append(d['t']+tr[:,0]);parts.append(tr)
            end=d['t']+tr[-1,0];next_start=sim.net.decisions[k+1]['t'] if k+1<len(sim.net.decisions) else sim.t
            if next_start>end+1e-8:
                sample=tr[-1].copy();sample[1:3]=0.;sample[-5:]=0.
                sample[3:3+nsites]=np.sign(sample[3:3+nsites])
                ticks.append(np.array([min(end+.32,next_start),next_start]));parts.append(np.stack([sample,sample]))
        times=np.concatenate(ticks);data=np.vstack(parts)
        # Travel hold samples represent autonomous settling in stable regions, not extra integrated samples.
        for col,key,label in [(1,'memory_confirm','Broadcast confirmation'),(2,'memory_clear','Broadcast clearance')]:
            add(key,label,'',times,data[:,col])
        add('memory_pending','Eligible synapses','count',times,(data[:,3:3+nsites]>.5).sum(axis=1))
        for a,name in enumerate(sim.net.names):
            for p,port in enumerate(('N','E','S','W')):
                i=4*a+p
                add(f'tag_{a}_{p}',f'{name}:{port} eligibility','',times,data[:,3+i])
                add(f'mem_{a}_{p}',f'{name}:{port} inhibitory conductance','normalized',times,data[:,3+nsites+i])
        for p,port in enumerate(('N','E','S','W','Fallback')):
            add(f'action_v_{p}',f'{port} action neuron voltage','',times,data[:,3+2*nsites+p])
    return signals, voltage_times


def run_data(sim, error):
    signals, voltage_times = signal_data(sim)
    return {
        'duration': round(sim.t, 4),
        'goalTime': round(sim.goal_event_time, 4) if sim.done else None,
        'goalReached': sim.done,
        'traversals': len(sim.events),
        'wallContacts': getattr(sim, 'contact_steps', sim.collision_steps),
        'wallPenetrations': sim.collision_steps,
        'contactEnabled': isinstance(sim, ContactSimulation),
        'peakContactLoad': sim.snake.mechanics.peak_force if isinstance(sim,ContactSimulation) else None,
        'selfContact': getattr(sim, 'self_overlap', None),
        'firstContact': sim.first_contact,
        'minimumClearance': float(sim.clearance) if np.isfinite(sim.clearance) else None,
        'jointCount': sim.snake.hco.n_joints,
        'corridorWidth': sim.maze.corridor_width,
        'stopOnContact': sim.stop_on_contact,
        'error': error,
        'memoryModel': 'three-factor synaptic corridor memory',
        'actionSpikes': len(getattr(sim.net,'action_spikes',[])),
        'pendingTags': int((sim.net.e>.5).sum()) if hasattr(sim.net,'e') else None,
        'frames': [
            {
                't': round(frame['t'], 4),
                'verts': np.round(frame['verts'], 4).tolist(),
                'pos': np.round(frame['pos'], 4).tolist(),
                'current': frame['current'],
                'target': frame['target'],
                'mode': frame['mode'],
                'wallContact': frame.get('wall_contact',False),
                'contactForces': frame.get('contact_forces',[]),
            }
            for frame in sim.frames
        ],
        'voltageTimes': voltage_times,
        'signals': signals,
    }


def source_archive():
    sources = (
        'locomotion_v1.py', 'snake_maze_v2.py', 'snake_maze_v3.py', 'snake_maze_v4.py',
        'neural_hco.py', 'verify_v4.py', 'render_v4.py', 'maze_generation.py', 'maze_gui.py',
        'README.md', 'Documentation.pdf', 'LEVEL3_NOTES.md', 'requirements.txt', 'test_geometry_options.py',
        'contact_mechanics.py', 'snake_maze_v5a.py', 'test_v5a.py', 'v5a_results.json',
        'synaptic_navigation.py', 'snake_maze_synaptic.py', 'test_synaptic_snake.py', 'synaptic_results.json', 'make_synaptic_figures.py', 'api_verification.json',
    )
    files = [ROOT / name for name in sources]
    files.extend(WEB / name for name, _ in ASSETS.values())
    with BytesIO() as data:
        with ZipFile(data, 'w', compression=ZIP_DEFLATED) as archive:
            for path in sorted(files):
                archive.write(path, Path('snake_maze_level3') / path.relative_to(ROOT))
        return data.getvalue()


class RunJobs:
    """One simulation at a time, with a small history for result polling."""

    def __init__(self):
        self.lock = Lock()
        self.jobs = OrderedDict()
        self.worker = ThreadPoolExecutor(max_workers=1)

    def start(self, seed, size, n_joints=4, corridor_width=2*CORRIDOR_R, stop_on_contact=False, contact_enabled=True, stiffness=35., damping=.08):
        with self.lock:
            if any(job['state'] == 'running' for job in self.jobs.values()):
                return None
            job_id = uuid4().hex
            self.jobs[job_id] = {'state': 'running', 'traversals': 0}
            while len(self.jobs) > 3:
                self.jobs.popitem(last=False)
            self.worker.submit(self.run, job_id, seed, size, n_joints, corridor_width, stop_on_contact, contact_enabled, stiffness, damping)
            return job_id

    def get(self, job_id):
        with self.lock:
            return self.jobs.get(job_id)

    def update(self, job_id, **job):
        with self.lock:
            self.jobs[job_id] = job

    def run(self, job_id, seed, size, n_joints, corridor_width, stop_on_contact, contact_enabled, stiffness, damping):
        def progress(sim):
            self.update(job_id, state='running', traversals=len(sim.events))

        try:
            maze=generate_maze(seed,size,corridor_width)
            if contact_enabled:
                sim=SynapticContactSimulation(maze=maze,n_joints=n_joints,stop_on_contact=stop_on_contact,stiffness=stiffness,damping=damping)
            else:
                sim=SynapticIdealSimulation(maze=stage_entrance(maze,n_joints),n_joints=n_joints,stop_on_contact=stop_on_contact)
            error = None
            try:
                sim.run(on_progress=progress)
            except RuntimeError as exc:
                error = str(exc)
                if not isinstance(exc, WallCollision): sim.record(True)
            self.update(job_id, state='complete', result=run_data(sim, error))
        except Exception as exc:
            self.update(job_id, state='failed', message=str(exc) or type(exc).__name__)


class AppHandler(BaseHTTPRequestHandler):
    def send_content(self, status, data, content_type, filename=None, headers=None):
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        if filename:
            self.send_header('Content-Disposition', f'attachment; filename="{filename}"')
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def accepts_gzip(self):
        for item in self.headers.get('Accept-Encoding', '').split(','):
            name, *parameters = item.split(';')
            if name.strip().lower() != 'gzip':
                continue
            for parameter in parameters:
                key, _, quality = parameter.partition('=')
                if key.strip().lower() == 'q':
                    try:
                        return 0 < float(quality) <= 1
                    except ValueError:
                        return False
            return True
        return False

    def send_json(self, status, data):
        raw = json.dumps(data, allow_nan=False, separators=(',', ':')).encode()
        headers = {}
        if len(raw) >= 128 * 1024:
            headers['Vary'] = 'Accept-Encoding'
            if self.accepts_gzip():
                raw = compress(raw, compresslevel=3)
                headers['Content-Encoding'] = 'gzip'
        self.send_content(status, raw, 'application/json; charset=utf-8', headers=headers)

    def do_GET(self):
        url = urlsplit(self.path)
        if url.path in ASSETS:
            name, content_type = ASSETS[url.path]
            self.send_content(HTTPStatus.OK, (WEB / name).read_bytes(), content_type)
            return
        if url.path == '/download':
            self.send_content(HTTPStatus.OK, source_archive(), 'application/zip', 'snake_maze_level3_gui.zip')
            return
        if url.path == '/api/maze':
            query = parse_qs(url.query, keep_blank_values=True)
            try:
                spec = maze_spec(int(query.get('seed', ['42'])[0]), query.get('size', ['standard'])[0], int(query.get('joints',['4'])[0]), float(query.get('width',['1.56'])[0]))
                self.send_json(HTTPStatus.OK, maze_data(*spec))
            except ValueError as exc:
                self.send_json(HTTPStatus.BAD_REQUEST, {'message': str(exc)})
            return
        if url.path.startswith('/api/run/'):
            job = self.server.jobs.get(url.path.removeprefix('/api/run/'))
            if job is not None:
                self.send_json(HTTPStatus.OK, job)
                return
        self.send_json(HTTPStatus.NOT_FOUND, {'message': 'Page or run not found.'})

    def do_POST(self):
        if urlsplit(self.path).path != '/api/run':
            self.send_json(HTTPStatus.NOT_FOUND, {'message': 'Page not found.'})
            return
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= 2048:
                raise ValueError('Expected a maze seed and size.')
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise ValueError('Expected a maze seed and size.')
            spec = maze_spec(body.get('seed'), body.get('size'), body.get('jointCount',4), body.get('corridorWidth',2*CORRIDOR_R))
            stop_on_contact=body.get('stopOnContact',False)
            contact_enabled=body.get('contactEnabled',True)
            stiffness=body.get('stiffness',35.)
            damping=body.get('damping',.08)
            if type(contact_enabled) is not bool: raise ValueError('Contact enabled must be boolean.')
            if type(stiffness) not in (int,float) or not np.isfinite(stiffness) or not 1<=stiffness<=100: raise ValueError('Stiffness must be 1–100.')
            if type(damping) not in (int,float) or not np.isfinite(damping) or not 0<=damping<=2: raise ValueError('Damping must be 0–2.')
            if type(stop_on_contact) is not bool: raise ValueError('Stop on contact must be a boolean.')
        except (ValueError, TypeError) as exc:
            self.send_json(HTTPStatus.BAD_REQUEST, {'message': str(exc)})
            return
        job_id = self.server.jobs.start(*spec, stop_on_contact=stop_on_contact, contact_enabled=contact_enabled, stiffness=stiffness, damping=damping)
        if job_id is None:
            self.send_json(HTTPStatus.CONFLICT, {'message': 'Another simulation is running. Try again shortly.'})
            return
        self.send_json(HTTPStatus.ACCEPTED, {'id': job_id})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=3000)
    args = parser.parse_args()
    with ThreadingHTTPServer((args.host, args.port), AppHandler) as server:
        server.jobs = RunJobs()
        print(f'Snake Maze GUI at http://{args.host}:{args.port}/', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.jobs.worker.shutdown()


if __name__ == '__main__':
    main()
