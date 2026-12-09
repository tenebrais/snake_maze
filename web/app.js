import { createMazeView } from './maze-view.js';
import { createScopes } from './scopes.js';

const byId = (id) => document.getElementById(id);
const mazeView = createMazeView(byId('maze'));
const scopes = createScopes(document.querySelectorAll('.scope-panel'));
const layout = byId('layout');
const seedInput = byId('seed');
const jointsInput = byId('joints');
const widthInput = byId('corridor-width');
const stopContact = byId('stop-contact');
const contactEnabled = byId('contact-enabled');
const stiffness = byId('stiffness');
const damping = byId('damping');
const generate = byId('generate');
const run = byId('run');
const play = byId('play');
const timeline = byId('timeline');
const speed = byId('speed');

let busy = false;
let maze = null;
let result = null;
let time = 0;
let frameIndex = 0;
let playing = false;
let frameRequest = 0;
let previousTick = null;

const seconds = (value) => `${value.toFixed(1)} s`;

async function request(path, options) {
  const response = await fetch(path, options);
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.message || 'The simulator could not complete the request.');
  return payload;
}

function status(message, state = 'ready') {
  byId('status').dataset.state = state;
  const label = byId('status-text');
  if (label.textContent !== message) label.textContent = message;
}

function showMessage(message = '') {
  const element = byId('run-message');
  element.hidden = !message;
  element.textContent = message;
}

function syncControls() {
  layout.disabled = jointsInput.disabled = widthInput.disabled = stopContact.disabled = busy;
  contactEnabled.disabled = busy;
  stiffness.disabled = damping.disabled = busy || !contactEnabled.checked;
  seedInput.disabled = busy;
  generate.disabled = busy;
  run.disabled = busy || !maze;
  play.disabled = timeline.disabled = speed.disabled = busy || !result?.duration;
}

function setPlaying(next) {
  if (playing === next) return;
  playing = next;
  play.setAttribute('aria-label', next ? 'Pause simulation' : 'Play simulation');
  byId('play-icon').className = next ? 'pause-icon' : 'triangle';
  previousTick = null;
  if (next) frameRequest = requestAnimationFrame(animate);
  else cancelAnimationFrame(frameRequest);
}

function activeFrame() {
  const frames = result?.frames || [];
  while (frameIndex + 1 < frames.length && frames[frameIndex + 1].t <= time) frameIndex++;
  while (frameIndex > 0 && frames[frameIndex].t > time) frameIndex--;
  return frames[frameIndex];
}

function setTime(next) {
  time = Math.min(result?.duration || 0, Math.max(0, next));
  timeline.value = time;
  byId('time-now').textContent = `${time.toFixed(2)} s`;
  mazeView.setTime(time);
  scopes.setTime(time);

  const frame = activeFrame();
  byId('maze-caption').hidden = !frame;
  if (frame) {
    const location = frame.target ? `${frame.current} → ${frame.target}` : frame.current;
    byId('maze-location').textContent = location;
    byId('maze-mode').textContent = frame.mode;
  }
}

function animate(now) {
  if (!playing) return;
  if (previousTick !== null) {
    const elapsed = Math.min((now - previousTick) / 1000, .1);
    setTime(time + elapsed * Number(speed.value));
  }
  previousTick = now;
  if (time >= result.duration) {
    setPlaying(false);
    return;
  }
  frameRequest = requestAnimationFrame(animate);
}

function resetResult() {
  setPlaying(false);
  result = null;
  frameIndex = 0;
  mazeView.setFrames([]);
  scopes.setData(null, 0);
  timeline.max = 1;
  byId('time-total').textContent = '—';
  for (const id of ['metric-goal', 'metric-traversals', 'metric-contacts','metric-first-contact','metric-clearance','metric-force','metric-penetrations']) {
    byId(id).textContent = '—';
  }
  setTime(0);
  showMessage();
}

function selectedSeed() {
  if (!seedInput.checkValidity() || seedInput.value === '') {
    seedInput.reportValidity();
    return null;
  }
  return Number(seedInput.value);
}

function selectedGeometry() {
  for (const input of [jointsInput, widthInput]) {
    if (!input.checkValidity() || input.value === '') { input.reportValidity(); return null; }
  }
  return { joints: Number(jointsInput.value), width: Number(widthInput.value) };
}

async function loadMaze(seed, size) {
  const geometry = selectedGeometry();
  if (!geometry) return false;
  if (busy) return false;
  busy = true;
  syncControls();
  showMessage();
  status('Generating maze', 'working');
  try {
    const generated = await request(`/api/maze?seed=${seed}&size=${size}&joints=${geometry.joints}&width=${geometry.width}`);
    resetResult();
    maze = generated;
    mazeView.setMaze(maze);
    scopes.setJointCount(maze.jointCount);
    layout.value = size;
    seedInput.value = seed;
    jointsInput.value = maze.jointCount;
    widthInput.value = maze.corridorWidth.toFixed(2);
    const n = maze.jointCount;
    const length = (n+1)*maze.linkLength;

    byId('geometry-note').textContent = `${n+1} links · ${2*n} neurons · ${length.toFixed(2)} m centerline · junction diameter ${(2*maze.junctionRadius).toFixed(2)} m` + (maze.stagingLength ? ` · Entrance staging extension ${maze.stagingLength.toFixed(2)} m` : ' · Entrance fits');
    byId('maze-meta').textContent = `${Object.keys(maze.nodes).length} junctions · ${maze.edges.length} corridors`;
    status('Ready to simulate');
    return true;
  } catch (error) {
    if (maze) {
      layout.value = maze.size;
      seedInput.value = maze.seed;
      jointsInput.value = maze.jointCount;
      widthInput.value = maze.corridorWidth.toFixed(2);
    }
    status('Maze unavailable', 'error');
    showMessage(error.message);
    return false;
  } finally {
    busy = false;
    syncControls();
  }
}

function randomSeed(previous) {
  const values = new Uint32Array(1);
  do crypto.getRandomValues(values);
  while (values[0] === previous);
  return values[0];
}

function loadResult(data) {
  result = data;
  frameIndex = 0;
  mazeView.setFrames(data.frames);
  const signals = Object.fromEntries(Object.entries(data.signals).map(([id, signal]) => [
    id, signal.times ? signal : { ...signal, times: data.voltageTimes },
  ]));
  scopes.setData(signals, data.duration);
  timeline.max = data.duration || 1;
  byId('time-total').textContent = seconds(data.duration);
  byId('metric-goal').textContent = data.goalTime === null ? '—' : seconds(data.goalTime);
  byId('metric-traversals').textContent = data.traversals;
  byId('metric-contacts').textContent = data.wallContacts;
  byId('metric-first-contact').textContent = data.firstContact ? seconds(data.firstContact.t) : 'None';
  byId('metric-clearance').textContent = data.minimumClearance == null ? '—' : `${data.minimumClearance.toFixed(3)} m`;

  byId('metric-force').textContent = data.peakContactLoad == null ? '—' : data.peakContactLoad.toFixed(3);
  byId('metric-penetrations').textContent = data.wallPenetrations;
  setTime(0);

  if (data.contactEnabled) {
    status(data.error ? 'Run stopped' : data.goalReached ? 'Goal reached' : 'Search exhausted', data.error ? 'error' : 'ready');
    const c = data.firstContact;
    showMessage(`${c ? `First wall reaction at ${c.t.toFixed(3)} s (${c.current}${c.target ? ' → ' + c.target : ''}). ` : 'No wall reactions detected. '}${data.error || 'Compliant dynamics continued through admissible contact.'}`);
  } else if (data.firstContact) {
    const c = data.firstContact;
    status(data.stopOnContact ? 'Wall contact · stopped' : 'Wall contact detected', 'error');
    const location = c.target ? `${c.current} → ${c.target}` : c.current;
    showMessage(`First sampled wall contact at ${c.t.toFixed(3)} s (${location}). ${c.t === 0 ? 'The starting body does not fit. ' : ''}${data.stopOnContact ? 'Playback ends at contact; no wall response is simulated.' : 'The model continued without wall forces; subsequent motion is not physically valid.'}${data.error && !data.stopOnContact ? ' ' + data.error : ''}`);
  } else if (data.error) {
    status('Run stopped', 'error');
    showMessage(`The simulation stopped early. ${data.error}`);
  } else {
    status(data.goalReached ? 'Goal reached' : 'Search exhausted');
  }
}

async function runSimulation() {
  if (busy || !maze) return;
  if (contactEnabled.checked && (!stiffness.reportValidity() || !damping.reportValidity())) return;
  const seed = selectedSeed();
  if (seed === null) return;
  const geometry = selectedGeometry();
  if (!geometry) return;
  if ((seed !== maze.seed || layout.value !== maze.size || geometry.joints !== maze.jointCount || geometry.width !== maze.corridorWidth) && !await loadMaze(seed, layout.value)) return;
  resetResult();
  busy = true;
  syncControls();
  byId('run-label').textContent = 'Simulating…';
  status('Simulating', 'working');
  try {
    const job = await request('/api/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ seed: maze.seed, size: maze.size, jointCount: maze.jointCount, corridorWidth: maze.corridorWidth, stopOnContact: stopContact.checked, contactEnabled: contactEnabled.checked, stiffness: Number(stiffness.value), damping: Number(damping.value) }),
    });
    let outcome;
    do {
      await new Promise((resolve) => setTimeout(resolve, 750));
      outcome = await request(`/api/run/${job.id}`);
      if (outcome.state === 'running' && outcome.traversals) {
        const label = outcome.traversals === 1 ? 'traversal' : 'traversals';
        status(`Simulating · ${outcome.traversals} ${label}`, 'working');
      }
    } while (outcome.state === 'running');
    if (outcome.state === 'failed') throw new Error(outcome.message);
    loadResult(outcome.result);
    if (outcome.result.duration && !matchMedia('(prefers-reduced-motion: reduce)').matches) {
      setPlaying(true);
    }
  } catch (error) {
    status('Run unavailable', 'error');
    showMessage(error.message);
  } finally {
    busy = false;
    byId('run-label').textContent = 'Run simulation';
    syncControls();
  }
}

generate.addEventListener('click', () => {
  const seed = selectedSeed();
  if (seed === null) return;
  loadMaze(seed === maze?.seed ? randomSeed(seed) : seed, layout.value);
});
layout.addEventListener('change', () => loadMaze(selectedSeed() ?? maze?.seed ?? 42, layout.value));
seedInput.addEventListener('keydown', (event) => {
  if (event.key !== 'Enter') return;
  const seed = selectedSeed();
  if (seed !== null) loadMaze(seed, layout.value);
});
for (const input of [jointsInput, widthInput]) {
  input.addEventListener('change', () => loadMaze(selectedSeed() ?? maze?.seed ?? 42, layout.value));
}
contactEnabled.addEventListener('change', () => { stopContact.checked = !contactEnabled.checked; syncControls(); });
run.addEventListener('click', runSimulation);
play.addEventListener('click', () => {
  if (!result?.duration) return;
  if (time >= result.duration) setTime(0);
  setPlaying(!playing);
});
timeline.addEventListener('input', () => {
  setPlaying(false);
  setTime(Number(timeline.value));
});

loadMaze(42, layout.value);
