const PALETTE = {
  background: '#102820',
  backgroundLight: '#17362b',
  grid: '#355446',
  wall: '#738268',
  corridor: '#394d3a',
  centerline: '#667962',
  landmark: '#c4cead',
  trail: '#79d4a9',
  snakeDark: '#3eab88',
  snakeLight: '#72d4ae',
  goal: '#f0ce7d',
};

const LINK_LENGTH = 0.25;

function circle(context, x, y, radius) {
  context.moveTo(x + radius, y);
  context.arc(x, y, radius, 0, 2 * Math.PI);
}

function projectMaze(maze, width, height) {
  const coordinates = [...Object.values(maze.nodes), ...(maze.stagingSegment || [])];
  const radius = maze.junctionRadius;
  const xs = coordinates.map(([x]) => x);
  const ys = coordinates.map(([, y]) => y);
  const startExtent = (maze.jointCount+1)*maze.linkLength/2 + maze.bodyRadius;
  const minX = Math.min(Math.min(...xs) - radius, maze.nodes.S[0]-startExtent);
  const maxX = Math.max(Math.max(...xs) + radius, maze.nodes.S[0]+startExtent);
  const minY = Math.min(...ys) - radius;
  const maxY = Math.max(...ys) + radius;
  const horizontalMargin = Math.min(42, width * 0.1);
  const verticalMargin = Math.min(38, height * 0.1);
  const scale = Math.min(
    (width - 2 * horizontalMargin) / (maxX - minX),
    (height - 2 * verticalMargin) / (maxY - minY),
  );
  const centerX = (minX + maxX) / 2;
  const centerY = (minY + maxY) / 2;
  return {
    scale,
    point: ([x, y]) => [width / 2 + (x - centerX) * scale, height / 2 - (y - centerY) * scale],
  };
}

function drawBackground(context, width, height) {
  const wash = context.createRadialGradient(width * 0.46, height * 0.44, 0, width * 0.46, height * 0.44, Math.max(width, height) * 0.72);
  wash.addColorStop(0, PALETTE.backgroundLight);
  wash.addColorStop(1, PALETTE.background);
  context.fillStyle = wash;
  context.fillRect(0, 0, width, height);

  const spacing = 19;
  context.beginPath();
  for (let x = (width % spacing) / 2 + spacing / 2; x < width; x += spacing) {
    for (let y = (height % spacing) / 2 + spacing / 2; y < height; y += spacing) {
      circle(context, x, y, 0.75);
    }
  }
  context.fillStyle = PALETTE.grid;
  context.fill();
}

function drawCorridors(context, maze, projection) {
  const segments = new Path2D();
  for (const [from, to] of maze.edges) {
    segments.moveTo(...projection.point(maze.nodes[from]));
    segments.lineTo(...projection.point(maze.nodes[to]));
  }
  if (maze.stagingSegment) { segments.moveTo(...projection.point(maze.stagingSegment[0])); segments.lineTo(...projection.point(maze.stagingSegment[1])); }
  // Use exactly the polygonal free region used by the mechanical solver.
  const region = new Path2D();
  for (const polygon of maze.freePolygons) for (const ring of polygon) {
    region.moveTo(...projection.point(ring[0]));
    for (const point of ring.slice(1)) region.lineTo(...projection.point(point));
    region.closePath();
  }
  context.fillStyle = PALETTE.corridor;
  context.fill(region, 'evenodd');
  context.strokeStyle = PALETTE.wall;
  context.lineWidth = 1.3;
  context.stroke(region);

  context.save();
  context.setLineDash([2, 4]);
  context.strokeStyle = PALETTE.centerline;
  context.lineWidth = 0.9;
  context.stroke(segments);
  context.restore();
}

function drawLandmark(context, label, x, y, radius) {
  context.beginPath();
  if (label === 'G') {
    circle(context, x, y, 8);
    context.strokeStyle = PALETTE.goal;
    context.lineWidth = 1.2;
    context.stroke();
    context.beginPath();
    context.moveTo(x, y - 4.2);
    context.lineTo(x + 4.2, y);
    context.lineTo(x, y + 4.2);
    context.lineTo(x - 4.2, y);
    context.closePath();
    context.fillStyle = PALETTE.goal;
    context.fill();
    return;
  }
  if (label === 'S') {
    circle(context, x, y, 8);
    context.strokeStyle = PALETTE.trail;
    context.lineWidth = 1.2;
    context.stroke();
    return;
  }

  circle(context, x, y, 1.8);
  context.fillStyle = PALETTE.landmark;
  context.fill();
  context.font = '500 10px ui-monospace, monospace';
  context.textAlign = 'center';
  context.textBaseline = 'middle';
  context.fillText(label, x + Math.min(radius * 0.38, 13), y + Math.min(radius * 0.4, 12));
}

function badgePosition(maze, name, center, radius, boxWidth, width, height) {
  const [x, y] = center;
  const [worldX, worldY] = maze.nodes[name];
  const adjacent = maze.edges
    .filter(([from, to]) => from === name || to === name)
    .map(([from, to]) => maze.nodes[from === name ? to : from]);
  const gap = radius + 7;
  const candidates = {
    top: {x, y: y - gap - 10, occupied: adjacent.some(([ax, ay]) => ax === worldX && ay > worldY)},
    bottom: {x, y: y + gap + 10, occupied: adjacent.some(([ax, ay]) => ax === worldX && ay < worldY)},
    left: {x: x - gap - boxWidth / 2, y, occupied: adjacent.some(([ax, ay]) => ay === worldY && ax < worldX)},
    right: {x: x + gap + boxWidth / 2, y, occupied: adjacent.some(([ax, ay]) => ay === worldY && ax > worldX)},
  };
  const preferences = name === 'S' ? ['bottom', 'left', 'top', 'right'] : ['top', 'right', 'bottom', 'left'];
  const fits = (candidate) =>
    candidate.x - boxWidth / 2 >= 5 && candidate.x + boxWidth / 2 <= width - 5 &&
    candidate.y - 10 >= 5 && candidate.y + 10 <= height - 5;
  return preferences.map((key) => candidates[key]).find((candidate) => !candidate.occupied && fits(candidate));
}

function drawBadge(context, maze, name, projection, width, height) {
  const center = projection.point(maze.nodes[name]);
  const label = name === 'S' ? 'START' : 'GOAL';
  const color = name === 'S' ? PALETTE.trail : PALETTE.goal;
  context.font = '600 10px ui-monospace, monospace';
  const boxWidth = Math.ceil(context.measureText(label).width) + 17;
  const badge = badgePosition(maze, name, center, maze.junctionRadius * projection.scale, boxWidth, width, height);
  if (!badge) return;

  context.beginPath();
  context.roundRect(badge.x - boxWidth / 2, badge.y - 9, boxWidth, 18, 4);
  context.fillStyle = PALETTE.background;
  context.fill();
  context.strokeStyle = color;
  context.lineWidth = 0.8;
  context.stroke();
  context.fillStyle = color;
  context.textAlign = 'center';
  context.textBaseline = 'middle';
  context.fillText(label, badge.x, badge.y + 0.5);
}

function upperBound(frames, time) {
  let low = 0;
  let high = frames.length;
  while (low < high) {
    const middle = Math.floor((low + high) / 2);
    if (frames[middle].t <= time) low = middle + 1;
    else high = middle;
  }
  return low;
}

function interpolatePoint(start, end, amount) {
  return [
    start[0] + (end[0] - start[0]) * amount,
    start[1] + (end[1] - start[1]) * amount,
  ];
}

function drawTrail(context, trail, count, position) {
  if (!count) return;
  context.beginPath();
  context.moveTo(...trail[0]);
  for (let index = 1; index < count; index += 1) context.lineTo(...trail[index]);
  context.lineTo(...position);
  context.strokeStyle = PALETTE.trail;
  context.globalAlpha = 0.64;
  context.lineWidth = 1.8;
  context.lineCap = 'round';
  context.lineJoin = 'round';
  context.stroke();
  context.globalAlpha = 1;
}

function drawSnake(context, points, scale, contact=false, bodyRadius=.075) {
  const thickness = 2 * bodyRadius * scale;
  context.lineJoin = 'round';
  context.lineCap = 'round';
  context.beginPath();
  context.moveTo(...points[0]);
  for (const point of points.slice(1)) context.lineTo(...point);
  context.strokeStyle = PALETTE.background;
  context.lineWidth = thickness + 3;
  context.stroke();

  for (let index = points.length - 2; index >= 0; index -= 1) {
    context.beginPath();
    context.moveTo(...points[index]);
    context.lineTo(...points[index + 1]);
    context.lineWidth = thickness;
    context.strokeStyle = contact ? '#e76d60' : index % 2 ? PALETTE.snakeDark : PALETTE.snakeLight;
    context.stroke();
  }
  const [headX, headY] = points[0];
  context.beginPath();
  circle(context, headX, headY, Math.max(1.5, thickness * 0.5));
  context.fillStyle = PALETTE.goal;
  context.fill();
  context.strokeStyle = PALETTE.background;
  context.lineWidth = 1.2;
  context.stroke();
}

export function createMazeView(canvas) {
  const context = canvas.getContext('2d');
  const backdrop = document.createElement('canvas');
  const backdropContext = backdrop.getContext('2d');
  let maze = null;
  let frames = [];
  let trail = [];
  let time = 0;
  let width = 0;
  let height = 0;
  let projection = null;

  function draw() {
    if (!width || !height) return;
    context.drawImage(backdrop, 0, 0, width, height);
    if (!projection) return;

    if (!frames.length) {
      const [x, y] = maze.nodes.S;
      const links = maze.jointCount + 1;
      const points = Array.from({length: links+1}, (_, index) => projection.point([x + (links/2 - index) * maze.linkLength, y]));
      drawSnake(context, points, projection.scale, false, maze.bodyRadius);
      return;
    }

    const next = upperBound(frames, time);
    const before = frames[Math.max(0, next - 1)];
    const after = frames[next] ?? before;
    const mix = after.t > before.t ? (time - before.t) / (after.t - before.t) : 0;
    const position = projection.point(interpolatePoint(before.pos, after.pos, mix));
    const points = before.verts.map((vertex, index) => projection.point(interpolatePoint(vertex, after.verts[index], mix)));
    drawTrail(context, trail, next, position);
    drawSnake(context, points, projection.scale, before.wallContact && !(before.contactForces?.length), maze.bodyRadius);
    // Contact reactions in world coordinates, shown with bounded arrow length.
    for (const c of before.contactForces || []) {
      const p=projection.point(c.point), f=c.force, norm=Math.hypot(...f);
      if (norm < 1e-8) continue;
      const length=Math.min(48, 9+16*Math.log1p(norm));
      const dx=length*f[0]/norm, dy=-length*f[1]/norm;
      context.beginPath(); context.moveTo(...p); context.lineTo(p[0]+dx,p[1]+dy);
      const angle=Math.atan2(dy,dx);
      for(const delta of [-.5,.5]) {context.moveTo(p[0]+dx,p[1]+dy);context.lineTo(p[0]+dx-7*Math.cos(angle+delta),p[1]+dy-7*Math.sin(angle+delta));}
      context.strokeStyle='#f0ce7d'; context.lineWidth=2; context.stroke();
      context.beginPath(); circle(context,...p,3);context.fillStyle='#f0ce7d';context.fill();
    }
  }

  function updateTrail() {
    trail = projection ? frames.map((frame) => projection.point(frame.pos)) : [];
  }

  function rebuildBackdrop() {
    if (!width || !height) return;
    drawBackground(backdropContext, width, height);
    projection = maze ? projectMaze(maze, width, height) : null;
    if (maze && projection) {
      drawCorridors(backdropContext, maze, projection);
      for (const [name, point] of Object.entries(maze.nodes)) {
        const [x, y] = projection.point(point);
        drawLandmark(backdropContext, name, x, y, maze.junctionRadius * projection.scale);
      }
      drawBadge(backdropContext, maze, 'S', projection, width, height);
      drawBadge(backdropContext, maze, 'G', projection, width, height);
    }
    updateTrail();
    draw();
  }

  function resize() {
    const bounds = canvas.getBoundingClientRect();
    if (!bounds.width || !bounds.height) return;
    width = bounds.width;
    height = bounds.height;
    const ratio = window.devicePixelRatio || 1;
    canvas.width = backdrop.width = Math.max(1, Math.round(width * ratio));
    canvas.height = backdrop.height = Math.max(1, Math.round(height * ratio));
    for (const layer of [context, backdropContext]) {
      layer.setTransform(canvas.width / width, 0, 0, canvas.height / height, 0, 0);
    }
    rebuildBackdrop();
  }

  const observer = new ResizeObserver(resize);
  observer.observe(canvas);
  resize();

  return {
    setMaze(value) {
      maze = value;
      frames = [];
      time = 0;
      rebuildBackdrop();
    },
    setFrames(value) {
      frames = value ?? [];
      time = frames[0]?.t ?? 0;
      updateTrail();
      draw();
    },
    setTime(value) {
      time = frames.length ? Math.max(frames[0].t, Math.min(value, frames.at(-1).t)) : 0;
      draw();
    },
  };
}
