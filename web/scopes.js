const scopeColors = ["#007f73", "#7553ae", "#b06b2d"];
const defaultSignals = ["motor_drive", "joint_1", "spike_rate"];
const signalGroups = {
  "Motor control": {
    motor_drive: ["Motor recruitment", ""],
    run_latch: ["Run latch", ""],
    steering_bias: ["Steering bias", "rad"],
  },
  "Body pose": {
    body_x: ["Body X position", "m"],
    body_y: ["Body Y position", "m"],
    heading: ["Body heading", "rad"],
    joint_1: ["Joint 1 angle", "rad"],
    joint_2: ["Joint 2 angle", "rad"],
    joint_3: ["Joint 3 angle", "rad"],
    joint_4: ["Joint 4 angle", "rad"],
  },
  "Neural activity": {
    spike_rate: ["CPG spike rate", "Hz"],
  },
  "Neuron voltages": {
    voltage_1_left: ["Joint 1 left neuron voltage", ""],
    voltage_1_right: ["Joint 1 right neuron voltage", ""],
    voltage_2_left: ["Joint 2 left neuron voltage", ""],
    voltage_2_right: ["Joint 2 right neuron voltage", ""],
    voltage_3_left: ["Joint 3 left neuron voltage", ""],
    voltage_3_right: ["Joint 3 right neuron voltage", ""],
    voltage_4_left: ["Joint 4 left neuron voltage", ""],
    voltage_4_right: ["Joint 4 right neuron voltage", ""],
  },
  "Navigation": {
    memory_confirm: ["Broadcast confirmation", ""],
    memory_clear: ["Broadcast clearance", ""],
    memory_pending: ["Eligible synapses", "count"],
    network_north: ["North activation", ""],
    network_east: ["East activation", ""],
    network_south: ["South activation", ""],
    network_west: ["West activation", ""],
    network_return: ["Return activation", ""],
  },
};
for (let joint = 5; joint <= 12; joint++) {
  signalGroups["Body pose"][`joint_${joint}`] = [`Joint ${joint} angle`, "rad"];
  for (const side of ["left", "right"]) signalGroups["Neuron voltages"][`voltage_${joint}_${side}`] = [`Joint ${joint} ${side} neuron voltage`, ""];
}
const signalCatalog = Object.assign({}, ...Object.values(signalGroups));
const fallbackRanges = {
  motor_drive: [0, 1],
  run_latch: [-1, 1],
  steering_bias: [-1, 1],
  heading: [-Math.PI, Math.PI],
  joint_1: [-1, 1],
  joint_2: [-1, 1],
  joint_3: [-1, 1],
  joint_4: [-1, 1],
  spike_rate: [0, 100],
  network_north: [0, 1],
  network_east: [0, 1],
  network_south: [0, 1],
  network_west: [0, 1],
  network_return: [0, 1],
};

function firstAfter(times, time) {
  let low = 0;
  let high = times.length;
  while (low < high) {
    const midpoint = Math.floor((low + high) / 2);
    if (times[midpoint] <= time) {
      low = midpoint + 1;
    } else {
      high = midpoint;
    }
  }
  return low;
}

function addOptions(select, signals, selected, jointCount=4) {
  select.replaceChildren();
  for (const [group, entries] of Object.entries(signalGroups)) {
    const optgroup = document.createElement("optgroup");
    optgroup.label = group;
    for (const [id, [label]] of Object.entries(entries)) {
      const joint = /^(?:joint_|voltage_)(\d+)/.exec(id);
      if ((!joint || Number(joint[1]) <= jointCount) && (!signals || Object.hasOwn(signals,id))) optgroup.append(new Option(signals?.[id]?.label || label, id));
    }
    if (optgroup.children.length) select.append(optgroup);
  }
  const extra = Object.entries(signals || {}).filter(([id]) => !Object.hasOwn(signalCatalog, id));
  const groups = [["Synaptic eligibility", /^tag_/], ["Persistent conductance", /^mem_/], ["Action neuron voltages", /^action_v_/], ["More signals", /^(?!tag_|mem_|action_v_)/]];
  for (const [label, pattern] of groups) {
    const entries = extra.filter(([id]) => pattern.test(id));
    if (!entries.length) continue;
    const optgroup = document.createElement("optgroup");
    optgroup.label = label;
    for (const [id, signal] of entries) optgroup.append(new Option(signal.label || id, id));
    select.append(optgroup);
  }
  if ([...select.options].some(option => option.value === selected)) {
    select.value = selected;
  }
}

function rangeFor(id, values) {
  const fallback = fallbackRanges[id];
  if (!values.length) return fallback || [0, 1];
  let lower = fallback?.[0] ?? Infinity;
  let upper = fallback?.[1] ?? -Infinity;
  for (const value of values) {
    if (!Number.isFinite(value)) continue;
    lower = Math.min(lower, value);
    upper = Math.max(upper, value);
  }
  if (!Number.isFinite(lower)) return [0, 1];
  if (lower === upper) return [lower - 0.5, upper + 0.5];
  const rawIncrement = (upper - lower) / 3;
  const power = 10 ** Math.floor(Math.log10(rawIncrement));
  const factor = rawIncrement / power;
  const increment = (factor < 2 ? 1 : factor < 5 ? 2 : 5) * power;
  return [Math.floor(lower / increment) * increment, Math.ceil(upper / increment) * increment];
}

function labelNumber(value, digits = 2) {
  return Number(value.toFixed(digits)).toString();
}

function isVoltage(id) {
  return /^voltage_\d+_(left|right)$/.test(id);
}

function commonVoltageRange(signals) {
  let lower = -0.5;
  let upper = 1;
  for (const id of Object.keys(signals || {}).filter(isVoltage)) {
    for (const sample of signals?.[id]?.values || []) {
      if (!Number.isFinite(sample)) continue;
      lower = Math.min(lower, sample);
      upper = Math.max(upper, sample);
    }
  }
  return [Math.floor(lower * 4) / 4, Math.ceil(upper * 4) / 4];
}

function drawSamples(context, { times, values }, first, last, { x, y }) {
  context.beginPath();
  let active = false;
  for (let index = first; index < last; index++) {
    const sample = values[index];
    if (!Number.isFinite(sample)) {
      active = false;
      continue;
    }
    const column = x(times[index]);
    const row = y(sample);
    if (active) context.lineTo(column, row);
    else context.moveTo(column, row);
    active = true;
  }
  context.stroke();
}

function drawEnvelope(context, { times, values }, first, last, { x, y, left, right }) {
  const columns = [];
  let bucket;
  for (let index = first; index < last; index++) {
    const sample = values[index];
    if (!Number.isFinite(sample)) continue;
    const column = Math.floor(x(times[index]));
    if (column < left || column > right) continue;
    if (column !== bucket?.column) {
      bucket = { column, low: sample, high: sample, total: sample, count: 1 };
      columns.push(bucket);
    } else {
      bucket.low = Math.min(bucket.low, sample);
      bucket.high = Math.max(bucket.high, sample);
      bucket.total += sample;
      bucket.count++;
    }
  }

  context.globalAlpha = 0.26;
  context.lineWidth = 1;
  context.beginPath();
  for (const { column, low, high } of columns) {
    context.moveTo(column + 0.5, y(high));
    context.lineTo(column + 0.5, y(low));
  }
  context.stroke();
  context.globalAlpha = 1;
  context.lineWidth = 1.4;
  context.beginPath();
  let previous = -Infinity;
  for (const { column, total, count } of columns) {
    const row = y(total / count);
    if (column === previous + 1) context.lineTo(column + 0.5, row);
    else context.moveTo(column + 0.5, row);
    previous = column;
  }
  context.stroke();
}

export function createScopes(panels) {
  let signals = null;
  let jointCount = 4;
  let voltageRange = commonVoltageRange(null);
  let duration = 0;
  let time = 0;
  const scopes = [...panels].map((panel, index) => {
    const select = panel.querySelector(".scope-select");
    const canvas = panel.querySelector(".scope-canvas");
    const value = panel.querySelector(".scope-value");
    const empty = panel.querySelector(".scope-empty");
    const windowSelect = panel.querySelector(".scope-window");
    const detail = panel.querySelector(".scope-detail");
    const color = scopeColors[index % scopeColors.length];
    panel.style.setProperty("--scope-color", color);
    const layer = document.createElement("canvas");
    const scope = {
      select, canvas, value, empty, windowSelect, detail, color, layer,
      context: canvas.getContext("2d"),
      layerContext: layer.getContext("2d"),
      signal: null,
      range: [0, 1],
      cacheKey: null,
    };
    addOptions(select, null, panel.dataset.signal || defaultSignals[index % defaultSignals.length]);
    select.addEventListener("change", () => selectSignal(scope));
    windowSelect?.addEventListener("change", () => draw(scope));
    return scope;
  });

  function selectSignal(scope) {
    const id = scope.select.value;
    scope.signal = signals?.[id] || null;
    scope.range = isVoltage(id) ? voltageRange : rangeFor(id, scope.signal?.values || []);
    scope.cacheKey = null;
    const [label, defaultUnit] = signalCatalog[id] || [id, ""];
    const unit = scope.signal?.unit ?? defaultUnit;
    scope.canvas.setAttribute("role", "img");
    scope.canvas.setAttribute("aria-label", `${scope.signal?.label || label} over time${unit ? ` (${unit})` : ""}`);
    if (scope.empty) scope.empty.hidden = Boolean(scope.signal?.times.length);
    draw(scope);
  }

  function visibleTimes(scope) {
    const request = scope.windowSelect?.value || "auto";
    const selected = request === "auto" ? (isVoltage(scope.select.value) ? 2 : 0) : Number(request);
    const end = duration || (selected > 0 ? selected : 10);
    if (!(selected > 0) || (duration && selected >= end)) {
      return { bounds: [0, end], description: "Full run" };
    }
    const step = Math.min(0.05, selected / 50);
    const position = Math.round(time / step) * step;
    const start = Math.max(0, Math.min(end - selected, position - selected / 2));
    const size = selected < 1 ? `${Math.round(selected * 1000)} ms` : `${selected} s`;
    return { bounds: [start, start + selected], description: `${size} window` };
  }

  function drawBase(scope, bounds, plot, width, height, dpr, first, last, envelope) {
    const context = scope.layerContext;
    const [start, end] = bounds;
    const { left, right, top, bottom, x, y } = plot;
    const [lower, upper] = scope.range;
    context.setTransform(dpr, 0, 0, dpr, 0, 0);
    context.clearRect(0, 0, width, height);
    context.font = "10px ui-monospace, SFMono-Regular, Consolas, monospace";
    context.fillStyle = "#717c7c";
    context.strokeStyle = "#e3e9e6";
    context.lineWidth = 1;

    context.beginPath();
    context.textAlign = "right";
    context.textBaseline = "middle";
    for (let index = 0; index <= 2; index++) {
      const increment = (upper - lower) / 2;
      const signalValue = lower + index * increment;
      const row = y(signalValue);
      context.moveTo(left, row);
      context.lineTo(right, row);
      context.fillText(labelNumber(signalValue), left - 6, row);
    }
    context.textBaseline = "top";
    const span = end - start;
    const digits = span >= 20 ? 0 : span >= 2 ? 1 : span >= 0.5 ? 2 : 3;
    const labelWidth = context.measureText(`${end.toFixed(digits)}s`).width;
    const intervals = Math.max(1, Math.min(4, Math.floor((right - left) / (labelWidth * 1.6))));
    for (let index = 0; index <= intervals; index++) {
      const seconds = start + (end - start) * index / intervals;
      const column = x(seconds);
      context.moveTo(column, top);
      context.lineTo(column, bottom);
      context.textAlign = index === 0 ? "left" : index === intervals ? "right" : "center";
      context.fillText(`${labelNumber(seconds, digits)}s`, column, bottom + 6);
    }
    context.stroke();
    if (!scope.signal) {
      return;
    }

    context.save();
    context.beginPath();
    context.rect(left - 1, top - 1, right - left + 2, bottom - top + 2);
    context.clip();
    context.strokeStyle = scope.color;
    context.lineWidth = 1.65;
    context.lineJoin = "round";
    if (envelope) drawEnvelope(context, scope.signal, first, last, plot);
    else drawSamples(context, scope.signal, first, last, plot);
    context.restore();
  }

  function draw(scope) {
    const { canvas, context, layer, signal } = scope;
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (width < 85 || height < 42) return;
    const dpr = window.devicePixelRatio || 1;
    const pixelWidth = Math.round(width * dpr);
    const pixelHeight = Math.round(height * dpr);
    if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
      canvas.width = pixelWidth;
      canvas.height = pixelHeight;
      scope.cacheKey = null;
    }
    if (layer.width !== pixelWidth || layer.height !== pixelHeight) {
      layer.width = pixelWidth;
      layer.height = pixelHeight;
    }
    const { bounds, description } = visibleTimes(scope);
    const [start, end] = bounds;
    const [lower, upper] = scope.range;
    const left = 38;
    const right = width - 12;
    const top = 9;
    const bottom = height - 19;
    const x = (seconds) => left + (seconds - start) / (end - start) * (right - left);
    const y = (sample) => bottom - (sample - lower) / (upper - lower) * (bottom - top);
    const times = signal?.times || [];
    const first = Math.max(0, firstAfter(times, start) - 1);
    const last = Math.min(times.length, firstAfter(times, end) + 1);
    const envelope = last - first > (right - left) * 8;
    const detail = envelope ? `${description} · Min–max and mean` : description;
    if (scope.detail && scope.detail.textContent !== detail) scope.detail.textContent = detail;
    const cacheKey = [width, height, dpr, start, end].join(":");
    if (scope.cacheKey !== cacheKey) {
      drawBase(scope, bounds, { left, right, top, bottom, x, y }, width, height, dpr, first, last, envelope);
      scope.cacheKey = cacheKey;
    }

    context.setTransform(1, 0, 0, 1, 0, 0);
    context.clearRect(0, 0, pixelWidth, pixelHeight);
    context.drawImage(layer, 0, 0);
    let currentValue = "—";
    if (signal && signal.times.length) {
      context.setTransform(dpr, 0, 0, dpr, 0, 0);
      const column = x(Math.max(start, Math.min(time, end)));
      context.strokeStyle = scope.color;
      context.lineWidth = 1;
      context.setLineDash([3, 3]);
      context.beginPath();
      context.moveTo(column, top);
      context.lineTo(column, bottom);
      context.stroke();
      context.setLineDash([]);

      const index = firstAfter(signal.times, time + 1e-8) - 1;
      const sample = signal.values[index];
      if (Number.isFinite(sample)) {
        const unit = signal.unit ?? signalCatalog[scope.select.value]?.[1] ?? "";
        currentValue = `${labelNumber(sample, 3)}${unit ? ` ${unit}` : ""}`;
        context.fillStyle = scope.color;
        context.beginPath();
        context.arc(column, y(sample), 2.8, 0, Math.PI * 2);
        context.fill();
      }
    }
    if (scope.value.textContent !== currentValue) scope.value.textContent = currentValue;
  }

  for (const scope of scopes) selectSignal(scope);
  const redraw = () => scopes.forEach(draw);
  if (typeof ResizeObserver === "function") {
    const observer = new ResizeObserver(redraw);
    for (const scope of scopes) observer.observe(scope.canvas);
  } else {
    window.addEventListener("resize", redraw);
  }
  return {
    setJointCount(count) {
      jointCount = count;
      for (const scope of scopes) { addOptions(scope.select, signals, scope.select.value, jointCount); selectSignal(scope); }
    },
    setData(nextSignals, nextDuration) {
      signals = nextSignals;
      voltageRange = commonVoltageRange(signals);
      duration = Math.max(0, Number(nextDuration) || 0);
      time = 0;
      for (const scope of scopes) {
        addOptions(scope.select, signals, scope.select.value, jointCount);
        selectSignal(scope);
      }
    },
    setTime(nextTime) {
      time = Math.max(0, Math.min(Number(nextTime) || 0, duration));
      redraw();
    },
  };
}
