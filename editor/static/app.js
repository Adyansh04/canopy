// canopy map editor: draws the saved world and turns clicks and drags into /api/edit calls.
// Everything the page shows comes from /api/world; every change goes through the API, so a
// different client (another UI, an agent) sees and makes the same edits.
import { FLOOR, UNKNOWN, WALL, inPolygon, readPlan, toMap, toPlan, typeIn } from "./floor_plan.js";

const canvas = document.getElementById("map");
const ctx = canvas.getContext("2d");
const hint = document.getElementById("hint");
const statusBar = document.getElementById("status");
const selectionPanel = document.getElementById("selection");

let world = null;
const mapImage = new Image();
const view = { scale: 1, x: 0, y: 0 };
let selected = null; // { kind: "object" | "room", id }
let drag = null; // The gesture in progress; see onDown.
// null, "add", "split", "merge" or "plan": what the next gesture on the map means.
let mode = null;
let preview = null; // A box being moved, turned or resized, before the edit is sent.
let drawn = null; // A rectangle drawn for "add" or "split": { yaw, corners }.
const HANDLE_PX = 7;
const ROTATE_PX = 26;

async function call(path, body) {
  const response = await fetch(path, {
    method: body === undefined ? "GET" : "POST",
    headers: { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const answer = await response.json();
  if (!response.ok) {
    const error = new Error(answer.error || response.statusText);
    error.status = response.status;
    throw error;
  }
  return answer;
}

async function edit(op, message) {
  try {
    const answer = await call("/api/edit", op);
    show(answer.world);
    say(message || `${op.op} done`);
    return answer.created || [];
  } catch (error) {
    say(error.message, true);
    return null;
  }
}

async function command(path, message) {
  try {
    const answer = await call(path, {});
    show(answer.world);
    say(answer.message || message);
  } catch (error) {
    say(error.message, true);
  }
}

async function save() {
  try {
    const answer = await call("/api/save", {});
    show(answer.world);
    say(answer.message);
  } catch (error) {
    // canopy saved since the page read the world: this session's edits can be made again on it.
    if (error.status === 409 && window.confirm(`${error.message}\n\nRebase your ${world.unsaved} edits now?`)) {
      return command("/api/rebase", "made again");
    }
    say(error.message, true);
  }
}

function say(text, isError = false) {
  statusBar.textContent = text;
  statusBar.classList.toggle("error", isError);
}

function toPixel(x, y) {
  const m = world.map;
  return [(x - m.origin[0]) / m.resolution, m.height - (y - m.origin[1]) / m.resolution];
}

function toScreen(x, y) {
  const [px, py] = toPixel(x, y);
  return [px * view.scale + view.x, py * view.scale + view.y];
}

function toWorld(sx, sy) {
  const m = world.map;
  const px = (sx - view.x) / view.scale;
  const py = (sy - view.y) / view.scale;
  return [m.origin[0] + px * m.resolution, m.origin[1] + (m.height - py) * m.resolution];
}

function local(box, x, y) {
  const c = Math.cos(box.yaw);
  const s = Math.sin(box.yaw);
  const dx = x - box.centre[0];
  const dy = y - box.centre[1];
  return [c * dx + s * dy, -s * dx + c * dy];
}

function fromLocal(box, u, v) {
  const c = Math.cos(box.yaw);
  const s = Math.sin(box.yaw);
  return [box.centre[0] + c * u - s * v, box.centre[1] + s * u + c * v];
}

function corners(box) {
  const [hu, hv] = [box.size[0] / 2, box.size[1] / 2];
  return [[hu, hv], [-hu, hv], [-hu, -hv], [hu, -hv]].map(([u, v]) => fromLocal(box, u, v));
}

function inBox(box, x, y) {
  const [u, v] = local(box, x, y);
  return Math.abs(u) <= box.size[0] / 2 && Math.abs(v) <= box.size[1] / 2;
}

// The walls' angle, which canopy lays boxes along: the most common yaw, a quarter turn apart.
function wallYaw() {
  const counts = new Map();
  for (const object of world.objects) {
    const quarter = Math.PI / 2;
    const yaw = Math.round((((object.yaw % quarter) + quarter) % quarter) * 50) / 50;
    counts.set(yaw, (counts.get(yaw) || 0) + 1);
  }
  let best = 0;
  let most = 0;
  for (const [yaw, count] of counts) {
    if (count > most) {
      best = yaw;
      most = count;
    }
  }
  return best;
}

function roomCentre(room) {
  if (room.outline && room.outline.length) {
    const n = room.outline.length;
    return [
      room.outline.reduce((sum, p) => sum + p[0], 0) / n,
      room.outline.reduce((sum, p) => sum + p[1], 0) / n,
    ];
  }
  return [room.x, room.y];
}

// What a room is called on the page: a name somebody gave it, else its type, else canopy's own
// "room C".
function titleOf(room) {
  const given = room.name && !/^room ([A-Z]|\d+)$/.test(room.name);
  return `${room.id} ${given ? room.name : room.type || room.name}`;
}

function objectById(id) {
  return world.objects.find((object) => object.id === id);
}

function roomById(id) {
  return world.rooms.find((room) => room.id === id);
}

function suspicion(kind, id) {
  return world.suggestions.find((s) => s.kind === kind && s.id === id);
}

function objectAt(x, y) {
  const hits = world.objects.filter((object) => object.shown && inBox(boxOf(object), x, y));
  hits.sort((a, b) => a.size[0] * a.size[1] - b.size[0] * b.size[1]);
  return hits[0] || null;
}

function roomAt(x, y) {
  const outlined = world.rooms.find((room) => room.outline.length > 2 && inPolygon(room.outline, x, y));
  if (outlined) {
    return outlined;
  }
  // Worlds saved before rooms carried outlines: the room whose point is nearest.
  let best = null;
  let nearest = 1.5;
  for (const room of world.rooms) {
    const d = Math.hypot(room.x - x, room.y - y);
    if (d < nearest) {
      best = room;
      nearest = d;
    }
  }
  return best;
}

function boxOf(object) {
  return preview && preview.id === object.id ? preview : object;
}

// Which part of the selected box the pointer is on: a corner, the turning handle, or inside.
function handleAt(sx, sy) {
  if (!selected || selected.kind !== "object") {
    return null;
  }
  const object = objectById(selected.id);
  if (!object) {
    return null;
  }
  const box = boxOf(object);
  const points = corners(box).map(([x, y]) => toScreen(x, y));
  for (let i = 0; i < points.length; i++) {
    if (Math.hypot(points[i][0] - sx, points[i][1] - sy) <= HANDLE_PX + 2) {
      return { kind: "corner", index: i };
    }
  }
  const knob = rotateKnob(box);
  if (Math.hypot(knob[0] - sx, knob[1] - sy) <= HANDLE_PX + 2) {
    return { kind: "rotate" };
  }
  const [x, y] = toWorld(sx, sy);
  return inBox(box, x, y) ? { kind: "move" } : null;
}

function rotateKnob(box) {
  const [ex, ey] = toScreen(...fromLocal(box, 0, box.size[1] / 2));
  const [cx, cy] = toScreen(...box.centre);
  const length = Math.hypot(ex - cx, ey - cy) || 1;
  return [ex + ((ex - cx) / length) * ROTATE_PX, ey + ((ey - cy) / length) * ROTATE_PX];
}

// A canvas cleared and as fine as the screen, drawn on in its own pixels.
function sharp(surface) {
  const ratio = window.devicePixelRatio || 1;
  const { clientWidth: width, clientHeight: height } = surface;
  if (surface.width !== width * ratio || surface.height !== height * ratio) {
    surface.width = width * ratio;
    surface.height = height * ratio;
  }
  const context = surface.getContext("2d");
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  context.clearRect(0, 0, width, height);
  return context;
}

// A word on a light ground, readable over whatever is drawn there.
function tag(context, word, sx, sy, colour) {
  context.font = "12px system-ui, sans-serif";
  context.textAlign = "center";
  const width = context.measureText(word).width + 6;
  context.fillStyle = "rgba(255, 255, 255, 0.78)";
  context.fillRect(sx - width / 2, sy - 8, width, 15);
  context.fillStyle = colour;
  context.fillText(word, sx, sy + 4);
}

function draw() {
  sharp(canvas);
  if (!world) {
    return;
  }
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(mapImage, view.x, view.y, world.map.width * view.scale, world.map.height * view.scale);

  const style = getComputedStyle(document.documentElement);
  const colour = (name) => style.getPropertyValue(name).trim();

  world.rooms.forEach((room, index) => {
    const hue = (index * 67) % 360;
    if (room.outline.length > 2) {
      ctx.beginPath();
      room.outline.forEach(([x, y], i) => {
        const [sx, sy] = toScreen(x, y);
        i ? ctx.lineTo(sx, sy) : ctx.moveTo(sx, sy);
      });
      ctx.closePath();
      ctx.fillStyle = `hsla(${hue}, 70%, 55%, 0.16)`;
      ctx.fill();
      const chosen = selected && selected.kind === "room" && selected.id === room.id;
      ctx.lineWidth = chosen ? 3 : 1;
      ctx.strokeStyle = `hsla(${hue}, 70%, 40%, ${chosen ? 0.9 : 0.5})`;
      ctx.stroke();
    }
    if (plan) {
      return;  // Its own names stand there.
    }
    const [sx, sy] = toScreen(...roomCentre(room));
    const text = titleOf(room);
    ctx.font = "bold 15px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillStyle = `hsl(${hue}, 60%, 32%)`;
    ctx.fillText(text, sx, sy);
    if (suspicion("room", room.id)) {
      ctx.fillStyle = colour("--suspect");
      ctx.fillText("?", sx + ctx.measureText(text).width / 2 + 8, sy);
    }
  });

  const isChosen = (object) => selected && selected.kind === "object" && selected.id === object.id;
  // A removed object only while it is selected, from the Removed list.
  for (const object of plan ? [] : world.objects.filter((o) => o.shown || isChosen(o))) {
    const box = boxOf(object);
    const chosen = isChosen(object);
    let stroke = colour("--object");
    if (!object.shown) {
      stroke = colour("--danger");
    } else if (object.checked) {
      stroke = colour("--checked");
    } else if (suspicion("object", object.id)) {
      stroke = colour("--suspect");
    }
    const points = corners(box).map(([x, y]) => toScreen(x, y));
    ctx.beginPath();
    points.forEach(([sx, sy], i) => (i ? ctx.lineTo(sx, sy) : ctx.moveTo(sx, sy)));
    ctx.closePath();
    ctx.setLineDash(object.box_pinned ? [5, 3] : []);
    ctx.lineWidth = chosen ? 3 : 1.5;
    ctx.strokeStyle = stroke;
    ctx.stroke();
    ctx.setLineDash([]);
    if (chosen) {
      ctx.fillStyle = "rgba(47, 111, 221, 0.12)";
      ctx.fill();
      ctx.fillStyle = stroke;
      for (const [sx, sy] of points) {
        ctx.fillRect(sx - HANDLE_PX / 2, sy - HANDLE_PX / 2, HANDLE_PX, HANDLE_PX);
      }
      const knob = rotateKnob(box);
      const [ex, ey] = toScreen(...fromLocal(box, 0, box.size[1] / 2));
      ctx.beginPath();
      ctx.moveTo(ex, ey);
      ctx.lineTo(knob[0], knob[1]);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(knob[0], knob[1], HANDLE_PX / 1.4, 0, 2 * Math.PI);
      ctx.fill();
    }
    if (view.scale >= 0.9 || chosen) {
      tag(ctx, object.label, ...toScreen(...box.centre), stroke);
    }
    if (chosen) {
      drawExpected(object, stroke);
    }
  }

  if (drawn) {
    ctx.beginPath();
    drawn.corners.map(([x, y]) => toScreen(x, y)).forEach(([sx, sy], i) => (i ? ctx.lineTo(sx, sy) : ctx.moveTo(sx, sy)));
    ctx.closePath();
    ctx.setLineDash([6, 4]);
    ctx.lineWidth = 2;
    ctx.strokeStyle = colour("--suspect");
    ctx.stroke();
    ctx.setLineDash([]);
  }
  if (plan) {
    drawPlanOver(colour);
    if (mode === "plan") {
      drawPlanBeside();
    }
  }
}

// Where else canopy looks for an object, numbered as in the panel.
function drawExpected(object, stroke) {
  ctx.lineWidth = 1.5;
  ctx.strokeStyle = stroke;
  object.expected.forEach((place, n) => {
    if (!place.size) {
      return;  // Somewhere in a room, as the panel says.
    }
    ctx.setLineDash([2, 4]);
    ctx.beginPath();
    ctx.moveTo(...toScreen(...object.centre));
    ctx.lineTo(...toScreen(...place.centre));
    corners(place).map(([x, y]) => toScreen(x, y)).forEach(([sx, sy], i) => (i ? ctx.lineTo(sx, sy) : ctx.moveTo(sx, sy)));
    ctx.closePath();
    ctx.stroke();
    ctx.setLineDash([]);
    tag(ctx, `${n + 1}`, ...toScreen(...place.centre), stroke);
  });
}

// A floor plan being placed on the map, or null: its picture, how light it is, the names on it, the
// points clicked on both, and once there are three what readPlan() made of it.
let plan = null;
const planCanvas = document.getElementById("plan");
const planView = { scale: 1, x: 0, y: 0 };
let planDrag = null;
const PAIRS = 3;
// Enough for a line one pixel wide on a large plan; and the pixels a side its walls are read at.
const MOST_PIXELS = 3000;
const WALL_PIXELS = 1000;

async function loadPlan(file) {
  try {
    const drawing = file.type === "image/svg+xml" ? readSvg(await file.text()) : { picture: file, names: [] };
    const image = new Image();
    image.src = URL.createObjectURL(drawing.picture);
    await image.decode();
    plan = { image, names: drawing.names, pairs: [], waiting: null, dark: 50, turned: new Set(), light: lightnessOf(image), result: null };
    placePlan();
  } catch (error) {
    say(`${file.name} is no picture this browser can draw: ${error.message}`, true);
  }
}

// An SVG's names are text it can be asked for, and which its walls are read without.
function readSvg(source) {
  const svg = new DOMParser().parseFromString(source, "image/svg+xml").documentElement;
  if (svg.nodeName !== "svg") {
    throw new Error("the file holds no SVG");
  }
  // Only plain pixels say a size on the screen: 100% or 21cm of what?
  const pixels = (side) => (/^\s*[\d.]+\s*(px)?\s*$/i.test(svg.getAttribute(side) || "") ? parseFloat(svg.getAttribute(side)) : 0);
  let [width, height] = ["width", "height"].map((side, i) => pixels(side) || svg.viewBox.baseVal[side] || [1000, 750][i]);
  if (svg.viewBox.baseVal.width) {
    // One drawn in metres is a few units wide.
    const larger = Math.max(1, 1000 / Math.max(width, height));
    [width, height] = [width * larger, height * larger];
  }
  svg.setAttribute("width", width);
  svg.setAttribute("height", height);
  const holder = el("div", { class: "measured" });
  holder.append(document.importNode(svg, true));
  document.body.append(holder);
  const frame = holder.firstChild.getBoundingClientRect();
  const lines = [...holder.querySelectorAll("text")]
    .map((node) => ({ name: node.textContent.replace(/\s+/g, " ").trim(), box: node.getBoundingClientRect() }))
    // Sizes and areas are written on a plan as well.
    .filter(({ name }) => /\p{L}{2}/u.test(name.replace(/\b(sqm|mm|cm|qm)\b/gi, "")))
    .sort((one, other) => one.box.top - other.box.top);
  holder.remove();
  const names = [];
  for (const { name, box } of lines) {
    const above = names.find((other) => box.left < other.box.right && box.right > other.box.left && box.top - other.box.bottom < 0.6 * box.height);
    if (above) {
      above.name += ` ${name}`;
      above.box = { left: Math.min(box.left, above.box.left), right: Math.max(box.right, above.box.right), top: above.box.top, bottom: box.bottom };
    } else {
      names.push({ name, box: { left: box.left, right: box.right, top: box.top, bottom: box.bottom } });
    }
  }
  svg.querySelectorAll("text").forEach((node) => node.remove());
  return {
    picture: new Blob([new XMLSerializer().serializeToString(svg)], { type: "image/svg+xml" }),
    names: names.map(({ name, box }) => ({ name, at: [(box.left + box.right) / 2 - frame.left, (box.top + box.bottom) / 2 - frame.top] })),
  };
}

// The picture as the darkest of each few pixels, 0 to 255, so that no thin line is lost, and how
// many of its pixels one of these stands for.
function lightnessOf(image) {
  const longest = Math.max(image.naturalWidth, image.naturalHeight);
  const shrink = Math.min(1, MOST_PIXELS / longest);
  const [width, height] = [image.naturalWidth, image.naturalHeight].map((side) => Math.max(1, Math.round(side * shrink)));
  const drawn = Object.assign(document.createElement("canvas"), { width, height }).getContext("2d", { willReadFrequently: true });
  drawn.fillStyle = "#fff";
  drawn.fillRect(0, 0, width, height);
  drawn.drawImage(image, 0, 0, width, height);
  const { data } = drawn.getImageData(0, 0, width, height);
  const block = Math.ceil(Math.max(width, height) / WALL_PIXELS);
  const light = { width: Math.ceil(width / block), height: Math.ceil(height / block), block: block / shrink };
  light.pixels = new Uint8Array(light.width * light.height).fill(255);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const at = 4 * (y * width + x);
      const value = 0.3 * data[at] + 0.6 * data[at + 1] + 0.1 * data[at + 2];
      const into = Math.floor(y / block) * light.width + Math.floor(x / block);
      light.pixels[into] = Math.min(light.pixels[into], value);
    }
  }
  return light;
}

// The map's cells as floor_plan.js has them, from the picture the page draws.
function mapCells() {
  const { width, height } = world.map;
  const drawn = Object.assign(document.createElement("canvas"), { width, height }).getContext("2d", { willReadFrequently: true });
  drawn.drawImage(mapImage, 0, 0);
  const { data } = drawn.getImageData(0, 0, width, height);
  return Uint8Array.from({ length: width * height }, (_, i) => (data[4 * i] > 240 ? FLOOR : data[4 * i] < 100 ? WALL : UNKNOWN));
}

function placePlan() {
  stopMode();
  clearSelection();
  mode = "plan";
  plan.result = null;
  plan.pairs = [];
  plan.waiting = null;
  document.getElementById("stage").classList.add("placing");
  fitPlan();
  fit();
  askForPoint();
}

function fitPlan() {
  const { clientWidth: width, clientHeight: height } = planCanvas;
  planView.scale = Math.min(width / plan.image.naturalWidth, height / plan.image.naturalHeight) * 0.95;
  planView.x = (width - plan.image.naturalWidth * planView.scale) / 2;
  planView.y = (height - plan.image.naturalHeight * planView.scale) / 2;
}

function askForPoint() {
  planCanvas.classList.toggle("next", !plan.waiting);
  canvas.classList.toggle("next", Boolean(plan.waiting));
  renderPlan();
  redraw();
}

// A click on the plan while it is placed: a corner, whose place on the map is asked for next.
function pointOnPlan(sx, sy) {
  plan.waiting = [(sx - planView.x) / planView.scale, (sy - planView.y) / planView.scale];
  askForPoint();
}

function pointOnMap(x, y) {
  if (!plan.waiting) {
    return say("click the corner on the plan first", true);
  }
  plan.pairs.push({ plan: plan.waiting, map: [x, y] });
  plan.waiting = null;
  if (plan.pairs.length < PAIRS) {
    return askForPoint();
  }
  mode = null;
  document.getElementById("stage").classList.remove("placing");
  canvas.classList.remove("next");
  fit();
  comparePlan();
}

function comparePlan() {
  const { light, pairs, names, dark } = plan;
  // Its pixels are counted in the picture's own, the walls' in blocks of them.
  const small = ([u, v]) => [u / light.block, v / light.block];
  const walls = { width: light.width, height: light.height, dark: light.pixels.map((value) => Number(value < 2.55 * dark)) };
  const known = world.rooms.filter((room) => room.outline.length > 2);
  try {
    plan.result = readPlan(
      walls,
      pairs.map((pair) => ({ ...pair, plan: small(pair.plan) })),
      names.map((name) => ({ ...name, at: small(name.at) })),
      { ...world.map, cells: mapCells() },
      known,
    );
    const agree = plan.result.rooms.filter((room) => room.agrees).length;
    const lost = plan.result.unplaced.length ? `; in no room of it: ${plan.result.unplaced.join(", ")}` : "";
    say(`${agree} of the plan's ${plan.result.rooms.length} rooms agree with the map${lost}`);
  } catch (error) {
    say(error.message, true);
    return placePlan();
  }
  renderPlan();
  redraw();
}

function closePlan() {
  URL.revokeObjectURL(plan.image.src);
  plan = null;
  mode = mode === "plan" ? null : mode;
  document.getElementById("stage").classList.remove("placing");
  canvas.classList.remove("next");
  renderPlan();
  fit();
  redraw();
}

// Names a room of the plan, or the part of it round a point: what a picture does not say itself.
function nameOnPlan(name, place) {
  const [u, v] = toPlan(plan.result.fit, ...place);
  plan.names.push({ name, at: [u * plan.light.block, v * plan.light.block] });
  comparePlan();
}

function renameOnPlan(room, name) {
  // Two rooms may go by one name: this one's is the nearest.
  const [u, v] = toPlan(plan.result.fit, ...room.middle);
  const away = ({ at: [x, y] }) => Math.hypot(x - u * plan.light.block, y - v * plan.light.block);
  const known = plan.names.filter((other) => other.name === room.name).sort((a, b) => away(a) - away(b))[0];
  if (!known) {
    return name && nameOnPlan(name, room.middle);
  }
  if (name) {
    known.name = name;
  } else {
    plan.names.splice(plan.names.indexOf(known), 1);
  }
  comparePlan();
}

function takePlan() {
  const rooms = plan.result.rooms.filter(isTaken).map(({ name, outline }) => {
    const type = typeIn(name, world.room_types, world.room_words);
    return { name, outline, ...(type && { type }) };
  });
  edit({ op: "plan", rooms }, `took ${rooms.length} rooms from the plan`).then((done) => done && closePlan());
}

// What agrees is taken, and what does not is left, until its box is ticked the other way.
function isTaken(room) {
  return room.agrees !== plan.turned.has(keyOf(room));
}

// Which room of the plan this is, also after the plan was read again; two can have one name.
function keyOf(room) {
  return `${room.name} ${room.middle.map(Math.round)}`;
}

function renderPlan() {
  const section = document.getElementById("plan-section");
  section.hidden = !plan;
  if (!plan) {
    return section.replaceChildren();
  }
  if (!plan.result) {
    const pair = plan.pairs.length + 1;
    const where = plan.waiting ? "Now click the same corner on the map." : "Click a corner of the building on the plan.";
    return section.replaceChildren(
      el("h3", {}, "Place the plan "),
      el("p", {}, el("strong", {}, `Point ${pair} of ${PAIRS}. `), where),
      el("p", { class: "muted small" }, "Corners far apart place it best. It is then moved onto the walls, so a click need not be exact."),
      el("div", { class: "row" },
        plan.pairs.length || plan.waiting ? el("button", { onclick: placePlan }, "Start again") : "",
        el("button", { onclick: closePlan }, "Close"),
      ),
    );
  }
  const { rooms } = plan.result;
  const taken = rooms.filter(isTaken).length;
  const darkness = el("input", { type: "range", min: 5, max: 95, step: 5, value: plan.dark });
  darkness.addEventListener("change", () => {
    plan.dark = Number(darkness.value);
    comparePlan();
  });
  section.replaceChildren(
    el("h3", {}, "Rooms on the plan"),
    el("p", { class: "muted small" }, "Green ones agree with the map. Orange ones do not, for the reason given; red marks a wall one of the two lacks. Click the map to name a part of a room."),
    el("ul", { id: "plan-rooms" }, rooms.map((room) => {
      const box = el("input", { type: "checkbox", title: "Take this room", checked: isTaken(room) });
      box.addEventListener("change", () => {
        plan.turned.delete(keyOf(room)) || plan.turned.add(keyOf(room));
        renderPlan();
        redraw();
      });
      const name = el("input", { value: room.name, placeholder: "no name on the plan" });
      name.addEventListener("change", () => renameOnPlan(room, name.value.trim()));
      return el("li", {}, box, name, el("span", { class: "muted small" }, `${room.area.toFixed(1)} m²`),
        room.agrees ? null : el("ul", { class: "reasons" }, room.reasons.map((reason) => el("li", {}, reason))));
    })),
    field("Walls are drawn at least this dark: move it if walls are missed or pale lines are taken for them", darkness),
    el("div", { class: "row" },
      el("button", { class: "primary", disabled: !taken, onclick: takePlan }, taken === 1 ? "Take the room" : `Take the ${taken} rooms`),
      el("button", { onclick: placePlan }, "Place it again"),
      el("button", { onclick: closePlan }, "Close"),
    ),
  );
}

// The plan's picture on its own canvas, with the corners clicked so far.
function drawPlanBeside() {
  const context = sharp(planCanvas);
  context.drawImage(plan.image, planView.x, planView.y, plan.image.naturalWidth * planView.scale, plan.image.naturalHeight * planView.scale);
  for (const { name, at } of plan.names) {
    tag(context, name, planView.x + at[0] * planView.scale, planView.y + at[1] * planView.scale, "#333");
  }
  const points = plan.pairs.map((pair) => pair.plan).concat(plan.waiting ? [plan.waiting] : []);
  points.forEach(([u, v], i) => pin(context, planView.x + u * planView.scale, planView.y + v * planView.scale, i + 1));
}

// On the map: the corners while the plan is placed, and then the plan with its rooms.
function drawPlanOver(colour) {
  if (!plan.result) {
    plan.pairs.forEach((pair, i) => pin(ctx, ...toScreen(...pair.map), i + 1));
    return;
  }
  const { fit: placed, rooms } = plan.result;
  const [ox, oy] = toScreen(...toMap(placed, 0, 0));
  const [ux, uy] = toScreen(...toMap(placed, 1 / plan.light.block, 0));
  const [vx, vy] = toScreen(...toMap(placed, 0, 1 / plan.light.block));
  ctx.save();
  ctx.globalAlpha = 0.25;
  ctx.transform(ux - ox, uy - oy, vx - ox, vy - oy, ox, oy);
  ctx.drawImage(plan.image, 0, 0);
  ctx.restore();
  for (const room of rooms) {
    const tone = colour(room.agrees ? "--checked" : "--suspect");
    ctx.beginPath();
    room.outline.map((corner) => toScreen(...corner)).forEach(([sx, sy], i) => (i ? ctx.lineTo(sx, sy) : ctx.moveTo(sx, sy)));
    ctx.closePath();
    ctx.setLineDash(isTaken(room) ? [] : [6, 4]);
    ctx.lineWidth = 3;
    ctx.strokeStyle = tone;
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = colour("--danger");
    const side = Math.max(view.scale, 2);  // One cell of the map.
    for (const [sx, sy] of [...room.missing, ...room.across].map((cell) => toScreen(...cell))) {
      ctx.fillRect(sx - side / 2, sy - side / 2, side, side);
    }
    tag(ctx, room.name || "no name", ...toScreen(...room.middle), tone);
  }
}

function pin(context, x, y, number) {
  const style = getComputedStyle(document.documentElement);
  context.beginPath();
  context.arc(x, y, 9, 0, 2 * Math.PI);
  context.fillStyle = style.getPropertyValue("--accent").trim();
  context.fill();
  context.font = "bold 12px system-ui, sans-serif";
  context.textAlign = "center";
  context.fillStyle = "#fff";
  context.fillText(number, x, y + 4);
}

function redraw() {
  requestAnimationFrame(draw);
}

function fit() {
  const { clientWidth: width, clientHeight: height } = canvas;
  view.scale = Math.min(width / world.map.width, height / world.map.height) * 0.95;
  view.x = (width - world.map.width * view.scale) / 2;
  view.y = (height - world.map.height * view.scale) / 2;
}

function centreOn(x, y) {
  const [sx, sy] = toScreen(x, y);
  view.x += canvas.clientWidth / 2 - sx;
  view.y += canvas.clientHeight / 2 - sy;
}

// Builds an element; text is always set as text, never parsed: names come from a model.
function el(tag, attributes = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attributes)) {
    if (key.startsWith("on")) {
      node.addEventListener(key.slice(2), value);
    } else if (value !== undefined && value !== null && value !== false) {
      node.setAttribute(key, value === true ? "" : value);
    }
  }
  for (const child of children.flat()) {
    if (child !== null && child !== undefined && child !== false) {
      node.append(child instanceof Node ? child : document.createTextNode(String(child)));
    }
  }
  return node;
}

// Appends to the side panel, skipping the parts a condition left out.
function put(...parts) {
  selectionPanel.append(...parts.filter((part) => part !== null && part !== undefined && part !== false));
}

function field(title, input) {
  return el("label", { class: "field" }, el("span", {}, title), input);
}

function renderPanel() {
  selectionPanel.replaceChildren();
  if (mode === "add" && drawn) {
    return renderNewObject();
  }
  if (mode === "split" && drawn) {
    return renderSplit();
  }
  if (!selected) {
    selectionPanel.append(el("p", { class: "muted" }, "Click an object or a room on the map."));
    return;
  }
  if (selected.kind === "object") {
    const object = objectById(selected.id);
    return object ? renderObject(object) : clearSelection();
  }
  const room = roomById(selected.id);
  return room ? renderRoom(room) : clearSelection();
}

// Why canopy looks for an object somewhere else than where it is drawn.
function reasonOf(place) {
  const on = place.support ? ` on O${place.support}` : place.size ? "" : ` in ${place.room}`;
  const why = {
    put_down: `a hand let go of it here${on}`,
    rode_along: `it rode along${on}`,
    stood_here: `it stood here${place.times > 1 ? ` ${place.times} times` : " before"}${on}`,
    told: `somebody said so${on}`,
    seen_then: `an old picture shows it here${on}`,
  }[place.why] || place.why;
  return `${why}${place.empty ? ", found empty since" : ""}`;
}

function renderObject(object) {
  const reasons = suspicion("object", object.id);
  const twins = object.may_be.filter(objectById);
  const label = el("input", { list: "labels", value: object.label });
  const name = el("input", { value: object.name, placeholder: "no name yet" });
  const votes = Object.entries(object.votes)
    .slice(0, 4)
    .map(([word, weight]) => `${word} ${weight.toFixed(1)}`)
    .join(" · ");
  put(
    el(
      "h3",
      {},
      `O${object.id} ${object.label} `,
      object.checked ? el("span", { class: "badge checked" }, "checked") : null,
      " ",
      object.box_pinned ? el("span", { class: "badge" }, "box set by hand") : null,
      " ",
      object.state !== "active" ? el("span", { class: "badge" }, object.state) : null,
    ),
    object.crop ? el("img", { class: "crop", src: `/api/crops/O${object.id}.jpg`, alt: `what the camera saw of O${object.id}` }) : null,
    reasons ? el("ul", { class: "reasons" }, reasons.reasons.map((r) => el("li", {}, r))) : null,
    object.removed_by ? el("ul", { class: "reasons" }, el("li", {}, object.removed_by)) : null,
    twins.length ? el("ul", { class: "reasons" }, el("li", {}, "may be ",
      twins.flatMap((id, n) => [n ? " or " : "", el("button", { class: "link", onclick: () => goTo({ kind: "object", id }) }, `O${id}`)]),
      ", moved here: nothing tells them apart")) : null,
    field("What it is", label),
    el("div", { class: "row" },
      el("button", { onclick: () => edit({ op: "label", id: object.id, label: label.value }, `O${object.id} is now ${label.value}`) }, "Set label"),
      object.operator_label ? el("button", { onclick: () => edit({ op: "label", id: object.id, label: "" }, `O${object.id} goes back to the detector's label`) }, "Use the votes") : null,
    ),
    field("Name", name),
    el("div", { class: "row" },
      el("button", { onclick: () => edit({ op: "name", id: object.id, name: name.value }, `O${object.id} named`) }, "Set name"),
    ),
    el("dl", { class: "facts" },
      el("dt", {}, "votes"), el("dd", {}, votes || "none"),
      el("dt", {}, "describer"), el("dd", {}, object.caption || "no caption"),
      object.other_names.length ? [el("dt", {}, "also called"), el("dd", {}, object.other_names.join(", "))] : null,
      el("dt", {}, "sightings"), el("dd", {}, `${object.observations}, vote weight ${object.weight.toFixed(1)}`),
      el("dt", {}, "size"), el("dd", {}, `${object.size[0].toFixed(2)} × ${object.size[1].toFixed(2)} m, ${object.z_min.toFixed(2)}–${object.z_max.toFixed(2)} m high`),
      el("dt", {}, "voxels"), el("dd", {}, object.voxels),
      object.expected.length ? [el("dt", {}, "may be at"), el("dd", {}, object.expected.map((place, n) => el("div", {}, `${n + 1}. ${reasonOf(place)}`)))] : null,
    ),
    el("div", { class: "row" },
      object.state === "removed" ? el("button", { class: "primary", onclick: () => edit({ op: "restore", ids: [object.id] }, `O${object.id} restored, and checked`) }, "Restore") : null,
      el("button", { onclick: () => edit({ op: "check", id: object.id, checked: !object.checked }, object.checked ? `O${object.id} unchecked` : `O${object.id} checked`) }, object.checked ? "Uncheck" : "Mark checked (C)"),
      el("button", { onclick: () => startMode("merge") }, "Merge with…"),
      el("button", { onclick: () => startMode("split") }, "Split off…"),
      el("button", { class: "danger", onclick: () => deleteSelected() }, "Delete"),
    ),
  );
}

function renderRoom(room) {
  const reasons = suspicion("room", room.id);
  const type = el("input", { list: "room-types", value: room.type });
  const name = el("input", { value: room.name });
  put(
    el("h3", {}, `${titleOf(room)} `, room.checked ? el("span", { class: "badge checked" }, "checked") : null, " ",
      room.drawn ? el("span", { class: "badge" }, "outline from a plan") : null),
    reasons ? el("ul", { class: "reasons" }, reasons.reasons.map((r) => el("li", {}, r))) : null,
    field("Type", type),
    el("div", { class: "row" },
      el("button", { onclick: () => edit({ op: "room_type", room: room.id, type: type.value }, `${room.id} is a ${type.value}`) }, "Set type"),
    ),
    field("Name", name),
    el("div", { class: "row" },
      el("button", { onclick: () => edit({ op: "room_name", room: room.id, name: name.value }, `${room.id} renamed`) }, "Set name"),
    ),
    el("dl", { class: "facts" },
      el("dt", {}, "typed by"), el("dd", {}, room.type_source ? `${room.type_source}, ${room.type_confidence.toFixed(2)}` : "nothing yet"),
    ),
    el("div", { class: "row" },
      el("button", { onclick: () => edit({ op: "room_check", room: room.id, checked: !room.checked }, room.checked ? `${room.id} unchecked` : `${room.id} checked`) }, room.checked ? "Uncheck" : "Mark checked (C)"),
      room.drawn ? el("button", { title: "canopy shapes it by the map's walls again, once it has read the world", onclick: () => edit({ op: "room_walls", room: room.id }, `${room.id} goes back to its walls`) }, "Shape it by the walls") : null,
    ),
  );
}

function renderNewObject() {
  const label = el("input", { list: "labels", placeholder: "wardrobe" });
  const name = el("input", { placeholder: "optional" });
  const low = el("input", { type: "number", step: "0.05", value: "0" });
  const high = el("input", { type: "number", step: "0.05", value: "0.8" });
  put(
    el("h3", {}, "New object"),
    el("p", { class: "muted small" }, "It is saved as an object the operator saw, and canopy keeps its box."),
    field("What it is", label),
    field("Name", name),
    field("Bottom, m above the floor", low),
    field("Top, m above the floor", high),
    el("div", { class: "row" },
      el("button", {
        class: "primary",
        onclick: async () => {
          const box = drawnBox();
          const created = await edit({ op: "add", label: label.value, name: name.value, centre: box.centre, size: box.size, yaw: box.yaw, z_min: Number(low.value), z_max: Number(high.value) }, `added a ${label.value}`);
          if (created && created.length) {
            stopMode();
            select({ kind: "object", id: created[0] });
          }
        },
      }, "Add"),
      el("button", { onclick: () => stopMode() }, "Cancel"),
    ),
  );
  label.focus();
}

function renderSplit() {
  const label = el("input", { list: "labels", placeholder: "chair" });
  const name = el("input", { placeholder: "optional" });
  put(
    el("h3", {}, `Split off part of O${selected.id}`),
    el("p", { class: "muted small" }, "The voxels inside the drawn box become a new object."),
    field("What the part is", label),
    field("Name", name),
    el("div", { class: "row" },
      el("button", {
        class: "primary",
        onclick: async () => {
          const created = await edit({ op: "split", id: selected.id, polygon: drawn.corners, label: label.value, name: name.value }, `split a ${label.value} off O${selected.id}`);
          if (created && created.length) {
            stopMode();
            select({ kind: "object", id: created[0] });
          }
        },
      }, "Split"),
      el("button", { onclick: () => stopMode() }, "Cancel"),
    ),
  );
  label.focus();
}

function renderReview() {
  const list = document.getElementById("review");
  list.replaceChildren(
    ...world.suggestions.map((item) => {
      const thing = item.kind === "object" ? objectById(item.id) : roomById(item.id);
      const title = item.kind === "object" ? `O${item.id} ${thing ? thing.label : ""}` : `${item.id} ${thing ? thing.type : ""}`;
      return el("li", { onclick: () => goTo(item) }, el("strong", {}, title), " — ", item.reasons[0]);
    }),
  );
  document.getElementById("review-count").textContent = world.suggestions.length;
  const phantoms = world.suggestions.filter((s) => s.phantom).length;
  const button = document.getElementById("remove-phantoms");
  button.hidden = !phantoms;
  button.textContent = `Remove the ${phantoms} likely phantoms…`;
}

function renderRemoved() {
  const removed = world.objects.filter((object) => object.state === "removed" && object.removed_by);
  document.getElementById("removed-section").hidden = !removed.length;
  document.getElementById("removed-count").textContent = removed.length;
  document.getElementById("removed").replaceChildren(
    ...removed.map((object) =>
      el("li", { onclick: () => goTo({ kind: "object", id: object.id }) }, el("strong", {}, `O${object.id} ${object.label}`), " — ", object.removed_by),
    ),
  );
}

function removePhantoms() {
  const phantoms = world.suggestions.filter((s) => s.phantom);
  const names = phantoms.map((s) => `O${s.id} ${objectById(s.id).label}`).join(", ");
  const question = `Remove ${phantoms.length} objects that look like no object at all?\n\n${names}\n\nThey stay in the file, listed under Removed, and each can be restored.`;
  if (window.confirm(question)) {
    edit({ op: "remove", ids: phantoms.map((s) => s.id), reason: "removed by hand: a likely phantom" }, `${phantoms.length} likely phantoms removed`);
  }
}

function goTo(item) {
  select({ kind: item.kind, id: item.id });
  const thing = item.kind === "object" ? objectById(item.id) : roomById(item.id);
  if (thing) {
    centreOn(...(item.kind === "object" ? thing.centre : roomCentre(thing)));
  }
  redraw();
}

function show(next) {
  const corner = world && toWorld(0, 0);
  if (next.map.crc !== world?.map.crc) {
    mapImage.src = `/api/map.png?${next.map.crc}`;
  }
  world = next;
  if (corner) {
    // A map that grew counts its pixels from elsewhere: the view stays where it was in metres.
    const [px, py] = toPixel(...corner);
    [view.x, view.y] = [-px * view.scale, -py * view.scale];
  } else {
    fit();
  }
  document.getElementById("path").textContent = world.directory;
  document.getElementById("undo").disabled = !world.can_undo;
  document.getElementById("redo").disabled = !world.can_redo;
  document.getElementById("save").textContent = world.unsaved ? `Save (${world.unsaved})` : "Save";
  document.getElementById("labels").replaceChildren(...world.labels.map((word) => el("option", { value: word })));
  document.getElementById("room-types").replaceChildren(...world.room_types.map((word) => el("option", { value: word })));
  if (selected && !(selected.kind === "object" ? objectById(selected.id) : roomById(selected.id))) {
    selected = null;
  }
  renderPanel();
  renderReview();
  renderRemoved();
  redraw();
}

function select(next) {
  selected = next;
  preview = null;
  renderPanel();
  redraw();
}

function clearSelection() {
  select(null);
}

function startMode(next) {
  if ((next === "merge" || next === "split") && (!selected || selected.kind !== "object")) {
    return say("select an object first", true);
  }
  mode = next;
  drawn = null;
  canvas.classList.toggle("drawing", next === "add" || next === "split");
  const words = {
    add: "Drag a box over the object the models missed.",
    split: `Drag a box over the part of O${selected && selected.id} to split off.`,
    merge: `Click the object to merge into O${selected && selected.id}.`,
  };
  hint.textContent = `${words[next]} Esc cancels.`;
  hint.classList.add("shown");
  renderPanel();
}

function stopMode() {
  mode = null;
  drawn = null;
  canvas.classList.remove("drawing");
  hint.classList.remove("shown");
  renderPanel();
  redraw();
}

function drawnBox() {
  const [a, , c] = drawn.corners;
  const box = { yaw: drawn.yaw, centre: [(a[0] + c[0]) / 2, (a[1] + c[1]) / 2] };
  const [u, v] = local({ ...box, size: [0, 0] }, a[0], a[1]);
  box.size = [Math.abs(2 * u), Math.abs(2 * v)];
  return box;
}

function deleteSelected() {
  if (!selected || selected.kind !== "object") {
    return;
  }
  const object = objectById(selected.id);
  if (object && window.confirm(`Delete O${object.id} (${object.label})?`)) {
    edit({ op: "delete", id: object.id }, `O${object.id} deleted`);
  }
}

function pointer(event) {
  const rect = canvas.getBoundingClientRect();
  return [event.clientX - rect.left, event.clientY - rect.top];
}

canvas.addEventListener("mousedown", (event) => {
  if (!world) {
    return;
  }
  const [sx, sy] = pointer(event);
  const [x, y] = toWorld(sx, sy);
  if (mode === "add" || mode === "split") {
    const frame = mode === "split" ? objectById(selected.id).yaw : wallYaw();
    drag = { kind: "draw", start: [x, y], yaw: frame };
    return;
  }
  const handle = event.button === 0 ? handleAt(sx, sy) : null;
  if (handle && !mode) {
    const object = objectById(selected.id);
    preview = { id: object.id, centre: [...object.centre], size: [...object.size], yaw: object.yaw };
    drag = { kind: handle.kind, index: handle.index, from: [x, y], at: [sx, sy], moved: false, origin: { ...preview, centre: [...preview.centre], size: [...preview.size] } };
    return;
  }
  drag = { kind: "pan", from: [sx, sy], view: { ...view }, moved: false };
});

canvas.addEventListener("mousemove", (event) => {
  if (!drag || !world) {
    return;
  }
  const [sx, sy] = pointer(event);
  const [x, y] = toWorld(sx, sy);
  if (drag.kind === "pan") {
    view.x = drag.view.x + sx - drag.from[0];
    view.y = drag.view.y + sy - drag.from[1];
    drag.moved = drag.moved || Math.hypot(sx - drag.from[0], sy - drag.from[1]) > 3;
  } else if (drag.kind === "draw") {
    const frame = { centre: drag.start, yaw: drag.yaw };
    const [u, v] = local(frame, x, y);
    drawn = { yaw: drag.yaw, corners: [[0, 0], [u, 0], [u, v], [0, v]].map(([a, b]) => fromLocal(frame, a, b)) };
  } else if (drag.kind === "move") {
    drag.moved = drag.moved || Math.hypot(sx - drag.at[0], sy - drag.at[1]) > 3;
    preview.centre = [drag.origin.centre[0] + x - drag.from[0], drag.origin.centre[1] + y - drag.from[1]];
  } else if (drag.kind === "rotate") {
    drag.moved = drag.moved || Math.hypot(sx - drag.at[0], sy - drag.at[1]) > 3;
    preview.yaw = Math.atan2(y - drag.origin.centre[1], x - drag.origin.centre[0]) - Math.PI / 2;
  } else if (drag.kind === "corner") {
    drag.moved = drag.moved || Math.hypot(sx - drag.at[0], sy - drag.at[1]) > 3;
    // The opposite corner stays where it is.
    const signs = [[1, 1], [-1, 1], [-1, -1], [1, -1]][drag.index];
    const fixed = fromLocal(drag.origin, (-signs[0] * drag.origin.size[0]) / 2, (-signs[1] * drag.origin.size[1]) / 2);
    const [u, v] = local({ centre: fixed, yaw: drag.origin.yaw }, x, y);
    preview.size = [Math.max(Math.abs(u), 0.05), Math.max(Math.abs(v), 0.05)];
    preview.centre = fromLocal({ centre: fixed, yaw: drag.origin.yaw }, u / 2, v / 2);
  }
  redraw();
});

window.addEventListener("mouseup", async (event) => {
  if (!drag || !world) {
    return;
  }
  const finished = drag;
  drag = null;
  if (finished.kind === "draw") {
    if (drawn) {
      const box = drawnBox();
      if (box.size[0] < 0.05 || box.size[1] < 0.05) {
        drawn = null;
      }
    }
    renderPanel();
    redraw();
    return;
  }
  if (finished.kind === "move" || finished.kind === "rotate" || finished.kind === "corner") {
    const box = preview;
    // A click on the box is no edit: only a drag pins it.
    if (finished.moved) {
      await edit({ op: "box", id: box.id, centre: box.centre, size: box.size, yaw: box.yaw }, `O${box.id}'s box set by hand`);
    }
    preview = null;
    redraw();
    return;
  }
  if (finished.kind === "pan" && !finished.moved && event.target === canvas) {
    const [x, y] = toWorld(...pointer(event));
    if (mode === "plan") {
      return pointOnMap(x, y);
    }
    if (plan) {
      const name = window.prompt("What is this part of the plan called?");
      return name && name.trim() ? nameOnPlan(name.trim(), [x, y]) : undefined;
    }
    const object = objectAt(x, y);
    if (mode === "merge") {
      if (object && object.id !== selected.id && window.confirm(`Merge O${object.id} (${object.label}) into O${selected.id}?`)) {
        const into = selected.id;
        stopMode();
        await edit({ op: "merge", ids: [into, object.id], into }, `O${object.id} merged into O${into}`);
      }
      return;
    }
    if (object) {
      select({ kind: "object", id: object.id });
    } else {
      const room = roomAt(x, y);
      select(room ? { kind: "room", id: room.id } : null);
    }
  }
  redraw();
});

canvas.addEventListener("wheel", (event) => {
  if (!world) {
    return;
  }
  zoom(view, event);
}, { passive: false });

// Scales what a canvas shows about the pointer.
function zoom(shown, event) {
  event.preventDefault();
  const rect = event.currentTarget.getBoundingClientRect();
  const [sx, sy] = [event.clientX - rect.left, event.clientY - rect.top];
  const scale = Math.min(Math.max(shown.scale * Math.exp(-event.deltaY * 0.0015), 0.05), 40);
  shown.x = sx - ((sx - shown.x) * scale) / shown.scale;
  shown.y = sy - ((sy - shown.y) * scale) / shown.scale;
  shown.scale = scale;
  redraw();
}

planCanvas.addEventListener("wheel", (event) => zoom(planView, event), { passive: false });
planCanvas.addEventListener("pointerdown", (event) => {
  planCanvas.setPointerCapture(event.pointerId);
  planDrag = { from: [event.offsetX, event.offsetY], view: { ...planView }, moved: false };
});
planCanvas.addEventListener("pointermove", (event) => {
  if (planDrag) {
    const [dx, dy] = [event.offsetX - planDrag.from[0], event.offsetY - planDrag.from[1]];
    planDrag.moved = planDrag.moved || Math.hypot(dx, dy) > 3;
    [planView.x, planView.y] = [planDrag.view.x + dx, planDrag.view.y + dy];
    redraw();
  }
});
planCanvas.addEventListener("pointerup", (event) => {
  if (planDrag && !planDrag.moved) {
    pointOnPlan(event.offsetX, event.offsetY);
  }
  planDrag = null;
});

window.addEventListener("keydown", (event) => {
  const typing = ["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName);
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "s") {
    event.preventDefault();
    return save();
  }
  if (typing) {
    if (event.key === "Enter") {
      const button = document.activeElement.closest("label")?.nextElementSibling?.querySelector("button");
      button?.click();
    }
    return;
  }
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "z") {
    event.preventDefault();
    return command(event.shiftKey ? "/api/redo" : "/api/undo", event.shiftKey ? "redone" : "undone");
  }
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "y") {
    event.preventDefault();
    return command("/api/redo", "redone");
  }
  if (event.key === "Escape") {
    return mode === "plan" ? closePlan() : mode ? stopMode() : clearSelection();
  }
  if ((event.key === "Delete" || event.key === "Backspace") && selected) {
    return deleteSelected();
  }
  if (event.key.toLowerCase() === "c" && selected) {
    const thing = selected.kind === "object" ? objectById(selected.id) : roomById(selected.id);
    return selected.kind === "object"
      ? edit({ op: "check", id: thing.id, checked: !thing.checked }, `O${thing.id} ${thing.checked ? "unchecked" : "checked"}`)
      : edit({ op: "room_check", room: thing.id, checked: !thing.checked }, `${thing.id} ${thing.checked ? "unchecked" : "checked"}`);
  }
  if (event.key.toLowerCase() === "n" && world.suggestions.length) {
    const at = world.suggestions.findIndex((s) => selected && s.kind === selected.kind && s.id === selected.id);
    return goTo(world.suggestions[(at + 1) % world.suggestions.length]);
  }
});

document.getElementById("undo").addEventListener("click", () => command("/api/undo", "undone"));
document.getElementById("redo").addEventListener("click", () => command("/api/redo", "redone"));
document.getElementById("add").addEventListener("click", () => startMode("add"));
const planFile = document.getElementById("plan-file");
document.getElementById("load-plan").addEventListener("click", () => planFile.click());
planFile.addEventListener("change", () => {
  if (world && planFile.files.length) {
    loadPlan(planFile.files[0]);
  }
  planFile.value = "";  // So that the same file, drawn again, can be loaded again.
});
document.getElementById("save").addEventListener("click", save);
document.getElementById("remove-phantoms").addEventListener("click", removePhantoms);
document.getElementById("reload").addEventListener("click", () => {
  if (!world.unsaved || window.confirm(`Discard ${world.unsaved} unsaved edits?`)) {
    command("/api/reload", "read the world from disk again");
  }
});
window.addEventListener("resize", redraw);
window.addEventListener("beforeunload", (event) => {
  if (world && world.unsaved) {
    event.preventDefault();
    event.returnValue = "";
  }
});

(async () => {
  try {
    const answer = await call("/api/world");
    mapImage.onload = redraw;
    show(answer);
    const shown = answer.objects.filter((o) => o.shown).length;
    say(`${shown} objects in ${answer.rooms.length} rooms; ${answer.suggestions.length} to review`);
  } catch (error) {
    say(error.message, true);
  }
})();
