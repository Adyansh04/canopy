// A drawn floor plan held against canopy's map: where it lies on it, the rooms it shows, and where
// the two agree. Pure functions over pixel arrays, tested by test_floor_plan.mjs.
//
// Images and grids are arrays of rows from the top. A plan is { width, height, dark }, dark being 1
// where its walls are drawn; a map { width, height, resolution, origin, cells }, as /api/world has
// it, with cells of FLOOR, WALL and UNKNOWN. Metres are in the map frame.

export const FLOOR = 0;
export const WALL = 1;
export const UNKNOWN = 2;

// How far a wall may stand from where it was drawn, m: rooms.drawn_slack in canopy.yaml.
export const SLACK = 0.45;

// What parts two rooms on the plan, as canopy's own segmentation has it (canopy.yaml's rooms).
const MIN_PEAK = 0.8;
const MIN_PERSISTENCE = 0.15;
const MAX_DOORWAY = 1.5;
const MAX_PINCH = 0.7;

// Drawn things smaller than this are letters and symbols, not walls, m.
const LEAST_WALL = 0.7;
// A room without a name is worth showing from this area on, m^2.
const LEAST_ROOM = 1.0;
// What must hold for a room to agree with the map: it knows this share of the room's floor, is
// nowhere open wider than a doorway where the plan has a wall, and has no wall this long across it, m.
const LEAST_KNOWN = 0.5;
const LEAST_ACROSS = 1.0;

const AROUND = [[1, 0], [0, 1], [-1, 0], [0, -1], [1, 1], [-1, 1], [-1, -1], [1, -1]];
const BESIDE = AROUND.slice(0, 4);

/**
 * The turn, scale and shift that bring points of the plan nearest to theirs on the map.
 * @param {{plan: number[], map: number[]}[]} pairs At least two, in pixels and metres.
 * @returns {{a: number, b: number, x: number, y: number}} See toMap().
 */
export function alignment(pairs) {
  const mean = (values) => values.reduce((sum, v) => sum + v, 0) / values.length;
  const [u, v] = [0, 1].map((axis) => mean(pairs.map((pair) => pair.plan[axis])));
  const [x, y] = [0, 1].map((axis) => mean(pairs.map((pair) => pair.map[axis])));
  let [a, b, spread] = [0, 0, 0];
  for (const { plan, map } of pairs) {
    const [p, q, dx, dy] = [plan[0] - u, v - plan[1], map[0] - x, map[1] - y];
    a += dx * p + dy * q;
    b += dy * p - dx * q;
    spread += p * p + q * q;
  }
  if (!(spread > 0) || !(Math.hypot(a, b) > 0)) {
    throw new Error("these points lie on one another: pick corners far apart");
  }
  [a, b] = [a / spread, b / spread];
  return { a, b, x: x - a * u - b * v, y: y - b * u + a * v };
}

/** Where a point of the plan, in pixels, lies on the map, in metres. */
export function toMap(fit, u, v) {
  return [fit.a * u + fit.b * v + fit.x, fit.b * u - fit.a * v + fit.y];
}

/** Where a point of the map, in metres, lies on the plan, in pixels. */
export function toPlan(fit, x, y) {
  const square = fit.a * fit.a + fit.b * fit.b;
  const [dx, dy] = [x - fit.x, y - fit.y];
  return [(fit.a * dx + fit.b * dy) / square, (fit.b * dx - fit.a * dy) / square];
}

/** Each cell's distance to the nearest one for which @p solid holds, in cells. */
function distances(width, height, solid) {
  const away = new Float32Array(width * height);
  for (let i = 0; i < away.length; i++) {
    away[i] = solid(i) ? 0 : Infinity;
  }
  const relax = (i, x, y, steps) => {
    for (const [dx, dy, length] of steps) {
      if (x + dx >= 0 && x + dx < width && y + dy >= 0 && y + dy < height) {
        away[i] = Math.min(away[i], away[i + dy * width + dx] + length);
      }
    }
  };
  const before = [[-1, 0, 1], [0, -1, 1], [-1, -1, Math.SQRT2], [1, -1, Math.SQRT2]];
  const after = before.map(([dx, dy, length]) => [-dx, -dy, length]);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      relax(y * width + x, x, y, before);
    }
  }
  for (let y = height - 1; y >= 0; y--) {
    for (let x = width - 1; x >= 0; x--) {
      relax(y * width + x, x, y, after);
    }
  }
  return away;
}

/** The connected pieces of the cells for which @p member holds: arrays of indices. */
function pieces(width, height, member) {
  const seen = new Uint8Array(width * height);
  const out = [];
  for (let start = 0; start < seen.length; start++) {
    if (seen[start] || !member(start)) {
      continue;
    }
    const piece = [start];
    seen[start] = 1;
    for (const at of piece) {
      const [x, y] = [at % width, Math.floor(at / width)];
      for (const [dx, dy] of AROUND) {
        const next = at + dy * width + dx;
        if (x + dx >= 0 && x + dx < width && y + dy >= 0 && y + dy < height && !seen[next] && member(next)) {
          seen[next] = 1;
          piece.push(next);
        }
      }
    }
    out.push(piece);
  }
  return out;
}

/** The longer side of the box round cells, in cells. */
function extent(piece, width) {
  let [left, right, top, bottom] = [Infinity, -Infinity, Infinity, -Infinity];
  for (const at of piece) {
    const [x, y] = [at % width, Math.floor(at / width)];
    [left, right] = [Math.min(left, x), Math.max(right, x)];
    [top, bottom] = [Math.min(top, y), Math.max(bottom, y)];
  }
  return Math.max(right - left, bottom - top) + 1;
}

/** The plan without its letters and symbols, given the metres a pixel stands for. */
function wallsOf(plan, scale) {
  const dark = new Uint8Array(plan.dark.length);
  for (const piece of pieces(plan.width, plan.height, (i) => plan.dark[i])) {
    if (extent(piece, plan.width) * scale >= LEAST_WALL) {
      piece.forEach((at) => (dark[at] = 1));
    }
  }
  return { ...plan, dark };
}

/** Moves a plan placed by hand onto the walls of the map, as far as they fit together. */
function refined(fit, plan, map, toWall) {
  const drawn = [];
  plan.dark.forEach((dark, at) => dark && drawn.push(at));
  const step = Math.max(1, Math.floor(drawn.length / 4000));
  const points = drawn.filter((_, i) => i % step === 0).map((at) => [(at % plan.width) + 0.5, Math.floor(at / plan.width) + 0.5]);
  if (!points.length) {
    return fit;
  }
  const middle = [0, 1].map((axis) => points.reduce((sum, p) => sum + p[axis], 0) / points.length);
  const reach = Math.max(...points.map((p) => Math.hypot(p[0] - middle[0], p[1] - middle[1])));
  const [mx, my] = toMap(fit, ...middle);
  const moved = ([dx, dy, turn, grow]) => {
    const [c, s] = [(1 + grow) * Math.cos(turn), (1 + grow) * Math.sin(turn)];
    const [a, b] = [c * fit.a - s * fit.b, s * fit.a + c * fit.b];
    return { a, b, x: mx + dx - a * middle[0] - b * middle[1], y: my + dy - b * middle[0] + a * middle[1] };
  };
  // Squared, so that no wall ends up far off for the sake of the others; beyond half a metre it is
  // another wall, or none, and no longer pulls.
  const far = (0.5 / map.resolution) ** 2;
  const cost = (change) => {
    const next = moved(change);
    let sum = 0;
    for (const [u, v] of points) {
      const at = cellAt(map, ...toMap(next, u, v));
      sum += at < 0 ? far : Math.min(toWall[at] ** 2, far);
    }
    return sum;
  };
  const radius = Math.max(reach * Math.hypot(fit.a, fit.b), 1);
  let best = [0, 0, 0, 0];
  let least = cost(best);
  for (let stride = 0.2; stride > 0.005; stride /= 2) {
    for (let better = true; better;) {
      better = false;
      for (const [axis, size] of [stride, stride, stride / radius, stride / radius].entries()) {
        for (const sign of [1, -1]) {
          const next = [...best];
          next[axis] += sign * size;
          const now = cost(next);
          if (now < least) {
            [best, least, better] = [next, now, true];
          }
        }
      }
    }
  }
  return moved(best);
}

function cellAt(map, x, y) {
  const column = Math.floor((x - map.origin[0]) / map.resolution);
  const row = map.height - 1 - Math.floor((y - map.origin[1]) / map.resolution);
  return column >= 0 && column < map.width && row >= 0 && row < map.height ? row * map.width + column : -1;
}

function centreOf(map, at) {
  const [column, row] = [at % map.width, Math.floor(at / map.width)];
  return [map.origin[0] + (column + 0.5) * map.resolution, map.origin[1] + (map.height - row - 0.5) * map.resolution];
}

/** The plan on the map's grid: FLOOR and WALL, and UNKNOWN beyond its edges. */
function onGrid(plan, fit, map) {
  const cells = new Uint8Array(map.width * map.height);
  // Close enough together that no line of one pixel slips between them.
  const samples = Math.ceil(map.resolution / Math.hypot(fit.a, fit.b)) + 1;
  const offsets = Array.from({ length: samples }, (_, i) => ((i + 0.5) / samples - 0.5) * map.resolution);
  for (let at = 0; at < cells.length; at++) {
    const [x, y] = centreOf(map, at);
    const inside = ([u, v]) => u >= 0 && v >= 0 && u < plan.width && v < plan.height;
    if (!inside(toPlan(fit, x, y))) {
      cells[at] = UNKNOWN;
      continue;
    }
    for (let i = 0; i < samples * samples && !cells[at]; i++) {
      const point = toPlan(fit, x + offsets[i % samples], y + offsets[Math.floor(i / samples)]);
      if (inside(point) && plan.dark[Math.floor(point[1]) * plan.width + Math.floor(point[0])]) {
        cells[at] = WALL;
      }
    }
  }
  return cells;
}

/**
 * The rooms of a plan on the map's grid: floor between doorways, as canopy parts a map, and floor
 * that several names stand in parted halfway between them.
 */
function roomsOf(cells, map, names) {
  const { width, height } = map;
  const away = distances(width, height, (i) => cells[i] !== FLOOR);
  const floor = [];
  cells.forEach((cell, at) => cell === FLOOR && floor.push(at));
  floor.sort((one, other) => away[other] - away[one]);

  // Each cell belongs to the peak of clearance it climbs to; where two peaks' floors first meet
  // is the widest way between them.
  const basin = new Int32Array(cells.length).fill(-1);
  const peaks = [];
  const ways = new Map();
  for (const at of floor) {
    const [x, y] = [at % width, Math.floor(at / width)];
    let uphill = -1;
    const near = [];
    for (const [dx, dy] of AROUND) {
      const next = at + dy * width + dx;
      if (x + dx >= 0 && x + dx < width && y + dy >= 0 && y + dy < height && basin[next] >= 0) {
        near.push(basin[next]);
        if (uphill < 0 || away[next] > away[uphill]) {
          uphill = next;
        }
      }
    }
    if (uphill < 0) {
      basin[at] = peaks.length;
      peaks.push({ height: away[at] * map.resolution, into: peaks.length, names: [] });
      continue;
    }
    basin[at] = basin[uphill];
    for (const other of near) {
      if (other !== basin[at]) {
        widen(ways, other, basin[at], away[at] * map.resolution);
      }
    }
  }

  const unplaced = [];
  for (const name of names) {
    const at = nearestFloor(cells, map, name.at);
    at < 0 ? unplaced.push(name.name) : peaks[basin[at]].names.push({ ...name, cell: at });
  }
  joinPeaks(peaks, ways);
  const root = (peak) => {
    while (peaks[peak].into !== peak) {
      peak = peaks[peak].into;
    }
    return peak;
  };

  const groups = new Map();
  for (const at of floor) {
    const peak = root(basin[at]);
    groups.has(peak) ? groups.get(peak).push(at) : groups.set(peak, [at]);
  }
  const rooms = [];
  for (const [peak, members] of groups) {
    const called = peaks[peak].names;
    if (called.length > 1) {
      rooms.push(...halfway(members, called, map));
    } else if (called.length || !atTheEdge(members, cells, map)) {
      rooms.push({ name: called.length ? called[0].name : "", cells: members });
    }
  }
  const least = LEAST_ROOM / map.resolution ** 2;
  return { rooms: rooms.filter((room) => room.name || room.cells.length >= least), unplaced, away };
}

/** Notes a way between two peaks, by its clearance, unless a wider one is known. */
function widen(ways, one, other, clearance) {
  const pair = `${Math.min(one, other)},${Math.max(one, other)}`;
  if (!(ways.get(pair)?.clearance >= clearance)) {
    ways.set(pair, { between: [one, other], clearance });
  }
}

/**
 * Joins the peaks no doorway parts, the least distinct first, so that a corridor becomes one before
 * it is held against the room it opens into. Two that hold a name each stay apart.
 */
function joinPeaks(peaks, ways) {
  for (;;) {
    let next = null;
    for (const { between, clearance } of ways.values()) {
      const [younger, elder] = [...between].sort((one, other) => peaks[one].height - peaks[other].height);
      const { height: top, names } = peaks[younger];
      const doorway = 2 * clearance <= MAX_DOORWAY || clearance <= MAX_PINCH * top;
      const apart = names.length
        ? peaks[elder].names.length || (doorway && top - clearance >= MIN_PERSISTENCE)
        : doorway && top - clearance >= MIN_PERSISTENCE && top >= MIN_PEAK;
      if (!apart && (!next || top - clearance < next.rise)) {
        next = { younger, elder, rise: top - clearance };
      }
    }
    if (!next) {
      return;
    }
    const { younger, elder } = next;
    peaks[younger].into = elder;
    peaks[elder].names.push(...peaks[younger].names);
    for (const [pair, { between, clearance }] of [...ways]) {
      if (between.includes(younger)) {
        ways.delete(pair);
        const other = between[0] === younger ? between[1] : between[0];
        if (other !== elder) {
          widen(ways, other, elder, clearance);
        }
      }
    }
  }
}

/** The floor of the plan nearest a place, within half a metre: a name can stand on a line; or -1. */
function nearestFloor(cells, map, [x, y]) {
  const reach = Math.ceil(0.5 / map.resolution);
  let best = -1;
  let least = Infinity;
  for (let dy = -reach; dy <= reach; dy++) {
    for (let dx = -reach; dx <= reach; dx++) {
      const at = cellAt(map, x + dx * map.resolution, y + dy * map.resolution);
      if (at >= 0 && cells[at] === FLOOR && Math.hypot(dx, dy) < least) {
        [best, least] = [at, Math.hypot(dx, dy)];
      }
    }
  }
  return best;
}

/** Whether floor reaches the edge of the plan or of the map: it is the outside, not a room. */
function atTheEdge(members, cells, map) {
  return members.some((at) => {
    const [x, y] = [at % map.width, Math.floor(at / map.width)];
    return BESIDE.some(([dx, dy]) => {
      const outside = x + dx < 0 || x + dx >= map.width || y + dy < 0 || y + dy >= map.height;
      return outside || cells[at + dy * map.width + dx] === UNKNOWN;
    });
  });
}

/** Parts floor among the names that stand in it, each cell to the name it is the least walk from. */
function halfway(members, called, map) {
  const left = new Set(members);
  const rooms = called.map((name) => ({ name: name.name, cells: [] }));
  const queue = called.map((name, room) => [name.cell, room]);
  for (const [at, room] of queue) {
    if (!left.delete(at)) {
      continue;
    }
    rooms[room].cells.push(at);
    const x = at % map.width;
    for (const [dx, dy] of BESIDE) {
      const next = at + dy * map.width + dx;
      if (x + dx >= 0 && x + dx < map.width && left.has(next)) {
        queue.push([next, room]);
      }
    }
  }
  return rooms.filter((room) => room.cells.length);
}

/**
 * The corners of a room's edge, counter-clockwise, in metres. A room's outline is one line: where
 * one of @p others stands inside the room, it goes in to that one's walls, round them and back.
 */
function outlineOf(members, map, others) {
  const cells = [...members].sort((one, other) => one - other);
  const inside = new Set(cells);
  const { width } = map;
  const has = (x, y) => x >= 0 && x < width && inside.has(y * width + x);
  const passed = new Set(); // The cells along whose upper edge a loop has gone.
  const loops = [];
  for (const start of cells) {
    let [x, y] = [start % width, Math.floor(start / width)];
    if (passed.has(start) || has(x, y - 1)) {
      continue;
    }
    // Along the cells' edges with the room on the right, from the top left corner of this one.
    let [dx, dy] = [1, 0];
    const corners = [[x, y]];
    for (;;) {
      // The two cells ahead: (dy, -dx) points left of the way.
      const ahead = (side) => has(x + (dx - 1 + side * dy) / 2, y + (dy - 1 - side * dx) / 2);
      if (ahead(1)) {
        corners.push([x, y]);
        [dx, dy] = [dy, -dx];
      } else if (!ahead(-1)) {
        corners.push([x, y]);
        [dx, dy] = [-dy, dx];
      }
      if (dx > 0) {
        if (passed.has(y * width + x)) {
          break;
        }
        passed.add(y * width + x);
      }
      [x, y] = [x + dx, y + dy];
    }
    const metres = corners.map(([cx, cy]) => [map.origin[0] + cx * map.resolution, map.origin[1] + (map.height - cy) * map.resolution]);
    loops.push(simplified(metres, 1.6 * map.resolution).slice(1).reverse());
  }
  const [edge, ...holes] = loops;
  return holes.filter((hole) => others.some((at) => inPolygon(hole, ...at))).reduce(joined, edge);
}

/** An outline that goes in to a hole from its nearest corner, round the hole and back. */
function joined(outline, hole) {
  let [from, to, least] = [0, 0, Infinity];
  outline.forEach(([x, y], i) => hole.forEach(([hx, hy], j) => {
    if (Math.hypot(hx - x, hy - y) < least) {
      [from, to, least] = [i, j, Math.hypot(hx - x, hy - y)];
    }
  }));
  return [...outline.slice(0, from + 1), ...hole.slice(to), ...hole.slice(0, to + 1), ...outline.slice(from)];
}

/** Whether (x, y) lies inside a polygon. */
export function inPolygon(polygon, x, y) {
  let hit = false;
  for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i++) {
    const [xi, yi] = polygon[i];
    const [xj, yj] = polygon[j];
    if ((yi > y) !== (yj > y) && x < xi + ((y - yi) * (xj - xi)) / (yj - yi)) {
      hit = !hit;
    }
  }
  return hit;
}

/** A closed line, its first point repeated at the end, with fewer corners, each @p tolerance off at most. */
function simplified(line, tolerance) {
  const kept = new Uint8Array(line.length);
  let far = 0;
  line.forEach((point, i) => {
    if (Math.hypot(point[0] - line[0][0], point[1] - line[0][1]) > Math.hypot(line[far][0] - line[0][0], line[far][1] - line[0][1])) {
      far = i;
    }
  });
  kept[0] = kept[far] = kept[line.length - 1] = 1;
  const spans = [[0, far], [far, line.length - 1]];
  for (const [from, to] of spans) {
    const [[ax, ay], [bx, by]] = [line[from], line[to]];
    const length = Math.hypot(bx - ax, by - ay);
    let [worst, most] = [-1, tolerance];
    for (let i = from + 1; i < to; i++) {
      const [px, py] = [line[i][0] - ax, line[i][1] - ay];
      const off = length > 0 ? Math.abs(px * (by - ay) - py * (bx - ax)) / length : Math.hypot(px, py);
      if (off > most) {
        [worst, most] = [i, off];
      }
    }
    if (worst >= 0) {
      kept[worst] = 1;
      spans.push([from, worst], [worst, to]);
    }
  }
  return line.filter((_, i) => kept[i]);
}

/** What the map says of a room of the plan, and where the two differ. */
function judge(room, plan, map, toWall, across) {
  const { width, resolution } = map;
  const known = room.cells.filter((at) => map.cells[at] !== UNKNOWN).length / room.cells.length;
  const walls = new Set();
  for (const at of room.cells) {
    for (const [dx, dy] of BESIDE) {
      const next = at + dy * width + dx;
      if (plan[next] === WALL) {
        walls.add(next);
      }
    }
  }
  const missing = new Set([...walls].filter((at) => toWall[at] * resolution > SLACK && map.cells[at] === FLOOR));
  const gaps = pieces(width, map.height, (at) => missing.has(at)).map((piece) => extent(piece, width) * resolution);
  const inside = new Set(room.cells);
  const crossing = across.filter((piece) => piece.filter((at) => inside.has(at)).length * 2 > piece.length);
  const reasons = [];
  if (known < LEAST_KNOWN) {
    reasons.push(`the map knows only ${Math.round(100 * known)} % of its floor`);
  }
  for (const gap of gaps.filter((length) => length > MAX_DOORWAY)) {
    reasons.push(`the map is open where the plan has a wall, for ${gap.toFixed(1)} m`);
  }
  for (const piece of crossing) {
    reasons.push(`the map has a wall across it, ${(extent(piece, width) * resolution).toFixed(1)} m long`);
  }
  return {
    reasons,
    agrees: !reasons.length,
    missing: [...missing].map((at) => centreOf(map, at)),
    across: crossing.flat().map((at) => centreOf(map, at)),
  };
}

/** Which of canopy's rooms each cell lies in, from 1; 0 outside them all. */
function roomNumbers(rooms, map) {
  const numbers = new Int32Array(map.width * map.height);
  rooms.forEach(({ outline }, index) => {
    for (let row = 0; row < map.height; row++) {
      const y = centreOf(map, row * map.width)[1];
      const crossings = [];
      outline.forEach(([x0, y0], i) => {
        const [x1, y1] = outline[(i + 1) % outline.length];
        if (y0 > y !== y1 > y) {
          crossings.push(x0 + ((y - y0) * (x1 - x0)) / (y1 - y0));
        }
      });
      crossings.sort((one, other) => one - other);
      for (let i = 0; i + 1 < crossings.length; i += 2) {
        const [from, to] = [crossings[i], crossings[i + 1]].map((x) => Math.ceil((x - map.origin[0]) / map.resolution - 0.5));
        numbers.fill(index + 1, row * map.width + Math.max(from, 0), row * map.width + Math.min(Math.max(to, 0), map.width));
      }
    }
  });
  return numbers;
}

/** Which of canopy's rooms open onto each other wider than a doorway: "one,other", from 1. */
function openRooms(numbers, map) {
  const touching = new Map();
  for (let at = 0; at < numbers.length; at++) {
    const [x, y] = [at % map.width, Math.floor(at / map.width)];
    for (const [dx, dy] of numbers[at] ? BESIDE.slice(0, 2) : []) {
      // Their outlines leave a cell or two between them.
      for (let step = 1; step <= 3 && x + step * dx < map.width && y + step * dy < map.height; step++) {
        const next = at + step * (dy * map.width + dx);
        if (map.cells[next] !== FLOOR || numbers[next] === numbers[at]) {
          break;
        }
        if (numbers[next]) {
          const pair = `${Math.min(numbers[at], numbers[next])},${Math.max(numbers[at], numbers[next])}`;
          touching.set(pair, (touching.get(pair) || 0) + 1);
          break;
        }
      }
    }
  }
  return new Set([...touching.keys()].filter((pair) => touching.get(pair) * map.resolution > MAX_DOORWAY));
}

/**
 * The walls of the map that run through the plan's rooms: what stands between two of canopy's rooms
 * that do not open onto each other. Canopy knows walls by their height: furniture stands in a room.
 */
function wallsAcross(cells, map, away, rooms) {
  const numbers = roomNumbers(rooms, map);
  const open = openRooms(numbers, map);
  const reach = Math.ceil(SLACK / map.resolution);
  const parts = (at) => {
    if (map.cells[at] !== WALL || numbers[at] || cells[at] !== FLOOR || away[at] * map.resolution <= SLACK) {
      return false;
    }
    const [x, y] = [at % map.width, Math.floor(at / map.width)];
    return BESIDE.slice(0, 2).some(([dx, dy]) => {
      const [low, high] = [-reach, reach].map((step) => {
        const [px, py] = [x + step * dx, y + step * dy];
        return px >= 0 && px < map.width && py >= 0 && py < map.height ? numbers[py * map.width + px] : 0;
      });
      return low && high && low !== high && !open.has(`${Math.min(low, high)},${Math.max(low, high)}`);
    });
  };
  return pieces(map.width, map.height, parts).filter((piece) => extent(piece, map.width) * map.resolution >= LEAST_ACROSS);
}

// The type a room's name says it is of, by the types' own names and other `words` for them: "bedroom 2"
// is a bedroom, "corridor" a hallway. Of several in one name the longest says most; undefined for none.
export function typeIn(name, types, words) {
  const said = ` ${name.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, " ")} `;
  const known = [...types.map((type) => [type, type]), ...Object.entries(words)];
  const [found] = known.filter(([word]) => said.includes(` ${word} `)).sort(([one], [other]) => other.length - one.length);
  return found?.[1];
}

/**
 * Places a plan on the map and reads its rooms off it.
 * @param {{width: number, height: number, dark: Uint8Array}} plan
 * @param {{plan: number[], map: number[]}[]} pairs The same points on both, in pixels and metres.
 * @param {{name: string, at: number[]}[]} names What is written where on the plan, in pixels.
 * @param {object} map The map, see the top of this file.
 * @param {{outline: number[][]}[]} known The rooms canopy has.
 * @returns {{fit: object, rooms: object[], unplaced: string[]}} Where the plan lies (toMap()); its
 *   rooms with name, outline, the middle of its widest place, area, whether the map agrees, the
 *   reasons where not, and the places that differ; and the names that stand in no room.
 */
export function readPlan(plan, pairs, names, map, known) {
  const byHand = alignment(pairs);
  const walls = wallsOf(plan, Math.hypot(byHand.a, byHand.b));
  const toWall = distances(map.width, map.height, (i) => map.cells[i] === WALL);
  const fit = refined(byHand, walls, map, toWall);
  const cells = onGrid(walls, fit, map);
  const placed = names.map((name) => ({ name: name.name, at: toMap(fit, ...name.at) }));
  const { rooms, unplaced, away } = roomsOf(cells, map, placed);
  const across = wallsAcross(cells, map, away, known);
  const besides = (room) => rooms.filter((other) => other.name && other !== room).map((other) => centreOf(map, other.cells[0]));
  return {
    fit,
    unplaced,
    rooms: rooms.map((room) => ({
      name: room.name,
      middle: centreOf(map, room.cells.reduce((best, at) => (away[at] > away[best] ? at : best))),
      outline: outlineOf(room.cells, map, besides(room)),
      area: room.cells.length * map.resolution ** 2,
      ...judge(room, cells, map, toWall, across),
    })),
  };
}
