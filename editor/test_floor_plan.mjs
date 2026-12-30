// A drawn floor plan against a map of the building it is of: where it is placed, the rooms read off
// it, and what of them the map does not bear out.
//
//     node --test editor/test_floor_plan.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { FLOOR, SLACK, UNKNOWN, WALL, alignment, inPolygon, readPlan, toMap, toPlan, typeIn } from "./static/floor_plan.js";

const PIXELS = 40; // A metre of the drawing.
const EDGE = 0.6; // Paper round the building, m.

// A flat of 9 x 6 m: a living room, and a bedroom and a bathroom behind doors. Walls are lines of
// [x0, y0, x1, y1]; `off` is how far the wall behind the living room stands from its place.
function flat(off = 0) {
  const wall = 5 + off;
  return [
    [0, 0, 9, 0], [9, 0, 9, 6], [9, 6, 0, 6], [0, 6, 0, 0],
    [wall, 0, wall, 1], [wall, 1.9, wall, 4.4], [wall, 5.3, wall, 6], [wall, 3.5, 9, 3.5],
  ];
}

const NAMES = [["living room", 2.5, 3], ["bedroom", 7, 1.7], ["bathroom", 7, 4.8]];

// The walls drawn as an image, 0.12 m thick, with the names where they stand on it.
function drawing(walls, names = NAMES) {
  const [width, height] = [(9 + 2 * EDGE) * PIXELS, (6 + 2 * EDGE) * PIXELS].map(Math.round);
  const plan = { width, height, dark: new Uint8Array(width * height) };
  const at = (x, y) => [(x + EDGE) * PIXELS, (6 + EDGE - y) * PIXELS];
  stamp(walls, 0.06, (x, y) => {
    const [u, v] = at(x, y).map(Math.floor);
    plan.dark[v * width + u] = 1;
  });
  return { plan, at, names: names.map(([name, x, y]) => ({ name, at: at(x, y) })) };
}

function stamp(walls, half, mark) {
  for (const [x0, y0, x1, y1] of walls) {
    const length = Math.hypot(x1 - x0, y1 - y0);
    const [ux, uy] = [(x1 - x0) / length, (y1 - y0) / length];
    for (let along = -half; along <= length + half; along += 0.01) {
      for (let across = -half; across <= half; across += 0.01) {
        mark(x0 + along * ux - across * uy, y0 + along * uy + across * ux);
      }
    }
  }
}

// What canopy maps of those walls at 5 cm a cell, from (-1, -1), and unknown outside the building.
function mapped(walls) {
  const map = { width: 220, height: 160, resolution: 0.05, origin: [-1, -1], cells: new Uint8Array(220 * 160).fill(UNKNOWN) };
  const cell = (x, y) => (map.height - 1 - Math.floor((y + 1) / 0.05)) * map.width + Math.floor((x + 1) / 0.05);
  for (let x = 0.025; x < 9; x += 0.05) {
    for (let y = 0.025; y < 6; y += 0.05) {
      map.cells[cell(x, y)] = FLOOR;
    }
  }
  const put = (lines) => stamp(lines, 0.06, (x, y) => (map.cells[cell(x, y)] = WALL));
  put(walls);
  return { map, put, cell };
}

const box = (x0, y0, x1, y1) => ({ outline: [[x0, y0], [x1, y0], [x1, y1], [x0, y1]] });
const ROOMS = [box(0.1, 0.1, 4.9, 5.9), box(5.1, 0.1, 8.9, 3.4), box(5.1, 3.6, 8.9, 5.9)];

// The clicks: three corners of the building, each some way off.
function clicks(at, off = 0) {
  return [[0, 0, 1, 1], [9, 0, -1, 1], [0, 6, 1, -1]].map(([x, y, dx, dy]) => ({ plan: at(x, y), map: [x + off * dx, y - off * dy] }));
}

const named = (result, name) => result.rooms.find((room) => room.name === name);
const area = (outline) => Math.abs(outline.reduce((sum, [x, y], i) => {
  const [nx, ny] = outline[(i + 1) % outline.length];
  return sum + (x * ny - nx * y) / 2;
}, 0));

test("places a turned plan of another scale by its points", () => {
  const fit = { a: 0.02 * Math.cos(0.5), b: 0.02 * Math.sin(0.5), x: 3, y: -2 };
  const found = alignment([[0, 0], [400, 10], [30, 300]].map((plan) => ({ plan, map: toMap(fit, ...plan) })));
  Object.keys(fit).forEach((key) => assert.ok(Math.abs(found[key] - fit[key]) < 1e-9, key));
  const [u, v] = toPlan(found, ...toMap(found, 123, 45));
  assert.ok(Math.hypot(u - 123, v - 45) < 1e-6);
  assert.throws(() => alignment([{ plan: [1, 1], map: [0, 0] }, { plan: [1, 1], map: [2, 0] }]), /far apart/);
});

test("reads each room between its doors, and moves careless clicks onto the walls", () => {
  const { plan, at, names } = drawing(flat());
  const { map } = mapped(flat());
  const result = readPlan(plan, clicks(at, 0.3), names, map, ROOMS);
  assert.deepEqual(result.rooms.map((room) => room.name).sort(), ["bathroom", "bedroom", "living room"]);
  assert.ok(result.rooms.every((room) => room.agrees && !room.missing.length), JSON.stringify(result.rooms.map((room) => room.reasons)));
  const [x, y] = toMap(result.fit, ...at(9, 6));
  assert.ok(Math.hypot(x - 9, y - 6) < 0.06, `${x} ${y}`);
  const { outline, middle } = named(result, "bedroom");
  assert.ok(Math.abs(area(outline) - 3.88 * 3.38) < 0.6, area(outline));
  assert.ok(outline.length <= 8);
  assert.ok(middle[0] > 5 && middle[1] < 3.5);
});

test("agrees with a wall that stands near where it was drawn", () => {
  const { plan, at, names } = drawing(flat(-0.3));
  const { map } = mapped(flat());
  const result = readPlan(plan, clicks(at), names, map, ROOMS);
  assert.ok(result.rooms.every((room) => room.agrees));
});

test("marks a room the map has a wall across, and one it is open into", () => {
  const { map } = mapped(flat());
  const joined = drawing(flat().slice(0, 7), [["living room", 2.5, 3], ["studio", 7, 3]]);
  const studio = named(readPlan(joined.plan, clicks(joined.at), joined.names, map, ROOMS), "studio");
  assert.match(studio.reasons.join(), /has a wall across it, 2\.\d m long/);
  assert.ok(!studio.agrees && studio.across.length > 50);

  const parted = drawing([...flat(), [0, 3, 5, 3]], [["living room", 2.5, 1.5], ["kitchen", 2.5, 4.5], ...NAMES.slice(1)]);
  const result = readPlan(parted.plan, clicks(parted.at), parted.names, map, ROOMS);
  assert.match(named(result, "kitchen").reasons.join(), /is open where the plan has a wall/);
  assert.ok(named(result, "kitchen").missing.every(([, y]) => Math.abs(y - 3) < 0.2));
  assert.ok(named(result, "bedroom").agrees);
});

test("takes no furniture for a wall", () => {
  const { plan, at, names } = drawing(flat());
  const { map, put } = mapped(flat());
  put([[1, 2, 4, 2], [6, 0.6, 6, 2.6]]); // A counter's front, and a wardrobe's.
  // canopy parted the living room by what stands in it, along the counter: no wall is there either.
  const rooms = [box(0.1, 0.1, 4.9, 2), box(0.1, 2.05, 4.9, 5.9), ...ROOMS.slice(1)];
  assert.ok(readPlan(plan, clicks(at), names, map, rooms).rooms.every((room) => room.agrees));
});

test("does not take a room the map has not seen", () => {
  const { plan, at, names } = drawing(flat());
  const { map, cell } = mapped(flat());
  for (let x = 6; x < 9; x += 0.05) {
    for (let y = 0; y < 3.4; y += 0.05) {
      map.cells[cell(x, y)] = UNKNOWN;
    }
  }
  const room = named(readPlan(plan, clicks(at), names, map, ROOMS), "bedroom");
  assert.match(room.reasons.join(), /knows only \d+ % of its floor/);
});

test("parts an open room between the names in it, and shows one without a name", () => {
  const { plan, at, names } = drawing(flat(), [["kitchen", 1.2, 3], ["lounge", 3.8, 3], ["bedroom", 7, 1.7]]);
  const { map } = mapped(flat());
  const result = readPlan(plan, clicks(at), names, map, ROOMS);
  const kitchen = named(result, "kitchen");
  assert.ok(Math.abs(kitchen.area - 2.44 * 5.88) < 1, kitchen.area);
  assert.ok(kitchen.outline.every(([x]) => x < 2.7));
  assert.equal(result.rooms.length, 4); // The bathroom has none, and outside is no room.
  assert.ok(Math.abs(named(result, "").area - 3.88 * 2.38) < 0.6);
});

test("leaves a named room inside a corridor out of the corridor", () => {
  // A corridor 2 m wide all round a store of 5 x 2 m, whose door is in its lower wall.
  const walls = [
    ...flat().slice(0, 4),
    [2, 2, 4, 2], [4.9, 2, 7, 2], [7, 2, 7, 4], [7, 4, 2, 4], [2, 4, 2, 2],
  ];
  const { map } = mapped(walls);
  const read = (names) => {
    const { plan, at, names: placed } = drawing(walls, names);
    return readPlan(plan, clicks(at), placed, map, []);
  };
  const result = read([["corridor", 1.5, 1], ["store", 4.5, 3]]);
  const [corridor, store] = ["corridor", "store"].map((name) => named(result, name).outline);
  assert.ok(!inPolygon(corridor, 4.5, 3) && inPolygon(corridor, 1, 5) && inPolygon(corridor, 8, 1));
  assert.ok(inPolygon(store, 4.5, 3) && !inPolygon(store, 1, 5));
  assert.ok(Math.abs(area(corridor) - (8.88 * 5.88 - 5.12 * 2.12)) < 1.2, area(corridor));
  // What has no name may be a table: it stays part of the room round it.
  assert.ok(inPolygon(named(read([["corridor", 1.5, 1]]), "corridor").outline, 4.5, 3));
});

test("passes over letters on the plan, and says which name stands in no room", () => {
  const letters = [[2, 3, 2.3, 3], [2.5, 3, 2.5, 3.3], [7, 1.5, 7.2, 1.7]];
  const { plan, at, names } = drawing([...flat(), ...letters], [...NAMES, ["garden", 20, 3]]);
  const { map } = mapped(flat());
  const result = readPlan(plan, clicks(at), names, map, ROOMS);
  assert.deepEqual(result.unplaced, ["garden"]);
  assert.ok(Math.abs(named(result, "living room").area - 4.88 * 5.88) < 1);
});

test("allows a wall as far from its line as canopy does", () => {
  const config = readFileSync(new URL("../canopy/config/canopy.yaml", import.meta.url), "utf8");
  assert.equal(SLACK, Number(/drawn_slack: ([\d.]+)/.exec(config)[1]));
});

test("a room's name says its type, in the plan's own words", () => {
  const types = ["bathroom", "bedroom", "dining room", "hallway", "living room", "office"];
  const words = { corridor: "hallway", hall: "hallway", study: "office", wc: "bathroom" };
  const typed = { "Bedroom 2": "bedroom", "Entrance hall": "hallway", "corridor": "hallway", "WC (guests)": "bathroom", "living-room": "living room", "Study alcove": "office" };
  for (const [name, type] of Object.entries(typed)) {
    assert.equal(typeIn(name, types, words), type, name);
  }
  assert.equal(typeIn("Room 7", types, words), undefined);
  assert.equal(typeIn("hallmark", types, words), undefined); // A word, not a part of one.
});
