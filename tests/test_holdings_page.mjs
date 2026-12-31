import test from "node:test";
import assert from "node:assert/strict";
import {board, optionBoard, select, matches, moved, money, esc, unpack, sharedBoard, boardsFor} from "../docs/holdings.mjs";
const r = (o) => ({inst: "a", period: "2026-09-30", ticker: "", issuer: "X INC", kind: "STOCK", action: "NEW", shares_prev: 0, shares: 10, value_prev: 0, value: 100, major: 1, ...o});
test("options never enter the four stock boards", () => {
  const rows = [r({kind: "CALL"}), r({}), r({kind: "PUT", action: "EXIT"})];
  assert.equal(board(rows, "NEW").length, 1); assert.equal(board(rows, "EXIT").length, 0); assert.equal(optionBoard(rows).length, 2);
});
test("sort by moved value, unknown value last", () => {
  const rows = [r({value: null, issuer: "U"}), r({value: 5, issuer: "S"}), r({value: 50, issuer: "L"})];
  assert.deepEqual(board(rows, "NEW").map(x => x.issuer), ["L", "S", "U"]);
  assert.equal(moved(r({action: "ADD", shares_prev: 50, shares: 100, value: 200})), 100);
});
test("latest quarter is per institution; filters combine", () => {
  const rows = [r({}), r({inst: "b", period: "2026-06-30"}), r({inst: "b"})], latest = {a: "2026-09-30", b: "2026-06-30"};
  assert.equal(select(rows, {}, latest).length, 2); assert.equal(select(rows, {period: "2026-09-30", inst: "b"}, latest).length, 1);
});
test("ticker match is exact or prefix, not a substring", () => {
  assert.ok(matches(r({ticker: "MU"}), "mu")); assert.ok(!matches(r({ticker: "AMUX", issuer: "Q"}), "MU")); assert.ok(matches(r({issuer: "MICRON TECH"}), "micron"));
});
test("missing values stay unknown and text is escaped", () => {
  assert.equal(money(null), "未核实"); assert.equal(esc('<img src=x onerror="1">'), "&lt;img src=x onerror=&quot;1&quot;&gt;");
  assert.deepEqual(unpack({fields: ["a", "b"], rows: [[1, 2]]}), [{a: 1, b: 2}]);
});
test("shared board needs two institutions and drops unconfirmed ones", () => {
  const rows = [r({cusip: "1"}), r({cusip: "1", inst: "b"}), r({cusip: "1", inst: "c", action: "EXIT"}), r({cusip: "1", inst: "b", kind: "CALL"})];
  assert.equal(sharedBoard(rows).length, 1); assert.equal(sharedBoard(rows)[0].up.length, 2);
  assert.equal(sharedBoard(rows, new Set(["b|2026-09-30", "c|2026-09-30"])).length, 0);
});
test("opening an institution shows only its own boards; closing restores all six", () => {
  assert.deepEqual(boardsFor("", "").map(b => b.id), ["new", "add", "cut", "exit", "shared", "options"]);
  assert.deepEqual(boardsFor("coatue", "").map(b => b.id), ["new", "add", "cut", "exit", "options"]);
  assert.deepEqual(boardsFor("coatue", "CALL").map(b => b.id), ["options"]); assert.deepEqual(boardsFor("", "CALL").map(b => b.id), ["shared", "options"]);
  assert.deepEqual(boardsFor("", "STOCK").map(b => b.id), ["new", "add", "cut", "exit", "shared"]);
});
test("each of the six institutions sees only its own rows", () => {
  const six = ["duquesne", "appaloosa", "coatue", "pershing", "berkshire", "greenlight"], latest = Object.fromEntries(six.map(k => [k, "2026-09-30"]));
  const rows = six.flatMap(inst => ["NEW", "ADD", "CUT", "EXIT"].flatMap(action => [r({inst, action}), r({inst, action, kind: "CALL"})]));
  for (const inst of six) { const s = select(rows, {inst}, latest); assert.equal(s.length, 8); assert.ok(s.every(x => x.inst === inst)); }
  assert.equal(select(rows, {inst: ""}, latest).length, 48);
});
