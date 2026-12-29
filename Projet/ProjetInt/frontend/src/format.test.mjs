import assert from "node:assert/strict";
import test from "node:test";

import {
  buildQueueQuery,
  formatDateTime,
  formatDays,
  formatScore,
} from "./format.js";

test("formatDateTime renders YYYY-MM-DD HH:mm for ISO and plain values", () => {
  assert.equal(formatDateTime("2018-04-16T01:30:12"), "2018-04-16 01:30");
  assert.equal(formatDateTime("2018-04-16 01:30"), "2018-04-16 01:30");
  assert.equal(formatDateTime(""), "");
});

test("formatScore always uses three decimals", () => {
  assert.equal(formatScore(0.4), "0.400");
  assert.equal(formatScore(1), "1.000");
  assert.equal(formatScore("0.12345"), "0.123");
});

test("formatDays prints whole days without decimals", () => {
  assert.equal(formatDays(4), "4");
  assert.equal(formatDays(4.0), "4");
  assert.equal(formatDays(2.5), "2.5");
});

test("buildQueueQuery encodes dates, repeated states and threshold", () => {
  const query = buildQueueQuery({
    start: "2018-02-01",
    end: "2018-03-01",
    states: ["SP", "RJ"],
    threshold: 0.5,
  });
  const params = new URLSearchParams(query.slice(1));
  assert.equal(params.get("start"), "2018-02-01");
  assert.equal(params.get("end"), "2018-03-01");
  assert.deepEqual(params.getAll("states"), ["SP", "RJ"]);
  assert.equal(params.get("threshold"), "0.50");
  assert.equal(buildQueueQuery(null), "");
});
