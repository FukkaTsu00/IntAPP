import assert from "node:assert/strict";
import test from "node:test";

import { buildItems } from "./items.js";

test("buildItems normalizes valid item rows", () => {
  assert.deepEqual(
    buildItems([
      {
        category: " Electronics ",
        department: " Fan Shop ",
        quantity: "2",
        total: "159.99",
        discount_rate: "0.10",
      },
    ]),
    [
      {
        category: "Electronics",
        department: "Fan Shop",
        quantity: 2,
        total: 159.99,
        discount_rate: 0.1,
      },
    ],
  );
});

test("buildItems rejects missing items and blank fields", () => {
  assert.throws(() => buildItems([]), /Add at least one item/);
  assert.throws(
    () =>
      buildItems([
        {
          category: "",
          department: "Fan Shop",
          quantity: "1",
          total: "10",
          discount_rate: "0",
        },
      ]),
    /category and department are required/,
  );
});

test("buildItems rejects non-numeric and non-integer quantities", () => {
  assert.throws(
    () =>
      buildItems([
        {
          category: "Electronics",
          department: "Fan Shop",
          quantity: "",
          total: "10",
          discount_rate: "0",
        },
      ]),
    /must be numeric/,
  );
  assert.throws(
    () =>
      buildItems([
        {
          category: "Electronics",
          department: "Fan Shop",
          quantity: "1.5",
          total: "10",
          discount_rate: "0",
        },
      ]),
    /whole number >= 1/,
  );
});
