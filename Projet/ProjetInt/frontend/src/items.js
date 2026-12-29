export function buildItems(rows) {
  if (!rows || rows.length === 0) {
    throw new Error("Add at least one item.");
  }
  return rows.map((row, index) => {
    const category = String(row.category ?? "").trim();
    const department = String(row.department ?? "").trim();
    if (!category || !department) {
      throw new Error(
        `Item ${index + 1}: category and department are required.`,
      );
    }
    if (
      [row.quantity, row.total, row.discount_rate].some(
        (value) => String(value ?? "").trim() === "",
      )
    ) {
      throw new Error(
        `Item ${index + 1}: quantity, total and discount rate must be numeric.`,
      );
    }
    const quantityValue = Number(row.quantity);
    const totalValue = Number(row.total);
    const discountValue = Number(row.discount_rate);
    if (
      ![quantityValue, totalValue, discountValue].every(Number.isFinite)
    ) {
      throw new Error(
        `Item ${index + 1}: quantity, total and discount rate must be numeric.`,
      );
    }
    if (!Number.isInteger(quantityValue) || quantityValue < 1) {
      throw new Error(
        `Item ${index + 1}: quantity must be a whole number >= 1.`,
      );
    }
    return {
      category,
      department,
      quantity: quantityValue,
      total: totalValue,
      discount_rate: discountValue,
    };
  });
}
