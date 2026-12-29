export function formatDateTime(value) {
  if (value === null || value === undefined) return "";
  const text = String(value).trim();
  const match = text.match(/^(\d{4}-\d{2}-\d{2})[T ](\d{2}:\d{2})/);
  return match ? `${match[1]} ${match[2]}` : text;
}

export function formatScore(value) {
  const number = Number(value);
  return Number.isFinite(number) ? number.toFixed(3) : "";
}

export function formatDays(value) {
  const number = Number(value);
  if (!Number.isFinite(number)) return "";
  return Number.isInteger(number)
    ? String(number)
    : String(Number(number.toFixed(2)));
}

export function buildQueueQuery(filters) {
  const params = new URLSearchParams();
  if (!filters) return "";
  if (filters.start) params.set("start", filters.start);
  if (filters.end) params.set("end", filters.end);
  for (const state of filters.states ?? []) {
    params.append("states", state);
  }
  if (filters.threshold !== undefined && filters.threshold !== null) {
    params.set("threshold", Number(filters.threshold).toFixed(2));
  }
  const text = params.toString();
  return text ? `?${text}` : "";
}
