export class ApiError extends Error {
  constructor(status, detail) {
    super(detail);
    this.status = status;
    this.detail = detail;
  }
}

function notifyUnauthorized(path, status) {
  if (
    status === 401 &&
    typeof window !== "undefined" &&
    !path.startsWith("/ui/api/login")
  ) {
    window.dispatchEvent(new Event("ui:unauthorized"));
  }
}

async function readError(response) {
  let payload = null;
  try {
    payload = await response.json();
  } catch {
    payload = null;
  }
  const detail =
    payload && typeof payload.detail === "string"
      ? payload.detail
      : `Request failed (HTTP ${response.status}).`;
  return new ApiError(response.status, detail);
}

export async function apiRequest(path, { method = "GET", body } = {}) {
  const headers = {};
  if (method !== "GET") {
    headers["Content-Type"] = "application/json";
    headers["X-UI-Request"] = "1";
  }

  let response;
  try {
    response = await fetch(path, {
      method,
      headers,
      credentials: "same-origin",
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch {
    throw new ApiError(
      0,
      "Server unavailable. Check that the UI server is running.",
    );
  }

  if (!response.ok) {
    notifyUnauthorized(path, response.status);
    throw await readError(response);
  }
  return response.json();
}

export async function apiUpload(path, formData) {
  let response;
  try {
    response = await fetch(path, {
      method: "POST",
      headers: { "X-UI-Request": "1" },
      credentials: "same-origin",
      body: formData,
    });
  } catch {
    throw new ApiError(
      0,
      "Server unavailable. Check that the UI server is running.",
    );
  }

  if (!response.ok) {
    notifyUnauthorized(path, response.status);
    throw await readError(response);
  }
  return response.json();
}
