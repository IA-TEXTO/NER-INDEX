const API_URL = (import.meta.env.VITE_API_URL || "http://localhost:8008").replace(/\/$/, "");

export class ApiError extends Error {
  status?: number;
  details?: unknown;

  constructor(message: string, status?: number, details?: unknown) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.details = details;
  }
}

function errorMessage(detail: unknown, fallback: string): string {
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    return detail.map((item) => {
      if (item && typeof item === "object" && "msg" in item) return String(item.msg);
      return JSON.stringify(item);
    }).join("; ") || fallback;
  }
  if (detail && typeof detail === "object" && "message" in detail) return String(detail.message);
  return fallback;
}

export async function apiRequest<T>(
  path: string,
  init: RequestInit = {},
): Promise<T> {
  const headers = new Headers(init.headers);
  if (init.body && !(init.body instanceof FormData)) {
    headers.set("Content-Type", "application/json");
  }

  let response: Response;
  try {
    response = await fetch(API_URL + path, {
      ...init,
      headers,
    });
  } catch {
    throw new ApiError("API indisponível. Verifique a conexão com o backend.");
  }

  const contentType = response.headers.get("content-type") || "";
  const body = contentType.includes("application/json")
    ? await response.json()
    : await response.text();

  if (!response.ok) {
    const message =
      typeof body === "object" && body && "detail" in body
        ? errorMessage(body.detail, "A API retornou o erro " + response.status + ".")
        : "A API retornou o erro " + response.status + ".";
    throw new ApiError(message, response.status, body);
  }

  return body as T;
}

export function getApiUrl() {
  return API_URL;
}
