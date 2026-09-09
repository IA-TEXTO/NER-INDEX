import { ApiError, apiRequest } from "./client";
import type { UploadResponse } from "../types";

export async function indexDocument(file: File) {
  const formData = new FormData();
  formData.append("file", file);
  return apiRequest<UploadResponse>("/api/documents/index", {
    method: "POST",
    body: formData,
  });
}

/**
 * TODO: o backend atual ainda não expõe uma listagem de documentos.
 * Este contrato fica centralizado para ser conectado quando o endpoint existir.
 */
export async function listDocuments() {
  throw new ApiError(
    "O endpoint de listagem de documentos ainda não está disponível no backend.",
  );
}
