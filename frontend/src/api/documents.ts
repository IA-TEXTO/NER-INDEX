import { apiRequest } from "./client";
import type { DocumentListResponse, UploadResponse } from "../types";

export async function indexDocument(file: File) {
  const formData = new FormData();
  formData.append("file", file);
  return apiRequest<UploadResponse>("/api/documents/index", {
    method: "POST",
    body: formData,
  });
}

interface RawDocumentListResponse {
  documents: Array<{
    id: string;
    title: string;
    status?: "indexed" | "processing" | "error";
    ner_indexed?: boolean;
    tfidf_indexed?: boolean;
    embeddings_indexed?: boolean;
    created_at?: string;
  }>;
  total: number;
  limit: number;
  offset: number;
  index_status?: DocumentListResponse["indexStatus"];
}

export async function listDocuments(
  limit = 100,
  offset = 0,
): Promise<DocumentListResponse> {
  const params = new URLSearchParams({
    limit: String(limit),
    offset: String(offset),
  });
  const response = await apiRequest<RawDocumentListResponse>(
    `/api/documents?${params.toString()}`,
  );

  return {
    ...response,
    documents: response.documents.map((document) => ({
      id: document.id,
      title: document.title,
      status: document.status,
      nerIndexed: document.ner_indexed,
      tfidfIndexed: document.tfidf_indexed,
      embeddingsIndexed: document.embeddings_indexed,
      createdAt: document.created_at,
    })),
    indexStatus: response.index_status,
  };
}
