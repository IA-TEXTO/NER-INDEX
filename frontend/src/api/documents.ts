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

export interface NERModelOption {
  id: string;
  name: string;
  description: string;
  provider: "huggingface" | "http";
  model_name?: string | null;
  source_url?: string | null;
}

export interface NERModelsResponse {
  corpus_id: string;
  selected_provider: string;
  device: string;
  grouping_threshold: number;
  models: NERModelOption[];
}

export interface NERCorpusOption {
  id: string;
  title: string;
  description?: string;
  active: boolean;
  documents: number;
  entities: number;
  mentions: number;
  grouping_threshold: number;
  lexical_method?: "bm25" | "tfidf";
}

export async function getNERModels() {
  return apiRequest<NERModelsResponse>("/api/documents/ner/models");
}

export async function getNERCorpora() {
  return apiRequest<{ active_corpus_id: string; corpora: NERCorpusOption[] }>("/api/documents/ner/corpora");
}

export async function reindexNER(provider: string, corpusId?: string, allCorpora = false, groupingThreshold = 85, lexicalMethod: "bm25" | "tfidf" = "bm25") {
  return apiRequest<{
    status: string;
    provider: string;
    grouping_threshold: number;
    lexical_method: "bm25" | "tfidf";
    reindexed: Array<Record<string, unknown> & { corpus_id: string }>;
  }>("/api/documents/ner/reindex", {
    method: "POST",
    body: JSON.stringify({ provider, corpus_id: corpusId || null, all_corpora: allCorpora, grouping_threshold: groupingThreshold, lexical_method: lexicalMethod }),
  });
}

interface RawDocumentListResponse {
  documents: Array<{
    id: string;
    title: string;
    status?: "indexed" | "processing" | "error";
    ner_indexed?: boolean;
    bm25_indexed?: boolean;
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
      bm25Indexed: document.bm25_indexed,
      embeddingsIndexed: document.embeddings_indexed,
      createdAt: document.created_at,
    })),
    indexStatus: response.index_status,
  };
}
