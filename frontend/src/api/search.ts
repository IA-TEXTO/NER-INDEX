import { apiRequest } from "./client";
import type {
  SearchResponse,
  SearchResult,
  SeparateSearchResponse,
} from "../types";

interface RawNerResponse {
  texto_original: string;
  total_documentos: number;
  documentos: Array<{
    id: string;
    title?: string;
    score?: number;
    rank?: number;
    snippet?: string;
    matched_entities?: Array<{
      type?: string;
      value?: string;
      match_score?: number;
    }>;
  }>;
  entidades_identificadas_ner?: string[];
  resultados_entidades?: unknown[];
}

interface RawTfidfResponse {
  query: string;
  results: Array<{
    document_id: string;
    title?: string;
    score: number;
    rank?: number;
    snippet?: string;
  }>;
}

interface RawEmbeddingResponse {
  query: string;
  model_name?: string;
  results: Array<{
    document_id: string;
    title?: string;
    score: number;
    rank?: number;
    snippet?: string;
  }>;
}

interface RawCombinedResponse {
  query: string;
  mode: "hybrid";
  weights: { ner: number; tfidf: number };
  results: Array<{
    document_id: string;
    title?: string;
    score: number;
    ner_score?: number;
    tfidf_score?: number;
    ner_rank?: number;
    tfidf_rank?: number;
    rank?: number;
    source?: "ner" | "tfidf" | "both";
    snippet?: string;
    matched_entities?: Array<{
      type?: string;
      value?: string;
      match_score?: number;
    }>;
    explanation?: { ner?: string; tfidf?: string };
  }>;
  ner_analysis?: {
    entities_identified: string[];
    entity_matches: unknown[];
  };
}

function mapNerResult(result: RawNerResponse["documentos"][number]): SearchResult {
  return {
    documentId: result.id,
    documentTitle: result.title,
    score: result.score ?? 0,
    nerScore: result.score ?? 0,
    nerRank: result.rank,
    snippet: result.snippet,
    source: "ner",
    matchedEntities: result.matched_entities?.map((entity) => ({
      type: entity.type || "ENTITY",
      value: entity.value || "",
    })),
  };
}

function mapTfidfResult(result: RawTfidfResponse["results"][number]): SearchResult {
  return {
    documentId: result.document_id,
    documentTitle: result.title,
    score: result.score,
    tfidfScore: result.score,
    tfidfRank: result.rank,
    snippet: result.snippet,
    source: "tfidf",
  };
}

export async function searchNER(query: string, topK = 10, threshold = 90) {
  const params = new URLSearchParams({
    query,
    threshold: String(threshold),
  });
  const response = await apiRequest<RawNerResponse>("/api/search/text?" + params);
  return {
    query,
    mode: "ner" as const,
    results: response.documentos.slice(0, topK).map(mapNerResult),
    totalDocuments: response.total_documentos,
    nerAnalysis: {
      entitiesIdentified: response.entidades_identificadas_ner || [],
      entityMatches: response.resultados_entidades || [],
    },
  } satisfies SearchResponse;
}

export async function searchTFIDF(query: string, topK = 10, minScore = 0.05) {
  const response = await apiRequest<RawTfidfResponse>("/api/search/tfidf", {
    method: "POST",
    body: JSON.stringify({
      query,
      top_k: topK,
      min_score: minScore,
    }),
  });
  return {
    query: response.query,
    mode: "tfidf" as const,
    results: response.results.map(mapTfidfResult),
    totalDocuments: response.results.length,
  } satisfies SearchResponse;
}

function mapEmbeddingResult(result: RawEmbeddingResponse["results"][number]): SearchResult {
  return {
    documentId: result.document_id,
    documentTitle: result.title,
    score: result.score,
    rank: result.rank,
    snippet: result.snippet,
    source: "embeddings",
  };
}

export async function searchEmbeddings(query: string, topK = 10, minScore = 0.25) {
  const response = await apiRequest<RawEmbeddingResponse>("/api/search/embeddings", {
    method: "POST",
    body: JSON.stringify({
      query,
      top_k: topK,
      min_score: minScore,
    }),
  });
  return {
    query: response.query,
    mode: "embeddings" as const,
    results: response.results.map(mapEmbeddingResult),
    totalDocuments: response.results.length,
  } satisfies SearchResponse;
}

export async function rebuildEmbeddings() {
  return apiRequest<{ status: string; model_name?: string; index: Record<string, unknown> }>(
    "/api/search/embeddings/rebuild",
    { method: "POST" },
  );
}

export async function searchHybrid(
  query: string,
  topK = 10,
  nerWeight = 0.5,
  tfidfWeight = 0.5,
  minScore = 0.05,
  nerThreshold = 90,
) {
  const response = await apiRequest<RawCombinedResponse>("/api/search/combined", {
    method: "POST",
    body: JSON.stringify({
      query,
      mode: "hybrid",
      top_k: topK,
      min_score: minScore,
      ner_threshold: nerThreshold,
      ner_weight: nerWeight,
      tfidf_weight: tfidfWeight,
    }),
  });
  return {
    query: response.query,
    mode: "hybrid" as const,
    weights: response.weights,
    results: response.results.map((result) => ({
      documentId: result.document_id,
      documentTitle: result.title,
      score: result.score,
      nerScore: result.ner_score,
      tfidfScore: result.tfidf_score,
      nerRank: result.ner_rank,
      tfidfRank: result.tfidf_rank,
      rank: result.rank,
      source: result.source,
      snippet: result.snippet,
      matchedEntities: result.matched_entities?.map((entity) => ({
        type: entity.type || "ENTITY",
        value: entity.value || "",
      })),
      explanation: result.explanation,
    })),
    nerAnalysis: response.ner_analysis
      ? {
          entitiesIdentified: response.ner_analysis.entities_identified,
          entityMatches: response.ner_analysis.entity_matches,
        }
      : undefined,
  } satisfies SearchResponse;
}

export async function searchSeparate(
  query: string,
  topK = 10,
  nerThreshold = 90,
  minScore = 0.05,
) {
  return apiRequest<SeparateSearchResponse>("/api/search/combined", {
    method: "POST",
    body: JSON.stringify({
      query,
      mode: "separate",
      top_k: topK,
      min_score: minScore,
      ner_threshold: nerThreshold,
    }),
  });
}

export async function rebuildTfidf() {
  return apiRequest<{ status: string; index: Record<string, unknown> }>(
    "/api/search/tfidf/rebuild",
    { method: "POST" },
  );
}
