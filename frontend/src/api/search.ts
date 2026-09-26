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
    entity_score?: number;
    entity_score_explanation?: SearchResult["entityScoreExplanation"];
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

interface RawBM25Response {
  query: string;
  method?: "bm25" | "tfidf";
  results: Array<{
    document_id: string;
    title?: string;
    score: number;
    bm25_score: number;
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
  weights: { ner: number; bm25: number };
  lexical_method?: "bm25" | "tfidf";
  results: Array<{
    document_id: string;
    title?: string;
    score: number;
    ner_score?: number;
    entity_score?: number;
    entity_score_explanation?: SearchResult["entityScoreExplanation"];
    bm25_score?: number;
    bm25_raw_score?: number;
    ner_rank?: number;
    bm25_rank?: number;
    rank?: number;
    source?: "ner" | "bm25" | "both";
    snippet?: string;
    matched_entities?: Array<{
      type?: string;
      value?: string;
      match_score?: number;
    }>;
    explanation?: { ner?: string; bm25?: string };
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
    entityScore: result.entity_score,
    entityScoreExplanation: result.entity_score_explanation,
    nerRank: result.rank,
    snippet: result.snippet,
    source: "ner",
    matchedEntities: result.matched_entities?.map((entity) => ({
      type: entity.type || "ENTITY",
      value: entity.value || "",
    })),
  };
}

function mapBM25Result(result: RawBM25Response["results"][number]): SearchResult {
  return {
    documentId: result.document_id,
    documentTitle: result.title,
    score: result.score,
    bm25Score: result.score,
    bm25RawScore: result.bm25_score,
    bm25Rank: result.rank,
    snippet: result.snippet,
    source: "bm25",
  };
}

export async function searchNER(query: string, topK = 10, threshold = 85, corpusId?: string) {
  const params = new URLSearchParams({
    query,
    threshold: String(threshold),
  });
  if (corpusId) params.set("corpus_id", corpusId);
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

export async function searchBM25(query: string, topK = 10, minScore = 0.05, candidateDocumentIds?: string[], corpusId?: string) {
  const response = await apiRequest<RawBM25Response>("/api/search/bm25", {
    method: "POST",
    body: JSON.stringify({
      query,
      top_k: topK,
      min_score: minScore,
      candidate_document_ids: candidateDocumentIds,
      corpus_id: corpusId,
    }),
  });
  return {
    query: response.query,
    mode: "bm25" as const,
    lexicalMethod: response.method || "bm25",
    results: response.results.map(mapBM25Result),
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

export async function searchEmbeddings(query: string, topK = 10, minScore = 0.25, candidateDocumentIds?: string[], corpusId?: string) {
  const response = await apiRequest<RawEmbeddingResponse>("/api/search/embeddings", {
    method: "POST",
    body: JSON.stringify({
      query,
      top_k: topK,
      min_score: minScore,
      candidate_document_ids: candidateDocumentIds,
      corpus_id: corpusId,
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
  bm25Weight = 0.5,
  minScore = 0.05,
  nerThreshold = 85,
  candidateDocumentIds?: string[],
  corpusId?: string,
) {
  const response = await apiRequest<RawCombinedResponse>("/api/search/combined", {
    method: "POST",
    body: JSON.stringify({
      query,
      mode: "hybrid",
      top_k: topK,
      min_score: minScore,
      ner_threshold: nerThreshold,
      candidate_document_ids: candidateDocumentIds,
      corpus_id: corpusId,
      ner_weight: nerWeight,
      bm25_weight: bm25Weight,
    }),
  });
  return {
    query: response.query,
    mode: "hybrid" as const,
    lexicalMethod: response.lexical_method || "bm25",
    weights: response.weights,
    results: response.results.map((result) => ({
      documentId: result.document_id,
      documentTitle: result.title,
      score: result.score,
      nerScore: result.ner_score,
      entityScore: result.entity_score,
      entityScoreExplanation: result.entity_score_explanation,
      bm25Score: result.bm25_score,
      bm25RawScore: result.bm25_raw_score,
      nerRank: result.ner_rank,
      bm25Rank: result.bm25_rank,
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
  nerThreshold = 85,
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

export async function rebuildBM25(corpusId?: string, method: "bm25" | "tfidf" = "bm25") {
  return apiRequest<{ status: string; corpus_id: string; method: string; index: Record<string, unknown> }>(
    "/api/search/bm25/rebuild",
    { method: "POST", body: JSON.stringify({ corpus_id: corpusId, method }) },
  );
}
