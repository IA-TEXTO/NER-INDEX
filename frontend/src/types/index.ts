export type RetrievalMethod = "ner" | "bm25" | "hybrid" | "embeddings" | "separate";

export interface Entity {
  id?: number;
  type: string;
  value: string;
  normalizedValue?: string;
}

export interface EntityMention {
  id?: number;
  documentId: number | string;
  entityId?: number;
  startPosition?: number;
  endPosition?: number;
  confidence?: number;
  context?: string;
}

export interface DocumentRecord {
  id: string;
  title: string;
  status?: "indexed" | "processing" | "error";
  nerIndexed?: boolean;
  bm25Indexed?: boolean;
  embeddingsIndexed?: boolean;
  createdAt?: string;
}

export interface DocumentListResponse {
  documents: DocumentRecord[];
  total: number;
  limit: number;
  offset: number;
  indexStatus?: {
    ner: boolean;
    bm25: boolean;
    embeddings: boolean;
  };
}

export interface SearchResult {
  documentId: string;
  documentTitle?: string;
  score: number;
  nerScore?: number;
  /** Raw, auditable EntityIndexScore before query-result normalization. */
  entityScore?: number;
  entityScoreExplanation?: {
    sum_entity_weight: number;
    query_entity_count: number;
    matched_entity_count: number;
    matches: Array<{
      matched: boolean;
      similarity_score: number;
      tf: number;
      idf: number;
      entity_weight: number;
    }>;
  };
  bm25Score?: number;
  bm25RawScore?: number;
  nerRank?: number | null;
  bm25Rank?: number | null;
  rank?: number;
  source?: "ner" | "bm25" | "embeddings" | "both";
  snippet?: string;
  matchedEntities?: Entity[];
  explanation?: {
    ner?: string;
    bm25?: string;
  };
}

export interface SearchResponse {
  query: string;
  results: SearchResult[];
  totalDocuments?: number;
  mode?: RetrievalMethod;
  lexicalMethod?: "bm25" | "tfidf";
  weights?: {
    ner: number;
    bm25: number;
  };
  nerAnalysis?: {
    entitiesIdentified: string[];
    entityMatches: unknown[];
  };
}

export interface SeparateSearchResponse {
  query: string;
  mode: "separate";
  ner: {
    results: SearchResult[];
    totalDocuments?: number;
    entitiesIdentified?: string[];
    entityMatches?: unknown[];
  };
  bm25: {
    results: SearchResult[];
    totalDocuments?: number;
  };
}

export interface HybridConfig {
  nerWeight: number;
  bm25Weight: number;
  topK: number;
  minScore: number;
  nerThreshold: number;
}

export interface Experiment {
  id?: string;
  name: string;
  method: RetrievalMethod;
  query?: string;
  queries?: string[];
  methods?: Array<"ner" | "bm25" | "hybrid" | "embeddings">;
  topK: number;
  nerWeight?: number;
  bm25Weight?: number;
  minScore?: number;
  nerThreshold?: number;
  createdAt?: string;
}

export interface ExperimentResult {
  query: string;
  method: RetrievalMethod;
  lexicalMethod?: "bm25" | "tfidf";
  nerWeight?: number;
  bm25Weight?: number;
  documentId: string;
  documentTitle?: string;
  rank?: number;
  score: number;
  nerScore?: number;
  bm25Score?: number;
  snippet?: string;
  source?: "ner" | "bm25" | "embeddings" | "both";
  precision?: number;
  recall?: number;
  f1?: number;
}

export interface IndexStatus {
  stage: string;
  status: "pending" | "processing" | "complete" | "error";
  progress?: number;
  detail?: string;
}

export interface DashboardStats {
  documents?: number;
  entities?: number;
  vocabulary?: number;
  lastExperiment?: {
    name: string;
    f1: number;
  };
}

export interface UploadResponse {
  status: string;
  document_id?: string;
  filename?: string;
  total_mentions?: number;
  entities?: Record<string, unknown>;
  bm25?: {
    status: string;
    index?: {
      documents: number;
      vocabulary: number;
      matrix_shape: number[];
    };
  };
  embeddings?: {
    status: string;
    model_name?: string;
    index?: {
      documents: number;
      dimension: number;
      matrix_shape: number[];
    };
  };
}
