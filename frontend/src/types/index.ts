export type RetrievalMethod = "ner" | "tfidf" | "hybrid" | "embeddings" | "separate";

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
  tfidfIndexed?: boolean;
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
    tfidf: boolean;
    embeddings: boolean;
  };
}

export interface SearchResult {
  documentId: string;
  documentTitle?: string;
  score: number;
  nerScore?: number;
  tfidfScore?: number;
  nerRank?: number | null;
  tfidfRank?: number | null;
  rank?: number;
  source?: "ner" | "tfidf" | "embeddings" | "both";
  snippet?: string;
  matchedEntities?: Entity[];
  explanation?: {
    ner?: string;
    tfidf?: string;
  };
}

export interface SearchResponse {
  query: string;
  results: SearchResult[];
  totalDocuments?: number;
  mode?: RetrievalMethod;
  weights?: {
    ner: number;
    tfidf: number;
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
  tfidf: {
    results: SearchResult[];
    totalDocuments?: number;
  };
}

export interface HybridConfig {
  nerWeight: number;
  tfidfWeight: number;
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
  methods?: Array<"ner" | "tfidf" | "hybrid" | "embeddings">;
  topK: number;
  nerWeight?: number;
  tfidfWeight?: number;
  minScore?: number;
  nerThreshold?: number;
  createdAt?: string;
}

export interface ExperimentResult {
  query: string;
  method: RetrievalMethod;
  nerWeight?: number;
  tfidfWeight?: number;
  documentId: string;
  documentTitle?: string;
  rank?: number;
  score: number;
  nerScore?: number;
  tfidfScore?: number;
  snippet?: string;
  source?: "ner" | "tfidf" | "embeddings" | "both";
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
  tfidf?: {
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
