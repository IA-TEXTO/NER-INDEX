import { searchEmbeddings, searchHybrid, searchNER, searchBM25 } from "./search";
import type { ExperimentResult, SearchResponse } from "../types";
import { apiRequest } from "./client";

export type ExperimentMethod = "ner" | "bm25" | "hybrid" | "embeddings";

export interface ExperimentExecutionConfig {
  name: string;
  queries: string[];
  methods: ExperimentMethod[];
  topK: number;
  nerWeight: number;
  bm25Weight: number;
  // Experiments keep score-zero candidates until the ranking is cut at K;
  // this reproduces the archived benchmark protocol without a retrieval
  // threshold hiding potentially relevant documents.
  minScore: number;
  nerThreshold: number;
  /** Corpus pinned to this execution; never depend on the global active corpus. */
  corpusId?: string;
  /** Preserved for archived runs; new executions always evaluate the full corpus. */
  candidateDocumentIds?: string[];
}

export interface ExperimentDataset {
  dataset_id: string;
  version: number;
  language: string;
  domain: string;
  description: string;
  recommended_k?: number[];
  corpus: Array<{
    document_id: string;
    title: string;
    text: string;
    entities: Array<{ type: string; value: string }>;
  }>;
  queries: Array<{
    query_id: string;
    text: string;
    relevant_documents: string[];
    intent?: string;
  }>;
}

export interface ArchivedExperimentRun {
  id: string;
  date?: string;
  time?: string;
  dataset: string;
  corpus_id?: string | null;
  top_k?: number;
  queries: number;
  qrels: number;
  candidate_pool_size: number;
  ner_comparable: boolean;
  metrics: Record<string, Record<string, Record<string, number>>>;
  sweep?: {
    best?: Record<string, { ner_weight: number; bm25_weight: number; value: number }>;
    weights?: Array<{
      ner_weight: number;
      bm25_weight: number;
      nerWeight?: number;
      bm25Weight?: number;
      metrics: Record<string, Record<string, number>>;
      pAtK?: Record<string, number>;
      meanPAtK?: number;
      precision?: number;
      recall?: number;
      f1?: number;
      ndcg?: number;
    }>;
  };
  metadata?: Record<string, unknown>;
  selection?: Record<string, unknown>;
  queries_data?: Array<{ query_id: string; text: string }>;
  qrels_data?: Array<{ query_id: string; document_id: string; score: number }>;
  per_query?: Array<Record<string, unknown>>;
  report?: string | null;
  activation?: {
    status: string;
    dataset?: string;
    indexes?: Record<string, unknown>;
  };
}

export interface SaveExperimentRunRequest {
  name: string;
  dataset: string;
  corpus_id?: string;
  top_k: number;
  config: Record<string, unknown>;
  summary: Array<Record<string, unknown>>;
  per_query: Array<Record<string, unknown>>;
  results: Array<Record<string, unknown>>;
  sweep: Array<Record<string, unknown>>;
  queries_data: Array<{ query_id: string; text: string }>;
  qrels_data: Array<{ query_id: string; document_id: string; score: number }>;
  candidate_pool_size: number;
  ner_comparable: boolean;
}

export interface ImportableExperimentCorpus {
  id: string;
  dataset: string;
  description: string;
  ready: boolean;
  documents: number;
  queries: number;
  qrels: number;
  candidate_pool_size?: number;
  ner_comparable?: boolean;
  metadata?: Record<string, unknown>;
  queries_data: Array<{ query_id: string; text: string }>;
  qrels_data: Array<{ query_id: string; document_id: string; score: number }>;
}

export interface PersistedCorpus {
  id: string;
  title: string;
  description?: string;
  active: boolean;
  lexical_method?: "bm25" | "tfidf";
  documents: number;
  entities: number;
  mentions: number;
  indexes: Record<"ner" | "bm25" | "embeddings", boolean>;
  ready_for_experiment: boolean;
  queries: number;
  qrels: number;
  candidate_pool_size: number;
  ner_comparable: boolean;
}

export interface PersistedCorpusActivation {
  corpus_id: string;
  dataset: string;
  documents: number;
  active: boolean;
  reused: boolean;
  indexes: Record<string, boolean>;
  id?: string;
  description?: string;
  ready?: boolean;
  queries?: number;
  qrels?: number;
  candidate_pool_size?: number;
  ner_comparable?: boolean;
  metadata?: Record<string, unknown>;
  queries_data?: Array<{ query_id: string; text: string }>;
  qrels_data?: Array<{ query_id: string; document_id: string; score: number }>;
}

export interface FullParameterSweepBenchmark {
  id: string;
  dataset: string;
  description: string;
  ready: boolean;
}

export interface FullParameterSweepJob {
  job_id: string;
  status: "queued" | "running" | "completed" | "failed";
  progress: number;
  corpus_id: string;
  benchmark_id: string;
  benchmark: string;
  lexical_method?: "bm25" | "tfidf";
  ner_provider?: string;
  ner_model?: string;
  top_k: number;
  configuration_count: number;
  completed_grouping_runs: number;
  total_grouping_runs: number;
  current_grouping_threshold?: number;
  output_dir: string;
  message: string;
  started_at?: string;
  finished_at?: string;
}

export interface FullParameterSweepConfiguration {
  grouping_threshold: number;
  search_threshold: number;
  ner_weight: number;
  bm25_weight: number;
  effective_ner_weight: number;
  effective_bm25_weight: number;
  /** Macro P@K for each cutoff in the evaluation protocol. */
  p_at_k: Record<"1" | "3" | "5" | "10", number>;
  /** Descriptive arithmetic mean of P@1, P@3, P@5 and P@10. */
  mean_p_at_k: number;
}

export interface FullParameterSweepReport {
  /** Version 4 records lexical method and selects the winner by P@10. */
  report_version?: number;
  benchmark: string;
  corpus_id: string;
  lexical_method: "bm25" | "tfidf";
  provider: string;
  top_k: number;
  evaluation: {
    metric: "precision_at_10";
    ks: Array<1 | 3 | 5 | 10>;
    label: string;
    reported_metrics?: string;
  };
  search_thresholds: number[];
  grouping_thresholds: number[];
  ner_weights: number[];
  configuration_count: number;
  grouping_runs: Array<{
    grouping_threshold: number;
    corpus_documents: number;
    ner_documents_with_mentions: number;
    evaluable_queries: number;
  }>;
  configurations: FullParameterSweepConfiguration[];
  best: { precision_at_10: FullParameterSweepConfiguration };
  applied_configuration: FullParameterSweepConfiguration & {
    ner_provider: string;
    top_k: 10;
    lexical_min_score: 0;
    bm25_min_score: 0;
  };
}

export function listArchivedExperimentRuns() {
  return apiRequest<{ runs: ArchivedExperimentRun[] }>("/api/experiments/runs");
}

/** Persists a completed interactive run and writes its Markdown report. */
export function saveExperimentRun(payload: SaveExperimentRunRequest) {
  return apiRequest<ArchivedExperimentRun>("/api/experiments/runs", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

/** Loads recorded metrics and charts only; it does not activate or reindex a corpus. */
export function getArchivedExperimentRun(runId: string) {
  return apiRequest<ArchivedExperimentRun>(`/api/experiments/runs/${runId}`);
}

export function importArchivedExperimentRun(runId: string, activate = true) {
  return apiRequest<ArchivedExperimentRun>("/api/experiments/runs/import", {
    method: "POST",
    body: JSON.stringify({ run_id: runId, activate, lexical_method: "bm25" }),
  });
}

export function listImportableExperimentCorpora() {
  return apiRequest<{ corpora: ImportableExperimentCorpus[] }>("/api/experiments/corpora");
}

export function importExperimentCorpus(corpusId: string) {
  return apiRequest<{ status: string; activation: ImportableExperimentCorpus }>(
    `/api/experiments/corpora/${encodeURIComponent(corpusId)}/import`,
    { method: "POST" },
  );
}

export function listPersistedCorpora() {
  return apiRequest<{ corpora: PersistedCorpus[]; active_corpus_id: string }>("/api/experiments/collections");
}

export function activateExperimentCorpus(corpusId: string) {
  return apiRequest<{ status: string; activation: PersistedCorpusActivation }>(
    `/api/experiments/corpora/${encodeURIComponent(corpusId)}/activate`,
    { method: "POST" },
  );
}

export function reindexExperimentCorpus(corpusId: string) {
  return apiRequest<{ status: string; corpus_id: string; reindexed: Record<string, unknown> }>(
    `/api/experiments/corpora/${encodeURIComponent(corpusId)}/reindex`,
    { method: "POST" },
  );
}

export function listFullParameterSweepOptions() {
  return apiRequest<{ benchmarks: FullParameterSweepBenchmark[] }>("/api/experiments/full-parameter-sweep/options");
}

export function startFullParameterSweep(payload: {
  corpus_id: string;
  lexical_method: "bm25" | "tfidf";
}) {
  return apiRequest<FullParameterSweepJob>("/api/experiments/full-parameter-sweep", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function getFullParameterSweepStatus(jobId: string) {
  return apiRequest<FullParameterSweepJob>(`/api/experiments/full-parameter-sweep/${encodeURIComponent(jobId)}`);
}

export function getFullParameterSweepResults(jobId: string) {
  return apiRequest<FullParameterSweepReport>(`/api/experiments/full-parameter-sweep/${encodeURIComponent(jobId)}/results`);
}

export function loadExperimentDataset() {
  return apiRequest<ExperimentDataset>("/api/experiments/dataset");
}

export function importExperimentDataset(rebuildEmbeddings = true) {
  return apiRequest<{
    status: string;
    dataset: string;
    indexed: {
      documents: number;
      mentions: number;
      bm25_documents: number;
      embedding_documents: number;
    };
  }>("/api/experiments/dataset/import", {
    method: "POST",
    body: JSON.stringify({ rebuild_embeddings: rebuildEmbeddings }),
  });
}

async function mapWithConcurrency<T, R>(
  items: T[],
  worker: (item: T) => Promise<R>,
  concurrency = 3,
): Promise<R[]> {
  const results: R[] = new Array(items.length);
  let nextIndex = 0;
  const runWorker = async () => {
    while (true) {
      const index = nextIndex;
      nextIndex += 1;
      if (index >= items.length) return;
      results[index] = await worker(items[index]);
    }
  };
  await Promise.all(
    Array.from({ length: Math.min(concurrency, Math.max(items.length, 1)) }, runWorker),
  );
  return results;
}

/**
 * Executa buscas reais contra a API. Cada método permanece identificado para
 * comparar a mesma consulta sem misturar scores de estratégias diferentes.
 */
export async function runExperiment(
  config: ExperimentExecutionConfig,
): Promise<ExperimentResult[]> {
  const queries = config.queries.map((query) => query.trim()).filter(Boolean);
  const requestTopK = config.topK;

  // A full benchmark can contain dozens of queries. Running every query and
  // every method at once overloads the remote NER service and makes the
  // embedding model initialize under avoidable pressure. Three query batches
  // at a time still keeps the UI responsive while preserving every result.
  const batches = await mapWithConcurrency(
    queries,
    async (query) => {
      const responses = await Promise.all(
        config.methods.map(async (method) => {
          try {
            let response: SearchResponse;

            if (method === "ner") {
              response = await searchNER(query, requestTopK, config.nerThreshold, config.corpusId);
            } else if (method === "bm25") {
              response = await searchBM25(query, requestTopK, config.minScore, undefined, config.corpusId);
            } else if (method === "embeddings") {
              response = await searchEmbeddings(query, requestTopK, config.minScore, undefined, config.corpusId);
            } else {
              response = await searchHybrid(
                query,
                requestTopK,
                config.nerWeight,
                config.bm25Weight,
                config.minScore,
                config.nerThreshold,
                // Every normal experiment uses the complete persisted corpus.
                // This makes Hybrid invariant to the other selected methods
                // and identical to the retrieval scope used by the full sweep.
                undefined,
                config.corpusId,
              );
            }

            return { method, response };
          } catch (exception) {
            const message = exception instanceof Error ? exception.message : String(exception);
            throw new Error(`Consulta "${query}" — método ${method}: ${message}`);
          }
        }),
      );

          return responses.flatMap(({ method, response }) =>
        response.results
          .slice(0, config.topK)
          .map((result, index) => ({
          query,
          method,
          lexicalMethod: response.lexicalMethod,
          nerWeight: method === "hybrid" ? config.nerWeight : undefined,
          bm25Weight: method === "hybrid" ? config.bm25Weight : undefined,
          documentId: result.documentId,
          documentTitle: result.documentTitle,
          rank: index + 1,
          score: result.score,
          nerScore: result.nerScore,
          bm25Score: result.bm25Score,
          snippet: result.snippet,
          source: result.source,
          })),
      );
    },
    3,
  );

  return batches.flat();
}

export function exportExperimentResults(results: ExperimentResult[]) {
  return results;
}
