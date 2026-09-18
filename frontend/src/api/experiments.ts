import { searchEmbeddings, searchHybrid, searchNER, searchTFIDF } from "./search";
import type { ExperimentResult, SearchResponse } from "../types";

export type ExperimentMethod = "ner" | "tfidf" | "hybrid" | "embeddings";

export interface ExperimentExecutionConfig {
  name: string;
  queries: string[];
  methods: ExperimentMethod[];
  topK: number;
  nerWeight: number;
  tfidfWeight: number;
  minScore: number;
  nerThreshold: number;
}

/**
 * Executa buscas reais contra a API. Cada método permanece identificado para
 * comparar a mesma consulta sem misturar scores de estratégias diferentes.
 */
export async function runExperiment(
  config: ExperimentExecutionConfig,
): Promise<ExperimentResult[]> {
  const queries = config.queries.map((query) => query.trim()).filter(Boolean);

  const batches = await Promise.all(
    queries.map(async (query) => {
      const responses = await Promise.all(
        config.methods.map(async (method) => {
          let response: SearchResponse;

          if (method === "ner") {
            response = await searchNER(query, config.topK, config.nerThreshold);
          } else if (method === "tfidf") {
            response = await searchTFIDF(query, config.topK, config.minScore);
          } else if (method === "embeddings") {
            response = await searchEmbeddings(query, config.topK, config.minScore);
          } else {
            response = await searchHybrid(
              query,
              config.topK,
              config.nerWeight,
              config.tfidfWeight,
              config.minScore,
              config.nerThreshold,
            );
          }

          return { method, response };
        }),
      );

      return responses.flatMap(({ method, response }) =>
        response.results.map((result, index) => ({
          query,
          method,
          nerWeight: method === "hybrid" ? config.nerWeight : undefined,
          tfidfWeight: method === "hybrid" ? config.tfidfWeight : undefined,
          documentId: result.documentId,
          documentTitle: result.documentTitle,
          rank: result.rank ?? index + 1,
          score: result.score,
          nerScore: result.nerScore,
          tfidfScore: result.tfidfScore,
          snippet: result.snippet,
          source: result.source,
        })),
      );
    }),
  );

  return batches.flat();
}

export function exportExperimentResults(results: ExperimentResult[]) {
  return results;
}
