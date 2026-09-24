import { useMutation } from "@tanstack/react-query";
import {
  searchEmbeddings,
  searchHybrid,
  searchNER,
  searchSeparate,
  searchBM25,
} from "../api/search";
import type { HybridConfig, RetrievalMethod } from "../types";

export function useSearch() {
  return useMutation({
    mutationFn: async ({
      query,
      method,
      config,
    }: {
      query: string;
      method: RetrievalMethod;
      config: HybridConfig;
    }) => {
      if (method === "ner") return searchNER(query, config.topK, config.nerThreshold);
      if (method === "bm25") return searchBM25(query, config.topK, config.minScore);
      if (method === "embeddings") return searchEmbeddings(query, config.topK, config.minScore);
      if (method === "separate") {
        return searchSeparate(query, config.topK, config.nerThreshold, config.minScore);
      }
      return searchHybrid(
        query,
        config.topK,
        config.nerWeight,
        config.bm25Weight,
        config.minScore,
        config.nerThreshold,
      );
    },
  });
}
