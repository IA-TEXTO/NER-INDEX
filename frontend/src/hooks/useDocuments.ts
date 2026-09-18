import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { indexDocument, listDocuments } from "../api/documents";

export function useDocuments(limit = 100) {
  return useQuery({
    queryKey: ["documents", limit],
    queryFn: () => listDocuments(limit),
    staleTime: 30_000,
  });
}

export function useIndexDocument() {
  const queryClient = useQueryClient();

  return useMutation({
    mutationFn: indexDocument,
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ["documents"] });
    },
  });
}
