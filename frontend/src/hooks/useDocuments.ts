import { useMutation } from "@tanstack/react-query";
import { indexDocument } from "../api/documents";

export function useIndexDocument() {
  return useMutation({
    mutationFn: indexDocument,
  });
}
