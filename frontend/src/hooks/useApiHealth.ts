import { useQuery } from "@tanstack/react-query";
import { apiRequest } from "../api/client";

export function useApiHealth() {
  return useQuery({
    queryKey: ["api-health"],
    queryFn: () => apiRequest<{ status: string; service?: string }>("/"),
    refetchInterval: 30_000,
    refetchOnWindowFocus: true,
    retry: 5,
    retryDelay: (attempt) => Math.min(1000 * 2 ** attempt, 5000),
  });
}
