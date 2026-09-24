import { useState } from "react";
import { ChevronDown, FileText, Layers3 } from "lucide-react";
import type { SearchResult } from "../types";
import { formatScore } from "../lib/utils";
import { Badge } from "./ui/badge";
import { Card, CardContent } from "./ui/card";
import { Dialog } from "./ui/dialog";

function escapeRegex(value: string) {
  return value.replace(/[.*+?^|[\]\\]/g, "\\$&");
}

function HighlightedSnippet({ text, query, entities }: { text: string; query: string; entities?: SearchResult["matchedEntities"] }) {
  const terms = [
    ...query.split(/\s+/).filter((term) => term.length > 2),
    ...(entities || []).map((entity) => entity.value),
  ].filter(Boolean);
  if (!terms.length) return <span>{text}</span>;

  const pattern = new RegExp("(" + terms.map(escapeRegex).join("|") + ")", "gi");
  return (
    <>
      {text.split(pattern).map((part, index) => {
        const matched = terms.some((term) => part.toLowerCase() === term.toLowerCase());
        return matched ? (
          <mark key={index} className="rounded bg-indigo-400/20 px-1 text-indigo-200">{part}</mark>
        ) : (
          <span key={index}>{part}</span>
        );
      })}
    </>
  );
}

export function SearchResultCard({ result, query }: { result: SearchResult; query: string }) {
  const [open, setOpen] = useState(false);
  const [expanded, setExpanded] = useState(false);

  return (
    <>
      <Card className="overflow-hidden transition hover:border-primary/40">
        <CardContent className="p-5">
          <div className="flex items-start gap-4">
            <div className="mt-0.5 rounded-lg bg-indigo-400/10 p-2.5 text-indigo-300"><FileText size={18} /></div>
            <div className="min-w-0 flex-1">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div>
                  <div className="truncate text-sm font-semibold">{result.documentTitle || result.documentId}</div>
                  <div className="mt-1 text-xs text-muted-foreground">{result.documentId}</div>
                </div>
                <div className="flex items-center gap-2">
                  {result.source && <Badge variant={result.source === "both" ? "purple" : "default"}>{result.source === "both" ? "Hybrid" : result.source.toUpperCase()}</Badge>}
                  <div className="rounded-lg border border-border bg-background/60 px-3 py-1.5 text-right">
                    <div className="text-[10px] uppercase tracking-wider text-muted-foreground">Score</div>
                    <div className="font-mono text-sm font-semibold text-indigo-200">{formatScore(result.score)}</div>
                  </div>
                </div>
              </div>

              {(result.nerScore !== undefined || result.bm25Score !== undefined) && (
                <div className="mt-4 grid max-w-xl grid-cols-3 gap-2">
                  <Metric label="NER Score" value={result.nerScore} color="text-cyan-300" />
                  <Metric label="BM25 Score" value={result.bm25Score} color="text-violet-300" />
                  <Metric label="Hybrid Score" value={result.score} color="text-amber-300" />
                </div>
              )}

              {result.entityScore !== undefined && (
                <div className="mt-2 text-xs text-cyan-200/80">
                  EntityScore bruto: <span className="font-mono text-cyan-200">{formatScore(result.entityScore)}</span>
                  {result.entityScoreExplanation && <> · {result.entityScoreExplanation.matched_entity_count}/{result.entityScoreExplanation.query_entity_count} entidades correspondentes</>}
                </div>
              )}

              <div className="mt-4 rounded-lg border border-border/80 bg-background/35 p-3">
                <div className="mb-2 flex items-center gap-2 text-[10px] font-semibold uppercase tracking-[0.15em] text-muted-foreground">
                  <Layers3 size={13} /> Trecho encontrado
                </div>
                <p className={"text-sm leading-6 text-muted-foreground " + (expanded ? "" : "line-clamp-3")}>
                  {result.snippet ? <HighlightedSnippet text={result.snippet} query={query} entities={result.matchedEntities} /> : "O endpoint atual não forneceu um trecho de contexto para este resultado."}
                </p>
                {result.snippet && (
                  <button className="mt-2 text-xs font-medium text-indigo-300 hover:text-indigo-200" onClick={() => setExpanded((value) => !value)}>
                    {expanded ? "Recolher trecho" : "Ver trecho completo"}
                  </button>
                )}
              </div>

              <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
                <div className="flex flex-wrap gap-2">
                  {result.matchedEntities?.map((entity) => (
                    <Badge key={entity.type + entity.value} variant="warning">{entity.type}: {entity.value}</Badge>
                  ))}
                </div>
                <button className="inline-flex items-center gap-1.5 text-xs font-medium text-muted-foreground hover:text-foreground" onClick={() => setOpen(true)}>
                  Ver contexto <ChevronDown size={14} />
                </button>
              </div>
            </div>
          </div>
        </CardContent>
      </Card>

      <Dialog open={open} onClose={() => setOpen(false)} title="Contexto do resultado">
        <div className="space-y-5">
          <div className="grid gap-3 sm:grid-cols-2">
            <div className="rounded-lg bg-background/50 p-3"><div className="text-[10px] uppercase tracking-wider text-muted-foreground">Documento</div><div className="mt-1 text-sm font-medium">{result.documentTitle || result.documentId}</div></div>
            <div className="rounded-lg bg-background/50 p-3"><div className="text-[10px] uppercase tracking-wider text-muted-foreground">Score</div><div className="mt-1 font-mono text-sm text-indigo-200">{formatScore(result.score)}</div></div>
          </div>
          {result.matchedEntities && result.matchedEntities.length > 0 && (
            <div>
              <div className="mb-2 text-xs font-semibold uppercase tracking-wider text-muted-foreground">Entidades encontradas</div>
              <div className="space-y-2">
                {result.matchedEntities.map((entity) => <div key={entity.type + entity.value} className="flex items-center gap-3 rounded-lg border border-border bg-background/40 p-3"><Badge variant="warning">{entity.type}</Badge><span className="text-sm">{entity.value}</span></div>)}
              </div>
            </div>
          )}
          {result.entityScoreExplanation && (
            <div>
              <div className="mb-2 text-xs font-semibold uppercase tracking-wider text-muted-foreground">Explicação do EntityScore</div>
              <div className="space-y-2">
                {result.entityScoreExplanation.matches.map((match, index) => (
                  <div key={index} className="rounded-lg border border-border bg-background/40 p-3 text-xs text-muted-foreground">
                    {match.matched
                      ? <>similaridade <span className="font-mono text-foreground">{formatScore(match.similarity_score)}</span> · TF <span className="font-mono text-foreground">{match.tf}</span> · IDF <span className="font-mono text-foreground">{formatScore(match.idf)}</span> · peso <span className="font-mono text-cyan-200">{formatScore(match.entity_weight)}</span></>
                      : "Entidade da consulta não encontrada com o mesmo tipo."}
                  </div>
                ))}
              </div>
            </div>
          )}
          <div>
            <div className="mb-2 text-xs font-semibold uppercase tracking-wider text-muted-foreground">Contexto</div>
            <div className="rounded-xl border border-border bg-background/50 p-4 text-sm leading-7 text-muted-foreground">
              {result.snippet ? <HighlightedSnippet text={result.snippet} query={query} entities={result.matchedEntities} /> : "Contexto não retornado pela API atual."}
            </div>
          </div>
        </div>
      </Dialog>
    </>
  );
}

function Metric({ label, value, color }: { label: string; value?: number; color: string }) {
  return <div className="rounded-lg border border-border bg-background/35 px-3 py-2"><div className="text-[10px] text-muted-foreground">{label}</div><div className={"mt-1 font-mono text-xs " + color}>{formatScore(value)}</div></div>;
}
