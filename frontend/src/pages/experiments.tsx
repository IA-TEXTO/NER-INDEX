import { useMemo, useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import {
  BarChart3, Check, Database, Download, FileJson, FlaskConical, Gauge, History, Info,
  Play, SlidersHorizontal, Table2, TrendingUp,
} from "lucide-react";
import {
  Area, AreaChart, Bar, BarChart, CartesianGrid, Line, LineChart, Legend,
  PolarAngleAxis, PolarGrid, PolarRadiusAxis, Radar, RadarChart,
  ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import { PageIntro } from "../components/page-intro";
import { Badge } from "../components/ui/badge";
import { Button } from "../components/ui/button";
import { Card, CardContent } from "../components/ui/card";
import { Input } from "../components/ui/input";
import { Textarea } from "../components/ui/textarea";
import { downloadText } from "../lib/utils";
import {
  getArchivedExperimentRun,
  importArchivedExperimentRun,
  activateExperimentCorpus,
  listPersistedCorpora,
  reindexExperimentCorpus,
  listArchivedExperimentRuns,
  runExperiment,
  saveExperimentRun,
  type ArchivedExperimentRun,
  type ExperimentExecutionConfig,
  type ExperimentMethod,
  type PersistedCorpus,
} from "../api/experiments";
import type { ExperimentResult } from "../types";

const METHODS: ExperimentMethod[] = ["ner", "bm25", "hybrid", "embeddings"];
const LABELS: Record<ExperimentMethod, string> = { ner: "NER", bm25: "BM25", hybrid: "Hybrid", embeddings: "Embeddings" };
function displayLabel(method: ExperimentMethod, lexicalLabel: string) { return method === "bm25" ? lexicalLabel : LABELS[method]; }
const EVALUATION_KS = [1, 3, 5, 10] as const;
const HYBRID_PROTOCOL_TOP_K = 10;
const HYBRID_PROTOCOL_MIN_SCORE = 0;
const HYBRID_PROTOCOL_WEIGHTS = [0.1, 0.2, 0.3, 0.4, 0.5] as const;

interface Judgment { query: string; relevant: Set<string> }
interface MetricRow { method: ExperimentMethod; retrieved: number; precision: number; recall: number; f1: number; ndcg: number; pAtK: Record<number, number>; meanPAtK: number }
interface SweepRow { nerWeight: number; bm25Weight: number; precision: number; recall: number; f1: number; ndcg: number; pAtK: Record<number, number>; meanPAtK: number }

const initialConfig: ExperimentExecutionConfig = {
  name: "Comparação BertIndex", queries: [], methods: [...METHODS], topK: 10,
  nerWeight: 0.5, bm25Weight: 0.5, minScore: 0, nerThreshold: 85,
};

function normalized(value: string) { return value.trim().toLocaleLowerCase(); }
function queriesOf(values: string[]) { return values.map((value) => value.trim()).filter(Boolean); }
function roundSix(value: number) { return Number(value.toFixed(6)); }

function candidatePoolOf(run?: ArchivedExperimentRun) {
  const values = run?.metadata?.ner_document_ids;
  return Array.isArray(values) ? values.map(String) : [];
}

function corpusIdOf(run: ArchivedExperimentRun) {
  return run.corpus_id || (run.id.startsWith("corpus/") ? run.id.slice("corpus/".length) : undefined);
}

function judgmentsOf(run?: ArchivedExperimentRun): Judgment[] {
  if (!run) return [];
  const queryMap = new Map((run.queries_data || []).map((item) => [item.query_id, item.text]));
  const grouped = new Map<string, Set<string>>();
  for (const qrel of run.qrels_data || []) {
    if (qrel.score < 1) continue;
    const query = queryMap.get(qrel.query_id);
    if (!query) continue;
    const key = normalized(query);
    if (!grouped.has(key)) grouped.set(key, new Set());
    grouped.get(key)?.add(qrel.document_id);
  }
  return [...grouped.entries()].map(([query, relevant]) => ({ query, relevant }));
}

function metricsFor(rows: ExperimentResult[], relevant: Set<string> | undefined, k: number) {
  const ranked = [...rows].sort((left, right) => (left.rank || 0) - (right.rank || 0)).slice(0, k);
  if (!relevant) return { precision: 0, recall: 0, f1: 0, ndcg: 0 };
  const hits = ranked.filter((row) => relevant.has(row.documentId)).length;
  // Keep the same six-decimal per-query precision used by the backend
  // evaluator before its macro averages are calculated.
  const precision = roundSix(hits / k);
  const recall = relevant.size ? hits / relevant.size : 0;
  const f1 = precision + recall ? (2 * precision * recall) / (precision + recall) : 0;
  const dcg = ranked.reduce((sum, row, index) => sum + (relevant.has(row.documentId) ? 1 / Math.log2(index + 2) : 0), 0);
  const idealHits = Math.min(relevant.size, k);
  const idcg = Array.from({ length: idealHits }, (_, index) => 1 / Math.log2(index + 2)).reduce((sum, value) => sum + value, 0);
  return { precision, recall, f1, ndcg: idcg ? dcg / idcg : 0 };
}

function pAtKSummary(
  rows: ExperimentResult[],
  method: ExperimentMethod,
  queries: string[],
  judgments: Judgment[],
) {
  const evaluableQueries = queries.filter((query) => judgments.some((item) => item.query === normalized(query)));
  const rawPAtK = Object.fromEntries(EVALUATION_KS.map((k) => [
    k,
    evaluableQueries.length
      ? evaluableQueries.reduce((sum, query) => sum + metricsFor(
        rows.filter((row) => row.method === method && row.query === query),
        judgments.find((item) => item.query === normalized(query))?.relevant,
        k,
      ).precision, 0) / evaluableQueries.length
      : 0,
  ])) as Record<number, number>;
  return {
    pAtK: Object.fromEntries(EVALUATION_KS.map((k) => [k, roundSix(rawPAtK[k])])) as Record<number, number>,
    meanPAtK: roundSix(EVALUATION_KS.reduce((sum, k) => sum + rawPAtK[k], 0) / EVALUATION_KS.length),
  };
}

function summarize(results: ExperimentResult[], methods: ExperimentMethod[], queries: string[], judgments: Judgment[], topK: number): MetricRow[] {
  return methods.map((method) => {
    const methodRows = results.filter((row) => row.method === method);
    const evaluableQueries = queries.filter((query) => judgments.some((item) => item.query === normalized(query)));
    const values = evaluableQueries.map((query) => metricsFor(methodRows.filter((row) => row.query === query), judgments.find((item) => item.query === normalized(query))?.relevant, topK));
    const average = (key: keyof typeof values[number]) => values.length ? values.reduce((sum, value) => sum + value[key], 0) / values.length : 0;
    const pAtK = pAtKSummary(results, method, queries, judgments);
    return { method, retrieved: methodRows.length, precision: average("precision"), recall: average("recall"), f1: average("f1"), ndcg: average("ndcg"), ...pAtK };
  });
}

function sweepMetrics(results: ExperimentResult[], queries: string[], judgments: Judgment[], topK: number): Omit<SweepRow, "nerWeight" | "bm25Weight"> {
  const evaluableQueries = queries.filter((query) => judgments.some((item) => item.query === normalized(query)));
  const values = evaluableQueries.map((query) => metricsFor(results.filter((row) => row.method === "hybrid" && row.query === query), judgments.find((item) => item.query === normalized(query))?.relevant, topK));
  const average = (key: keyof typeof values[number]) => values.length ? values.reduce((sum, value) => sum + value[key], 0) / values.length : 0;
  return { precision: average("precision"), recall: average("recall"), f1: average("f1"), ndcg: average("ndcg"), ...pAtKSummary(results, "hybrid", queries, judgments) };
}

function csvCell(value: unknown) { return `"${String(value ?? "").replaceAll('"', '""')}"`; }

function archivedSweepRows(run?: ArchivedExperimentRun): SweepRow[] {
  return (run?.sweep?.weights || []).map((row) => {
    const pAtK = Object.fromEntries(EVALUATION_KS.map((k) => [k, Number(row.pAtK?.[String(k)] ?? row.metrics?.[String(k)]?.precision_at_k ?? 0)])) as Record<number, number>;
    const metrics = row.metrics?.["10"] || {};
    return { nerWeight: Number(row.nerWeight ?? row.ner_weight ?? 0), bm25Weight: Number(row.bm25Weight ?? row.bm25_weight ?? 0), precision: Number(row.precision ?? metrics.precision_at_k ?? 0), recall: Number(row.recall ?? metrics.recall_at_k ?? 0), f1: Number(row.f1 ?? metrics.f1_at_k ?? 0), ndcg: Number(row.ndcg ?? metrics.ndcg_at_k ?? 0), pAtK, meanPAtK: Number(row.meanPAtK ?? EVALUATION_KS.reduce((sum, k) => sum + pAtK[k], 0) / EVALUATION_KS.length) };
  });
}

function perQueryMetrics(
  results: ExperimentResult[], methods: ExperimentMethod[], queries: string[], judgments: Judgment[], topK: number,
  queriesData: Array<{ query_id: string; text: string }>,
) {
  return queries.map((query, index) => {
    const queryId = queriesData.find((item) => normalized(item.text) === normalized(query))?.query_id || `q${index + 1}`;
    const row: Record<string, string | number> = { query_id: queryId, text: query };
    for (const method of methods) {
      const metric = metricsFor(
        results.filter((result) => result.method === method && result.query === query),
        judgments.find((item) => item.query === normalized(query))?.relevant,
        topK,
      );
      row[`${method}_precision_at_${topK}`] = metric.precision;
      row[`${method}_recall_at_${topK}`] = metric.recall;
      row[`${method}_f1_at_${topK}`] = metric.f1;
      row[`${method}_ndcg_at_${topK}`] = metric.ndcg;
    }
    return row;
  });
}

export function ExperimentsPage() {
  const [config, setConfig] = useState<ExperimentExecutionConfig>(initialConfig);
  const [selectedRunId, setSelectedRunId] = useState("");
  const [selectedStoredCorpusId, setSelectedStoredCorpusId] = useState("");
  const [importedRun, setImportedRun] = useState<ArchivedExperimentRun>();
  const [results, setResults] = useState<ExperimentResult[]>([]);
  const [sweep, setSweep] = useState<SweepRow[]>([]);
  const [progress, setProgress] = useState(0);
  const [runAt, setRunAt] = useState<string>();
  const [activeCorpusId, setActiveCorpusId] = useState<string>();
  const [replayReady, setReplayReady] = useState(false);
  const [error, setError] = useState("");
  const runsQuery = useQuery({ queryKey: ["archived-experiment-runs"], queryFn: listArchivedExperimentRuns, staleTime: 30_000 });
  const storedCorporaQuery = useQuery({ queryKey: ["persisted-experiment-corpora"], queryFn: listPersistedCorpora, staleTime: 10_000 });
  const viewRunMutation = useMutation({ mutationFn: getArchivedExperimentRun });
  const importMutation = useMutation({ mutationFn: (runId: string) => importArchivedExperimentRun(runId, true) });
  const activateCorpusMutation = useMutation({ mutationFn: (corpusId: string) => activateExperimentCorpus(corpusId) });
  const reindexCorpusMutation = useMutation({ mutationFn: (corpusId: string) => reindexExperimentCorpus(corpusId) });
  const runMutation = useMutation({ mutationFn: runExperiment });
  const saveMutation = useMutation({ mutationFn: saveExperimentRun });
  const queries = queriesOf(config.queries);
  const judgments = useMemo(() => judgmentsOf(importedRun), [importedRun]);
  const summary = useMemo(() => summarize(results, config.methods, queries, judgments, config.topK), [results, config.methods, queries, judgments, config.topK]);
  const selectedCorpus = storedCorporaQuery.data?.corpora.find((corpus) => corpus.id === (config.corpusId || selectedStoredCorpusId));
  const lexicalMethod = results.find((result) => result.lexicalMethod)?.lexicalMethod || selectedCorpus?.lexical_method || (importedRun?.metadata?.lexical_method === "tfidf" ? "tfidf" : "bm25");
  const lexicalLabel = lexicalMethod === "tfidf" ? "TF-IDF" : "BM25";
  const effectiveSweep = sweep.length ? sweep : archivedSweepRows(importedRun);
  const bestSweep = effectiveSweep.length ? effectiveSweep.reduce((best, row) => row.pAtK[HYBRID_PROTOCOL_TOP_K] > best.pAtK[HYBRID_PROTOCOL_TOP_K] ? row : best) : undefined;

  function setNerWeight(value: number) {
    const nerWeight = Math.min(1, Math.max(0, Number(value.toFixed(2))));
    setConfig((current) => ({ ...current, nerWeight, bm25Weight: Number((1 - nerWeight).toFixed(2)) }));
  }

  function toggleMethod(method: ExperimentMethod) {
    setConfig((current) => {
      const methods = current.methods.includes(method) ? current.methods.filter((item) => item !== method) : [...current.methods, method];
      return { ...current, methods: methods.length ? methods : [method] };
    });
  }

  function applyImportedRun(run: ArchivedExperimentRun, canExecute = false) {
    const corpusId = corpusIdOf(run);
    setImportedRun(run);
    setConfig((current) => ({ ...current, name: `Execução — ${run.dataset}`, queries: (run.queries_data || []).map((item) => item.text), methods: [...METHODS], topK: run.top_k || 10, minScore: 0, corpusId, candidateDocumentIds: candidatePoolOf(run) }));
    setResults([]); setSweep([]); setProgress(0); setRunAt(undefined); setReplayReady(canExecute);
    setActiveCorpusId(corpusId);
  }

  async function viewRun() {
    if (!selectedRunId) return;
    setError("");
    try { applyImportedRun(await viewRunMutation.mutateAsync(selectedRunId)); }
    catch (exception) { setError(exception instanceof Error ? exception.message : "Não foi possível abrir o experimento salvo."); }
  }

  async function importRun() {
    if (!selectedRunId) return;
    setError("");
    try { applyImportedRun(await importMutation.mutateAsync(selectedRunId), true); }
    catch (exception) { setError(exception instanceof Error ? exception.message : "Não foi possível importar a execução."); }
  }

  async function activateStoredCorpus() {
    if (!selectedStoredCorpusId) return;
    setError("");
    try {
      const response = await activateCorpusMutation.mutateAsync(selectedStoredCorpusId);
      const corpus = response.activation;
      if (corpus.queries_data?.length && corpus.qrels_data?.length) {
        const activated: ArchivedExperimentRun = {
          id: `corpus/${corpus.corpus_id}`,
          dataset: corpus.dataset,
          queries: corpus.queries || corpus.queries_data.length,
          qrels: corpus.qrels || corpus.qrels_data.length,
          candidate_pool_size: corpus.candidate_pool_size || 0,
          ner_comparable: Boolean(corpus.ner_comparable),
          metrics: {},
          metadata: corpus.metadata,
          queries_data: corpus.queries_data,
          qrels_data: corpus.qrels_data,
        };
        setImportedRun(activated);
        setConfig((current) => ({ ...current, name: `Execução — ${corpus.dataset}`, queries: corpus.queries_data!.map((item) => item.text), methods: [...METHODS], topK: 10, minScore: 0, corpusId: corpus.corpus_id, candidateDocumentIds: candidatePoolOf(activated) }));
        setResults([]); setSweep([]); setProgress(0); setRunAt(undefined); setReplayReady(true);
        setActiveCorpusId(corpus.corpus_id);
      } else {
        setReplayReady(false);
        setError("O corpus foi ativado, mas não possui consultas e qrels associados para calcular métricas.");
      }
      await storedCorporaQuery.refetch();
    } catch (exception) {
      setError(exception instanceof Error ? exception.message : "Não foi possível ativar o corpus.");
    }
  }

  async function reindexStoredCorpus() {
    if (!selectedStoredCorpusId) return;
    setError("");
    try {
      await reindexCorpusMutation.mutateAsync(selectedStoredCorpusId);
      await storedCorporaQuery.refetch();
    } catch (exception) {
      setError(exception instanceof Error ? exception.message : "Não foi possível reindexar o corpus.");
    }
  }

  async function execute() {
    if (!replayReady || !config.corpusId || !queries.length) { setError("Use um corpus indexado ou importe o experimento antes de executar a comparação."); return; }
    setError(""); setSweep([]);
    try {
      setResults(await runMutation.mutateAsync({ ...config, queries }));
      setRunAt(new Date().toISOString());
    } catch (exception) {
      setError(exception instanceof Error ? exception.message : "Não foi possível executar a comparação.");
    }
  }

  async function executeSweep() {
    if (!replayReady || !config.corpusId || !queries.length) { setError("Use um corpus indexado ou importe o experimento antes de iniciar o sweep."); return; }
    setError(""); setSweep([]); setProgress(0);
    try {
      const collected: SweepRow[] = [];
      for (let index = 0; index < HYBRID_PROTOCOL_WEIGHTS.length; index += 1) {
        const nerWeight = HYBRID_PROTOCOL_WEIGHTS[index];
        const bm25Weight = Number((1 - nerWeight).toFixed(2));
        const response = await runMutation.mutateAsync({
          ...config,
          queries,
          methods: ["hybrid"],
          topK: HYBRID_PROTOCOL_TOP_K,
          minScore: HYBRID_PROTOCOL_MIN_SCORE,
          nerWeight,
          bm25Weight,
        });
        collected.push({ nerWeight, bm25Weight, ...sweepMetrics(response, queries, judgments, HYBRID_PROTOCOL_TOP_K) });
        setSweep([...collected]); setProgress(Math.round(((index + 1) / HYBRID_PROTOCOL_WEIGHTS.length) * 100));
      }
    } catch (exception) {
      setError(exception instanceof Error ? exception.message : "Não foi possível executar o sweep.");
    }
  }

  async function saveRun() {
    if (!results.length) return;
    setError("");
    try {
      const queriesData = importedRun?.queries_data?.length
        ? importedRun.queries_data
        : queries.map((text, index) => ({ query_id: `q${index + 1}`, text }));
      const saved = await saveMutation.mutateAsync({
        name: config.name,
        dataset: importedRun?.dataset || "BertIndex",
        corpus_id: activeCorpusId,
        top_k: config.topK,
        config: { ...config, queries: undefined },
        summary: summary.map((row) => ({ ...row })),
        per_query: perQueryMetrics(results, config.methods, queries, judgments, config.topK, queriesData),
        results: results.map((row) => ({ ...row })),
        sweep: sweep.map((row) => ({ ...row })),
        queries_data: queriesData,
        qrels_data: importedRun?.qrels_data || [],
        candidate_pool_size: importedRun?.candidate_pool_size || 0,
        ner_comparable: Boolean(importedRun?.ner_comparable),
      });
      setSelectedRunId(saved.id);
      setImportedRun((current) => current ? { ...current, id: saved.id, report: saved.report } : saved);
      await runsQuery.refetch();
    } catch (exception) {
      setError(exception instanceof Error ? exception.message : "Não foi possível salvar o experimento.");
    }
  }

  function exportJson() { downloadText("bertindex-experiment.json", JSON.stringify({ config, importedRun, results, summary, sweep, runAt }, null, 2)); }
  function exportCsv() {
    const header = ["dataset", "query", "method", "document_id", "rank", "score", "ner_score", "bm25_score"];
    const rows = results.map((row) => [importedRun?.dataset, row.query, row.method, row.documentId, row.rank, row.score, row.nerScore, row.bm25Score].map(csvCell).join(","));
    downloadText("bertindex-experiment.csv", [header.join(","), ...rows].join("\n"), "text/csv");
  }

  return <div className="space-y-5">
    <PageIntro eyebrow="Information Retrieval Lab" title="Experimentos" description={`Importe uma execução real, repita as consultas no mesmo protocolo e compare NER, ${lexicalLabel}, Hybrid e embeddings.`} action={<div className="flex gap-2"><Button size="sm" variant="outline" onClick={exportJson} disabled={!importedRun}><FileJson size={15} />JSON</Button><Button size="sm" variant="outline" onClick={exportCsv} disabled={!results.length}><Download size={15} />CSV</Button><Button size="sm" onClick={saveRun} disabled={!results.length || saveMutation.isPending}>{saveMutation.isPending ? "Salvando…" : "Salvar + relatório"}</Button></div>} />

    <div className="grid gap-5 xl:grid-cols-[minmax(0,1.05fr)_minmax(0,.95fr)]">
      <Card><CardContent className="space-y-5 p-5"><SectionTitle icon={<Database size={17} />} title="1. Corpus indexado" description="Catálogo único dos corpora persistidos. Ao ativar, somente índices ausentes são criados." /><div className="flex flex-col gap-2 sm:flex-row"><select className="min-w-0 flex-1 rounded-lg border border-border bg-background px-3 py-2 text-sm" value={selectedStoredCorpusId} onChange={(event) => setSelectedStoredCorpusId(event.target.value)}><option value="">Selecionar corpus indexado…</option>{(storedCorporaQuery.data?.corpora || []).map((corpus: PersistedCorpus) => <option key={corpus.id} value={corpus.id}>{corpus.active ? "● " : "○ "}{corpus.title} · {corpus.documents.toLocaleString("pt-BR")} documentos</option>)}</select><Button onClick={activateStoredCorpus} disabled={!selectedStoredCorpusId || activateCorpusMutation.isPending}>{activateCorpusMutation.isPending ? "Preparando…" : "Usar corpus"}</Button><Button variant="outline" onClick={reindexStoredCorpus} disabled={!selectedStoredCorpusId || reindexCorpusMutation.isPending}>{reindexCorpusMutation.isPending ? "Reindexando…" : "Reindexar"}</Button></div>{storedCorporaQuery.isLoading && <InlineNotice>Carregando corpora persistidos…</InlineNotice>}{storedCorporaQuery.isError && <InlineNotice tone="warning">A API não retornou o catálogo de corpora.</InlineNotice>}<p className="text-xs leading-5 text-muted-foreground">O corpus selecionado traz documentos, consultas, qrels e índices independentes para NER, BM25 e embeddings.</p></CardContent></Card>
      <Card><CardContent className="space-y-5 p-5"><SectionTitle icon={<History size={17} />} title="2. Experimentos salvos" description="Abra métricas e gráficos arquivados sem executar buscas. Importe somente para repetir o protocolo." /><div className="flex flex-col gap-2 sm:flex-row"><select className="min-w-0 flex-1 rounded-lg border border-border bg-background px-3 py-2 text-sm" value={selectedRunId} onChange={(event) => setSelectedRunId(event.target.value)}><option value="">Selecionar experimento salvo…</option>{(runsQuery.data?.runs || []).map((run) => <option key={run.id} value={run.id}>{run.date} {run.time} · {run.dataset}</option>)}</select><Button variant="outline" onClick={viewRun} disabled={!selectedRunId || viewRunMutation.isPending}>{viewRunMutation.isPending ? "Abrindo…" : "Ver gráficos"}</Button><Button onClick={importRun} disabled={!selectedRunId || importMutation.isPending}>{importMutation.isPending ? "Importando…" : "Importar"}</Button></div>{runsQuery.isLoading && <InlineNotice>Carregando experimentos arquivados…</InlineNotice>}{runsQuery.isError && <InlineNotice tone="warning">A API não retornou os experimentos salvos.</InlineNotice>}<p className="text-xs leading-5 text-muted-foreground">“Ver gráficos” apenas lê o resultado persistido. “Importar” ativa o corpus correspondente para permitir uma nova execução.</p></CardContent></Card>
    <Card><CardContent className="space-y-5 p-5"><SectionTitle icon={<SlidersHorizontal size={17} />} title="Protocolo do run" description="Parâmetros usados na comparação atual." /><Field label="Nome"><Input value={config.name} onChange={(event) => setConfig({ ...config, name: event.target.value })} /></Field><div className="grid gap-3 sm:grid-cols-3"><Field label="Top-K"><Input type="number" min={1} max={1000} value={config.topK} onChange={(event) => setConfig({ ...config, topK: Number(event.target.value) })} /></Field><Field label="Min score"><Input type="number" min={0} max={1} step={0.01} value={config.minScore} onChange={(event) => setConfig({ ...config, minScore: Number(event.target.value) })} /></Field><Field label="NER threshold"><Input type="number" min={0} max={100} value={config.nerThreshold} onChange={(event) => setConfig({ ...config, nerThreshold: Number(event.target.value) })} /></Field></div><div><span className="mb-2 block text-xs font-medium text-muted-foreground">Métodos comparados</span><div className="grid grid-cols-2 gap-2 sm:grid-cols-4">{METHODS.map((method) => <button key={method} type="button" onClick={() => toggleMethod(method)} className={`rounded-lg border px-2 py-2 text-xs transition ${config.methods.includes(method) ? "border-primary/60 bg-primary/10 text-indigo-200" : "border-border text-muted-foreground hover:bg-accent"}`}><span className="mr-1.5 inline-flex align-middle">{config.methods.includes(method) ? <Check size={13} /> : "○"}</span>{method === "bm25" ? lexicalLabel : LABELS[method]}</button>)}</div><p className="mt-2 text-xs text-muted-foreground">Todos os métodos consultam o corpus inteiro. Para reproduzir um resultado do sweep completo, use o mesmo corpus, Top-K 10, min score 0, threshold e pesos vencedores; deixar somente <strong>Hybrid</strong> marcado reduz a comparação à configuração reproduzida.</p></div>{config.methods.includes("hybrid") && <div className="rounded-xl border border-border bg-background/40 p-3"><div className="mb-3 flex items-center justify-between"><span className="text-sm font-medium">Pesos do Hybrid ({lexicalLabel})</span><Badge variant="purple">{config.nerWeight.toFixed(2)} + {config.bm25Weight.toFixed(2)} = 1.00</Badge></div><label className="block text-xs text-muted-foreground">NER: {config.nerWeight.toFixed(2)}<input className="mt-2 w-full accent-cyan-300" type="range" min={0} max={1} step={0.01} value={config.nerWeight} onChange={(event) => setNerWeight(Number(event.target.value))} /></label><label className="mt-3 block text-xs text-muted-foreground">{lexicalLabel}: {config.bm25Weight.toFixed(2)}<input className="mt-2 w-full accent-violet-400" type="range" min={0} max={1} step={0.01} value={config.bm25Weight} onChange={(event) => setNerWeight(1 - Number(event.target.value))} /></label></div>}</CardContent></Card>
    </div>

    <Card><CardContent className="space-y-4 p-5"><SectionTitle icon={<FlaskConical size={17} />} title="Consultas importadas" description="Uma consulta por linha. O conteúdo é preenchido automaticamente pelo benchmark selecionado." /><Textarea className="min-h-36 font-mono text-xs" value={config.queries.join("\n")} onChange={(event) => setConfig({ ...config, queries: event.target.value.split("\n") })} placeholder="Importe uma execução para carregar as consultas." /><div className="flex flex-wrap items-center justify-between gap-3"><span className="text-xs text-muted-foreground">{queries.length} consultas prontas · {judgments.length} consultas anotadas</span><div className="flex gap-2"><Button variant="outline" onClick={executeSweep} disabled={runMutation.isPending || !replayReady || !config.corpusId || !queries.length}><TrendingUp size={15} />{progress ? `Sweep ${progress}%` : "Sweep de pesos"}</Button><Button onClick={execute} disabled={runMutation.isPending || !replayReady || !config.corpusId || !queries.length}>{runMutation.isPending ? "Executando…" : "Executar comparação"}<Play size={15} /></Button></div></div><p className="text-xs text-muted-foreground">O sweep de pesos usa exclusivamente Hybrid, corpus fixado, Top-K 10, min score 0, NER de 10% a 50% e escolhe a melhor configuração por P@10.</p>{error && <InlineNotice tone="warning">{error}</InlineNotice>}</CardContent></Card>

    <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4"><Stat label="Status" value={runAt ? "Executado" : replayReady ? "Pronto" : "Visualização"} detail={runAt ? new Date(runAt).toLocaleString("pt-BR") : replayReady ? "Aguardando comparação" : "Resultados salvos"} /><Stat label="Resultados" value={String(results.length)} detail={`Top-K ${config.topK}`} /><Stat label={`P@${config.topK} médio`} value={summary.length ? average(summary, "precision").toFixed(4) : "—"} detail="média macro dos métodos" /><Stat label="Melhor P@10 do sweep" value={bestSweep ? bestSweep.pAtK[HYBRID_PROTOCOL_TOP_K].toFixed(4) : "—"} detail={bestSweep ? `NER ${bestSweep.nerWeight.toFixed(2)} · BM25 ${bestSweep.bm25Weight.toFixed(2)}` : "Sweep ainda não executado"} /></div>
    {importedRun && <ArchivedMetrics run={importedRun} />}
    <ComparisonTable rows={summary} topK={config.topK} lexicalLabel={lexicalLabel} />
    <Charts summary={summary} sweep={effectiveSweep} archivedRun={importedRun} results={results} queries={queries} judgments={judgments} topK={config.topK} lexicalLabel={lexicalLabel} />
    <SweepTable rows={effectiveSweep} archived={!sweep.length && Boolean(importedRun)} lexicalLabel={lexicalLabel} />
    {importedRun?.report && <Card><CardContent className="p-5"><SectionTitle icon={<FileJson size={17} />} title="Relatório arquivado" description="Markdown produzido junto aos resultados e disponível na pasta de relatórios da execução." /><pre className="mt-5 max-h-96 overflow-auto whitespace-pre-wrap rounded-lg border border-border bg-background/50 p-4 text-xs leading-5 text-muted-foreground">{importedRun.report}</pre></CardContent></Card>}
  </div>;
}

function ArchivedMetrics({ run }: { run: ArchivedExperimentRun }) {
  const k = String(run.top_k || 10);
  const description = run.date ? `Valores registrados em ${run.date} ${run.time}.` : "Corpus ativado; execute a comparação para calcular as métricas.";
  return <Card><CardContent className="p-5"><div className="mb-4 flex items-center justify-between"><SectionTitle icon={<Gauge size={17} />} title="Resultado arquivado" description={description} /><Badge variant={run.ner_comparable ? "success" : "warning"}>{run.ner_comparable ? "Pool comparável" : "Revisar índices"}</Badge></div><div className="overflow-x-auto"><table className="w-full min-w-[760px] text-left text-sm"><thead className="border-b border-border text-xs text-muted-foreground"><tr><th className="px-3 py-3">Método</th><th className="px-3 py-3">P@{k}</th><th className="px-3 py-3">Recall@{k}</th><th className="px-3 py-3">F1@{k}</th><th className="px-3 py-3">nDCG@{k}</th></tr></thead><tbody>{METHODS.map((method) => <tr key={method} className="border-b border-border/60"><td className="px-3 py-3 font-medium">{LABELS[method]}</td><td className="px-3 py-3 font-mono">{storedMetric(run, method, k, "precision_at_k")}</td><td className="px-3 py-3 font-mono">{storedMetric(run, method, k, "recall_at_k")}</td><td className="px-3 py-3 font-mono">{storedMetric(run, method, k, "f1_at_k")}</td><td className="px-3 py-3 font-mono">{storedMetric(run, method, k, "ndcg_at_k")}</td></tr>)}</tbody></table></div></CardContent></Card>;
}

function storedMetric(run: ArchivedExperimentRun, method: string, k: string, key: string) {
  const value = run.metrics?.[method]?.[k]?.[key];
  return value == null ? "—" : Number(value).toFixed(4);
}

function ComparisonTable({ rows, topK, lexicalLabel }: { rows: MetricRow[]; topK: number; lexicalLabel: string }) {
  return <Card><CardContent className="p-5"><div className="mb-4 flex items-center gap-2"><Table2 size={17} className="text-indigo-300" /><div><h2 className="font-semibold">Comparação de modelos</h2><p className="text-xs text-muted-foreground">P@1, P@3, P@5 e P@10 são sempre calculados. O protocolo de seleção do Hybrid usa P@10, Top-K 10 e o corpus inteiro.</p></div></div>{rows.some((row) => row.retrieved) ? <div className="overflow-x-auto"><table className="w-full min-w-[900px] text-left text-sm"><thead className="border-b border-border text-xs text-muted-foreground"><tr><th className="px-3 py-3">Método</th><th className="px-3 py-3">Docs</th>{EVALUATION_KS.map((k) => <th key={k} className="px-3 py-3">P@{k}</th>)}<th className="px-3 py-3">Média P@K</th><th className="px-3 py-3">Recall@{topK}</th><th className="px-3 py-3">F1@{topK}</th><th className="px-3 py-3">nDCG@{topK}</th></tr></thead><tbody>{rows.map((row) => <tr key={row.method} className="border-b border-border/60"><td className="px-3 py-3 font-medium">{displayLabel(row.method, lexicalLabel)}</td><td className="px-3 py-3 text-muted-foreground">{row.retrieved}</td>{EVALUATION_KS.map((k) => <td key={k} className={`px-3 py-3 font-mono ${k === HYBRID_PROTOCOL_TOP_K ? "text-cyan-300" : ""}`}>{row.pAtK[k].toFixed(4)}</td>)}<td className="px-3 py-3 font-mono">{row.meanPAtK.toFixed(4)}</td><td className="px-3 py-3 font-mono">{row.recall.toFixed(4)}</td><td className="px-3 py-3 font-mono">{row.f1.toFixed(4)}</td><td className="px-3 py-3 font-mono">{row.ndcg.toFixed(4)}</td></tr>)}</tbody></table></div> : <InlineNotice>Execute uma comparação para preencher as métricas recalculadas.</InlineNotice>}</CardContent></Card>;
}

function Charts({ summary, sweep, archivedRun, results, queries, judgments, topK, lexicalLabel }: { summary: MetricRow[]; sweep: SweepRow[]; archivedRun?: ArchivedExperimentRun; results: ExperimentResult[]; queries: string[]; judgments: Judgment[]; topK: number; lexicalLabel: string }) {
  const hasRecalculated = summary.some((row) => row.retrieved > 0);
  const metricsAt = (method: ExperimentMethod) => {
    const recalculated = summary.find((row) => row.method === method);
    if (hasRecalculated && recalculated) return recalculated;
    const values = archivedRun?.metrics?.[method]?.[String(archivedRun.top_k || topK)];
    return {
      method,
      retrieved: 0,
      precision: Number(values?.precision_at_k || 0),
      recall: Number(values?.recall_at_k || 0),
      f1: Number(values?.f1_at_k || 0),
      ndcg: Number(values?.ndcg_at_k || 0),
    };
  };
  const methodMetrics = METHODS.map(metricsAt);
  const barData = methodMetrics.map((row) => ({ method: displayLabel(row.method, lexicalLabel), precision: row.precision, recall: row.recall, f1: row.f1, ndcg: row.ndcg }));
  const radarData = [
    { metric: "Precision", ...Object.fromEntries(methodMetrics.map((row) => [displayLabel(row.method, lexicalLabel), row.precision])) },
    { metric: "Recall", ...Object.fromEntries(methodMetrics.map((row) => [displayLabel(row.method, lexicalLabel), row.recall])) },
    { metric: "F1", ...Object.fromEntries(methodMetrics.map((row) => [displayLabel(row.method, lexicalLabel), row.f1])) },
    { metric: "nDCG", ...Object.fromEntries(methodMetrics.map((row) => [displayLabel(row.method, lexicalLabel), row.ndcg])) },
  ];
  const pAtKData = [1, 3, 5, 10].map((k) => ({
    k: `@${k}`,
    ...Object.fromEntries(METHODS.map((method) => {
      if (hasRecalculated) {
        return [displayLabel(method, lexicalLabel), pAtKSummary(results, method, queries, judgments).pAtK[k]];
      }
      return [displayLabel(method, lexicalLabel), Number(archivedRun?.metrics?.[method]?.[String(k)]?.precision_at_k || 0)];
    })),
  }));
  const liveQueryData = queries.slice(0, 40).map((query, index) => ({
    query: `Q${index + 1}`,
    ...Object.fromEntries(METHODS.map((method) => [displayLabel(method, lexicalLabel), metricsFor(results.filter((row) => row.method === method && row.query === query), judgments.find((item) => item.query === normalized(query))?.relevant, topK).ndcg])),
  }));
  const archivedQueryData = (archivedRun?.per_query || []).slice(0, 40).map((row, index) => ({
    query: `Q${index + 1}`,
    ...Object.fromEntries(METHODS.map((method) => [
      displayLabel(method, lexicalLabel),
      Number(row[`${method}_ndcg_at_${archivedRun?.top_k || topK}`] || 0),
    ])),
  }));
  const queryData = results.length ? liveQueryData : archivedQueryData;
  type ScoreBin = { range: string; NER: number; BM25: number; Hybrid: number; Embeddings: number };
  const scoreBins: ScoreBin[] = Array.from({ length: 5 }, (_, index) => ({ range: `${(index / 5).toFixed(1)}–${((index + 1) / 5).toFixed(1)}`, NER: 0, BM25: 0, Hybrid: 0, Embeddings: 0 }));
  for (const result of results) {
    const bin = Math.min(4, Math.max(0, Math.floor(result.score * 5)));
    const label = LABELS[result.method as ExperimentMethod];
    if (label) scoreBins[bin][label as keyof Omit<ScoreBin, "range">] += 1;
  }
  const colors: Record<string, string> = { NER: "#22d3ee", [lexicalLabel]: "#a78bfa", Hybrid: "#fbbf24", Embeddings: "#34d399" };
  const dataSource = hasRecalculated ? "run recalculado" : archivedRun ? "resultado arquivado" : "aguardando dados";

  return <div className="grid gap-5 lg:grid-cols-2">
    <ChartCard title="Métricas médias" description={`Precision, Recall, F1 e nDCG do ${dataSource}.`} icon={<BarChart3 size={17} />}><BarChart data={barData} margin={{ left: -20, right: 10 }}><Grid /><XAxis dataKey="method" /><YAxis domain={[0, 1]} /><Tooltip contentStyle={tooltipStyle} /><Legend /><Bar dataKey="precision" name="Precision" fill="#818cf8" /><Bar dataKey="recall" name="Recall" fill="#34d399" /><Bar dataKey="f1" name="F1" fill="#fbbf24" /><Bar dataKey="ndcg" name="nDCG" fill="#22d3ee" /></BarChart></ChartCard>
    <ChartCard title="Perfil dos métodos" description="Visão radar das quatro métricas na mesma escala." icon={<Gauge size={17} />}><RadarChart data={radarData}><PolarGrid stroke="hsl(222 16% 25%)" /><PolarAngleAxis dataKey="metric" tick={{ fill: "hsl(220 10% 72%)", fontSize: 11 }} /><PolarRadiusAxis domain={[0, 1]} tick={false} axisLine={false} /><Tooltip contentStyle={tooltipStyle} />{METHODS.map((method) => <Radar key={method} dataKey={displayLabel(method, lexicalLabel)} stroke={colors[displayLabel(method, lexicalLabel)]} fill={colors[displayLabel(method, lexicalLabel)]} fillOpacity={0.08} />)}<Legend /></RadarChart></ChartCard>
    <ChartCard title="Precision por profundidade" description={`P@1, P@3, P@5 e P@10 do ${hasRecalculated ? "run atual" : "experimento salvo"}.`} icon={<TrendingUp size={17} />} empty={!archivedRun && !hasRecalculated}><LineChart data={pAtKData} margin={{ left: -20, right: 10 }}><Grid /><XAxis dataKey="k" /><YAxis domain={[0, 1]} /><Tooltip contentStyle={tooltipStyle} /><Legend />{METHODS.map((method) => <Line key={method} type="monotone" dataKey={displayLabel(method, lexicalLabel)} stroke={colors[displayLabel(method, lexicalLabel)]} strokeWidth={2} dot={{ r: 3 }} />)}</LineChart></ChartCard>
    <ChartCard title="Efeito dos pesos" description="Sweep Hybrid padronizado: P@10 é a métrica de seleção." icon={<SlidersHorizontal size={17} />} empty={!sweep.length}><LineChart data={sweep.map((row) => ({ ...row, pAt10: row.pAtK[HYBRID_PROTOCOL_TOP_K] }))} margin={{ left: -20, right: 10 }}><Grid /><XAxis dataKey="nerWeight" tickFormatter={(value) => Number(value).toFixed(1)} /><YAxis domain={[0, 1]} /><Tooltip contentStyle={tooltipStyle} /><Legend /><Line type="monotone" dataKey="pAt10" name="P@10" stroke="#22d3ee" strokeWidth={2} dot={{ r: 3 }} /></LineChart></ChartCard>
    <ChartCard title="nDCG por consulta" description="Até 40 consultas; usa dados salvos quando não houver uma nova execução." icon={<TrendingUp size={17} />} empty={!queryData.length}><LineChart data={queryData} margin={{ left: -20, right: 10 }}><Grid /><XAxis dataKey="query" interval="preserveStartEnd" /><YAxis domain={[0, 1]} /><Tooltip contentStyle={tooltipStyle} /><Legend />{METHODS.map((method) => <Line key={method} type="monotone" dataKey={displayLabel(method, lexicalLabel)} stroke={colors[displayLabel(method, lexicalLabel)]} strokeWidth={2} dot={false} />)}</LineChart></ChartCard>
    <ChartCard title="Distribuição de scores" description="Quantidade de resultados em cada faixa de score do run recalculado." icon={<BarChart3 size={17} />} empty={!results.length}><AreaChart data={scoreBins} margin={{ left: -20, right: 10 }}><Grid /><XAxis dataKey="range" /><YAxis allowDecimals={false} /><Tooltip contentStyle={tooltipStyle} /><Legend />{METHODS.map((method) => <Area key={method} type="monotone" dataKey={displayLabel(method, lexicalLabel)} stackId="scores" stroke={colors[displayLabel(method, lexicalLabel)]} fill={colors[displayLabel(method, lexicalLabel)]} fillOpacity={0.32} />)}</AreaChart></ChartCard>
  </div>;
}

function ChartCard({ title, description, icon, empty, children }: { title: string; description: string; icon: React.ReactNode; empty?: boolean; children: React.ReactElement }) {
  return <Card><CardContent className="p-5"><SectionTitle icon={icon} title={title} description={description} /><div className="mt-5 h-72">{empty ? <InlineNotice>Execute ou importe dados compatíveis para visualizar este gráfico.</InlineNotice> : <ResponsiveContainer width="100%" height="100%">{children}</ResponsiveContainer>}</div></CardContent></Card>;
}

function Grid() { return <CartesianGrid stroke="hsl(222 16% 19%)" strokeDasharray="3 3" vertical={false} />; }

function SweepTable({ rows, archived, lexicalLabel }: { rows: SweepRow[]; archived: boolean; lexicalLabel: string }) {
  if (!rows.length) return null;
  const best = rows.reduce((current, row) => row.pAtK[HYBRID_PROTOCOL_TOP_K] > current.pAtK[HYBRID_PROTOCOL_TOP_K] ? row : current);
  return <Card><CardContent className="p-5"><div className="mb-4 flex items-center gap-2"><SlidersHorizontal size={17} className="text-indigo-300" /><div><h2 className="font-semibold">Sweep de pesos híbridos</h2><p className="text-xs text-muted-foreground">{archived ? "Valores carregados do experimento salvo." : "Valores calculados na execução atual."} P@1, P@3, P@5 e P@10 são registrados; a melhor configuração é destacada por P@10.</p></div></div><div className="overflow-x-auto"><table className="w-full min-w-[880px] text-left text-sm"><thead className="border-b border-border text-xs text-muted-foreground"><tr><th className="px-3 py-3">NER</th><th className="px-3 py-3">{lexicalLabel}</th>{EVALUATION_KS.map((k) => <th key={k} className="px-3 py-3">P@{k}</th>)}<th className="px-3 py-3">Média P@K</th><th className="px-3 py-3">Recall@10</th><th className="px-3 py-3">F1@10</th><th className="px-3 py-3">nDCG@10</th></tr></thead><tbody>{rows.map((row) => <tr key={`${row.nerWeight}-${row.bm25Weight}`} className={`border-b border-border/60 ${row === best ? "bg-emerald-400/5" : ""}`}><td className="px-3 py-3 font-mono text-cyan-300">{row.nerWeight.toFixed(2)}</td><td className="px-3 py-3 font-mono text-violet-300">{row.bm25Weight.toFixed(2)}</td>{EVALUATION_KS.map((k) => <td key={k} className={`px-3 py-3 font-mono ${k === HYBRID_PROTOCOL_TOP_K ? "text-cyan-300" : ""}`}>{row.pAtK[k].toFixed(4)}{k === HYBRID_PROTOCOL_TOP_K && row === best && <Badge className="ml-2" variant="success">melhor</Badge>}</td>)}<td className="px-3 py-3 font-mono">{row.meanPAtK.toFixed(4)}</td><td className="px-3 py-3 font-mono">{row.recall.toFixed(4)}</td><td className="px-3 py-3 font-mono">{row.f1.toFixed(4)}</td><td className="px-3 py-3 font-mono">{row.ndcg.toFixed(4)}</td></tr>)}</tbody></table></div></CardContent></Card>;
}

function average(rows: MetricRow[], key: keyof Pick<MetricRow, "precision" | "recall" | "f1" | "ndcg">) { return rows.length ? rows.reduce((sum, row) => sum + row[key], 0) / rows.length : 0; }

function SectionTitle({ icon, title, description }: { icon: React.ReactNode; title: string; description: string }) { return <div className="flex items-start gap-3"><div className="rounded-lg bg-indigo-400/10 p-2 text-indigo-300">{icon}</div><div><h2 className="font-semibold">{title}</h2><p className="mt-1 text-xs leading-5 text-muted-foreground">{description}</p></div></div>; }
function Field({ label, children }: { label: string; children: React.ReactNode }) { return <label className="block"><span className="mb-1.5 block text-xs font-medium text-muted-foreground">{label}</span>{children}</label>; }
function Stat({ label, value, detail }: { label: string; value: string; detail?: string }) { return <div className="rounded-xl border border-border bg-background/35 p-3"><div className="text-[11px] text-muted-foreground">{label}</div><div className="mt-1 truncate text-lg font-semibold" title={value}>{value}</div>{detail && <div className="mt-1 truncate text-[11px] text-muted-foreground" title={detail}>{detail}</div>}</div>; }
function InlineNotice({ children, tone = "neutral" }: { children: React.ReactNode; tone?: "neutral" | "warning" }) { return <div className={`flex items-center gap-2 rounded-lg border p-3 text-xs leading-5 ${tone === "warning" ? "border-amber-400/20 bg-amber-400/5 text-amber-200" : "border-dashed border-border text-muted-foreground"}`}><Info size={15} />{children}</div>; }
const tooltipStyle = { background: "hsl(222 20% 10%)", border: "1px solid hsl(222 16% 19%)", borderRadius: 10, color: "#fff" };
