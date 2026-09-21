import { useMemo, useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import {
  BarChart3, Check, Download, FileJson, FlaskConical, Gauge, History, Info,
  Play, SlidersHorizontal, Table2, TrendingUp,
} from "lucide-react";
import {
  Bar, BarChart, CartesianGrid, Line, LineChart, Legend, ResponsiveContainer,
  Tooltip, XAxis, YAxis,
} from "recharts";
import { PageIntro } from "../components/page-intro";
import { Badge } from "../components/ui/badge";
import { Button } from "../components/ui/button";
import { Card, CardContent } from "../components/ui/card";
import { Input } from "../components/ui/input";
import { Textarea } from "../components/ui/textarea";
import { downloadText } from "../lib/utils";
import {
  importArchivedExperimentRun,
  listArchivedExperimentRuns,
  runExperiment,
  type ArchivedExperimentRun,
  type ExperimentExecutionConfig,
  type ExperimentMethod,
} from "../api/experiments";
import type { ExperimentResult } from "../types";

const METHODS: ExperimentMethod[] = ["ner", "tfidf", "hybrid", "embeddings"];
const LABELS: Record<ExperimentMethod, string> = { ner: "NER", tfidf: "TF-IDF", hybrid: "Hybrid", embeddings: "Embeddings" };

interface Judgment { query: string; relevant: Set<string> }
interface MetricRow { method: ExperimentMethod; retrieved: number; precision: number; recall: number; f1: number; ndcg: number }
interface SweepRow { nerWeight: number; tfidfWeight: number; precision: number; recall: number; f1: number; ndcg: number }

const initialConfig: ExperimentExecutionConfig = {
  name: "Comparação BertIndex", queries: [], methods: [...METHODS], topK: 10,
  nerWeight: 0.5, tfidfWeight: 0.5, minScore: 0, nerThreshold: 90,
};

function normalized(value: string) { return value.trim().toLocaleLowerCase(); }
function queriesOf(values: string[]) { return values.map((value) => value.trim()).filter(Boolean); }

function candidatePoolOf(run?: ArchivedExperimentRun) {
  const values = run?.metadata?.ner_document_ids;
  return Array.isArray(values) ? values.map(String) : [];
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
  const precision = hits / k;
  const recall = relevant.size ? hits / relevant.size : 0;
  const f1 = precision + recall ? (2 * precision * recall) / (precision + recall) : 0;
  const dcg = ranked.reduce((sum, row, index) => sum + (relevant.has(row.documentId) ? 1 / Math.log2(index + 2) : 0), 0);
  const idealHits = Math.min(relevant.size, k);
  const idcg = Array.from({ length: idealHits }, (_, index) => 1 / Math.log2(index + 2)).reduce((sum, value) => sum + value, 0);
  return { precision, recall, f1, ndcg: idcg ? dcg / idcg : 0 };
}

function summarize(results: ExperimentResult[], methods: ExperimentMethod[], queries: string[], judgments: Judgment[], topK: number): MetricRow[] {
  return methods.map((method) => {
    const methodRows = results.filter((row) => row.method === method);
    const values = queries.map((query) => metricsFor(methodRows.filter((row) => row.query === query), judgments.find((item) => item.query === normalized(query))?.relevant, topK));
    const average = (key: keyof typeof values[number]) => values.length ? values.reduce((sum, value) => sum + value[key], 0) / values.length : 0;
    return { method, retrieved: methodRows.length, precision: average("precision"), recall: average("recall"), f1: average("f1"), ndcg: average("ndcg") };
  });
}

function sweepMetrics(results: ExperimentResult[], queries: string[], judgments: Judgment[], topK: number): Omit<SweepRow, "nerWeight" | "tfidfWeight"> {
  const values = queries.map((query) => metricsFor(results.filter((row) => row.method === "hybrid" && row.query === query), judgments.find((item) => item.query === normalized(query))?.relevant, topK));
  const average = (key: keyof typeof values[number]) => values.length ? values.reduce((sum, value) => sum + value[key], 0) / values.length : 0;
  return { precision: average("precision"), recall: average("recall"), f1: average("f1"), ndcg: average("ndcg") };
}

function csvCell(value: unknown) { return `"${String(value ?? "").replaceAll('"', '""')}"`; }

export function ExperimentsPage() {
  const [config, setConfig] = useState<ExperimentExecutionConfig>(initialConfig);
  const [selectedRunId, setSelectedRunId] = useState("");
  const [importedRun, setImportedRun] = useState<ArchivedExperimentRun>();
  const [results, setResults] = useState<ExperimentResult[]>([]);
  const [sweep, setSweep] = useState<SweepRow[]>([]);
  const [sweepStart, setSweepStart] = useState(0);
  const [sweepEnd, setSweepEnd] = useState(1);
  const [sweepStep, setSweepStep] = useState(0.1);
  const [progress, setProgress] = useState(0);
  const [runAt, setRunAt] = useState<string>();
  const [error, setError] = useState("");
  const runsQuery = useQuery({ queryKey: ["archived-experiment-runs"], queryFn: listArchivedExperimentRuns, staleTime: 30_000 });
  const importMutation = useMutation({ mutationFn: (runId: string) => importArchivedExperimentRun(runId, true) });
  const runMutation = useMutation({ mutationFn: runExperiment });
  const queries = queriesOf(config.queries);
  const judgments = useMemo(() => judgmentsOf(importedRun), [importedRun]);
  const summary = useMemo(() => summarize(results, config.methods, queries, judgments, config.topK), [results, config.methods, queries, judgments, config.topK]);
  const bestSweep = sweep.length ? sweep.reduce((best, row) => row.f1 > best.f1 ? row : best) : undefined;

  function setNerWeight(value: number) {
    const nerWeight = Math.min(1, Math.max(0, Number(value.toFixed(2))));
    setConfig((current) => ({ ...current, nerWeight, tfidfWeight: Number((1 - nerWeight).toFixed(2)) }));
  }

  function toggleMethod(method: ExperimentMethod) {
    setConfig((current) => {
      const methods = current.methods.includes(method) ? current.methods.filter((item) => item !== method) : [...current.methods, method];
      return { ...current, methods: methods.length ? methods : [method] };
    });
  }

  async function importRun() {
    if (!selectedRunId) return;
    setError("");
    try {
      const run = await importMutation.mutateAsync(selectedRunId);
      setImportedRun(run);
      setConfig((current) => ({ ...current, name: `Execução — ${run.dataset}`, queries: (run.queries_data || []).map((item) => item.text), topK: run.top_k || 10, minScore: 0, candidateDocumentIds: candidatePoolOf(run) }));
      setResults([]); setSweep([]); setProgress(0); setRunAt(undefined);
    } catch (exception) {
      setError(exception instanceof Error ? exception.message : "Não foi possível importar a execução.");
    }
  }

  async function execute() {
    if (!queries.length) { setError("Importe uma execução antes de pesquisar."); return; }
    setError(""); setSweep([]);
    try {
      setResults(await runMutation.mutateAsync({ ...config, queries }));
      setRunAt(new Date().toISOString());
    } catch (exception) {
      setError(exception instanceof Error ? exception.message : "Não foi possível executar a comparação.");
    }
  }

  async function executeSweep() {
    if (!queries.length) { setError("Importe uma execução antes de iniciar o sweep."); return; }
    setError(""); setSweep([]); setProgress(0);
    const start = Math.min(sweepStart, sweepEnd); const end = Math.max(sweepStart, sweepEnd); const step = Math.max(0.01, sweepStep);
    const weights: number[] = [];
    for (let weight = start; weight <= end + 0.0001; weight += step) weights.push(Number(Math.min(weight, end).toFixed(2)));
    try {
      const collected: SweepRow[] = [];
      for (let index = 0; index < weights.length; index += 1) {
        const nerWeight = weights[index];
        const response = await runMutation.mutateAsync({ ...config, queries, methods: ["hybrid"], nerWeight, tfidfWeight: Number((1 - nerWeight).toFixed(2)) });
        collected.push({ nerWeight, tfidfWeight: Number((1 - nerWeight).toFixed(2)), ...sweepMetrics(response, queries, judgments, config.topK) });
        setSweep([...collected]); setProgress(Math.round(((index + 1) / weights.length) * 100));
      }
    } catch (exception) {
      setError(exception instanceof Error ? exception.message : "Não foi possível executar o sweep.");
    }
  }

  function exportJson() { downloadText("bertindex-experiment.json", JSON.stringify({ config, importedRun, results, summary, sweep, runAt }, null, 2)); }
  function exportCsv() {
    const header = ["dataset", "query", "method", "document_id", "rank", "score", "ner_score", "tfidf_score"];
    const rows = results.map((row) => [importedRun?.dataset, row.query, row.method, row.documentId, row.rank, row.score, row.nerScore, row.tfidfScore].map(csvCell).join(","));
    downloadText("bertindex-experiment.csv", [header.join(","), ...rows].join("\n"), "text/csv");
  }

  return <div className="space-y-5">
    <PageIntro eyebrow="Information Retrieval Lab" title="Experimentos" description="Importe uma execução real, repita as consultas no mesmo protocolo e compare NER, TF-IDF, Hybrid e embeddings." action={<div className="flex gap-2"><Button size="sm" variant="outline" onClick={exportJson} disabled={!importedRun}><FileJson size={15} />JSON</Button><Button size="sm" variant="outline" onClick={exportCsv} disabled={!results.length}><Download size={15} />CSV</Button></div>} />

    <div className="grid gap-5 xl:grid-cols-[minmax(0,1.05fr)_minmax(0,.95fr)]">
      <Card><CardContent className="space-y-5 p-5"><SectionTitle icon={<History size={17} />} title="Execução de referência" description="Selecione um benchmark arquivado. A importação ativa automaticamente o corpus e os três índices correspondentes." /><div className="flex gap-2"><select className="min-w-0 flex-1 rounded-lg border border-border bg-background px-3 text-sm" value={selectedRunId} onChange={(event) => setSelectedRunId(event.target.value)}><option value="">Selecionar execução…</option>{(runsQuery.data?.runs || []).map((run) => <option key={run.id} value={run.id}>{run.date} {run.time} · {run.dataset}</option>)}</select><Button onClick={importRun} disabled={!selectedRunId || importMutation.isPending}>{importMutation.isPending ? "Ativando índices…" : "Importar e ativar"}</Button></div>{runsQuery.isLoading && <InlineNotice>Carregando execuções arquivadas…</InlineNotice>}{runsQuery.isError && <InlineNotice tone="warning">A API não retornou o catálogo de experimentos.</InlineNotice>}{importedRun ? <div className="grid gap-3 sm:grid-cols-4"><Stat label="Dataset" value={importedRun.dataset} /><Stat label="Consultas" value={String(queries.length)} /><Stat label="Qrels" value={String(importedRun.qrels)} /><Stat label="Pool comum" value={String(importedRun.candidate_pool_size)} /></div> : <InlineNotice>Importe Quati ou DBpedia-Entity para ativar o teste completo.</InlineNotice>}<p className="text-xs leading-5 text-muted-foreground">As consultas, qrels, OCR textual, NER, TF-IDF e embeddings são alinhados ao dataset selecionado antes da execução.</p></CardContent></Card>
      <Card><CardContent className="space-y-5 p-5"><SectionTitle icon={<SlidersHorizontal size={17} />} title="Protocolo do run" description="Parâmetros usados na comparação atual." /><Field label="Nome"><Input value={config.name} onChange={(event) => setConfig({ ...config, name: event.target.value })} /></Field><div className="grid gap-3 sm:grid-cols-3"><Field label="Top-K"><Input type="number" min={1} max={1000} value={config.topK} onChange={(event) => setConfig({ ...config, topK: Number(event.target.value) })} /></Field><Field label="Min score"><Input type="number" min={0} max={1} step={0.01} value={config.minScore} onChange={(event) => setConfig({ ...config, minScore: Number(event.target.value) })} /></Field><Field label="NER threshold"><Input type="number" min={0} max={100} value={config.nerThreshold} onChange={(event) => setConfig({ ...config, nerThreshold: Number(event.target.value) })} /></Field></div><div><span className="mb-2 block text-xs font-medium text-muted-foreground">Métodos comparados</span><div className="grid grid-cols-2 gap-2 sm:grid-cols-4">{METHODS.map((method) => <button key={method} type="button" onClick={() => toggleMethod(method)} className={`rounded-lg border px-2 py-2 text-xs transition ${config.methods.includes(method) ? "border-primary/60 bg-primary/10 text-indigo-200" : "border-border text-muted-foreground hover:bg-accent"}`}><span className="mr-1.5 inline-flex align-middle">{config.methods.includes(method) ? <Check size={13} /> : "○"}</span>{LABELS[method]}</button>)}</div></div>{config.methods.includes("hybrid") && <div className="rounded-xl border border-border bg-background/40 p-3"><div className="mb-3 flex items-center justify-between"><span className="text-sm font-medium">Pesos do Hybrid</span><Badge variant="purple">{config.nerWeight.toFixed(2)} + {config.tfidfWeight.toFixed(2)} = 1.00</Badge></div><label className="block text-xs text-muted-foreground">NER: {config.nerWeight.toFixed(2)}<input className="mt-2 w-full accent-cyan-300" type="range" min={0} max={1} step={0.01} value={config.nerWeight} onChange={(event) => setNerWeight(Number(event.target.value))} /></label><label className="mt-3 block text-xs text-muted-foreground">TF-IDF: {config.tfidfWeight.toFixed(2)}<input className="mt-2 w-full accent-violet-400" type="range" min={0} max={1} step={0.01} value={config.tfidfWeight} onChange={(event) => setNerWeight(1 - Number(event.target.value))} /></label></div>}</CardContent></Card>
    </div>

    <Card><CardContent className="space-y-4 p-5"><SectionTitle icon={<FlaskConical size={17} />} title="Consultas importadas" description="Uma consulta por linha. O conteúdo é preenchido automaticamente pelo benchmark selecionado." /><Textarea className="min-h-36 font-mono text-xs" value={config.queries.join("\n")} onChange={(event) => setConfig({ ...config, queries: event.target.value.split("\n") })} placeholder="Importe uma execução para carregar as consultas." /><div className="flex flex-wrap items-center justify-between gap-3"><span className="text-xs text-muted-foreground">{queries.length} consultas prontas · {judgments.length} consultas anotadas</span><div className="flex gap-2"><Button variant="outline" onClick={executeSweep} disabled={runMutation.isPending || !queries.length}><TrendingUp size={15} />{progress ? `Sweep ${progress}%` : "Sweep de pesos"}</Button><Button onClick={execute} disabled={runMutation.isPending || !queries.length}>{runMutation.isPending ? "Executando…" : "Executar comparação"}<Play size={15} /></Button></div></div>{error && <InlineNotice tone="warning">{error}</InlineNotice>}</CardContent></Card>

    <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4"><Stat label="Status" value={runAt ? "Executado" : "Pronto"} detail={runAt ? new Date(runAt).toLocaleString("pt-BR") : "Aguardando comparação"} /><Stat label="Resultados" value={String(results.length)} detail={`Top-K ${config.topK}`} /><Stat label={`P@${config.topK} médio`} value={summary.length ? average(summary, "precision").toFixed(4) : "—"} detail="média macro dos métodos" /><Stat label="Melhor F1 do sweep" value={bestSweep ? bestSweep.f1.toFixed(4) : "—"} detail={bestSweep ? `NER ${bestSweep.nerWeight.toFixed(2)} · TF-IDF ${bestSweep.tfidfWeight.toFixed(2)}` : "Sweep ainda não executado"} /></div>
    {importedRun && <ArchivedMetrics run={importedRun} />}
    <ComparisonTable rows={summary} topK={config.topK} />
    <Charts summary={summary} sweep={sweep} />
    <SweepTable rows={sweep} />
  </div>;
}

function ArchivedMetrics({ run }: { run: ArchivedExperimentRun }) {
  const k = String(run.top_k || 10);
  return <Card><CardContent className="p-5"><div className="mb-4 flex items-center justify-between"><SectionTitle icon={<Gauge size={17} />} title="Resultado arquivado" description={`Valores registrados em ${run.date} ${run.time}.`} /><Badge variant={run.ner_comparable ? "success" : "warning"}>{run.ner_comparable ? "Pool comparável" : "Revisar índices"}</Badge></div><div className="overflow-x-auto"><table className="w-full min-w-[760px] text-left text-sm"><thead className="border-b border-border text-xs text-muted-foreground"><tr><th className="px-3 py-3">Método</th><th className="px-3 py-3">P@{k}</th><th className="px-3 py-3">Recall@{k}</th><th className="px-3 py-3">F1@{k}</th><th className="px-3 py-3">nDCG@{k}</th></tr></thead><tbody>{METHODS.map((method) => <tr key={method} className="border-b border-border/60"><td className="px-3 py-3 font-medium">{LABELS[method]}</td><td className="px-3 py-3 font-mono">{storedMetric(run, method, k, "precision_at_k")}</td><td className="px-3 py-3 font-mono">{storedMetric(run, method, k, "recall_at_k")}</td><td className="px-3 py-3 font-mono">{storedMetric(run, method, k, "f1_at_k")}</td><td className="px-3 py-3 font-mono">{storedMetric(run, method, k, "ndcg_at_k")}</td></tr>)}</tbody></table></div></CardContent></Card>;
}

function storedMetric(run: ArchivedExperimentRun, method: string, k: string, key: string) {
  const value = run.metrics?.[method]?.[k]?.[key];
  return value == null ? "—" : Number(value).toFixed(4);
}

function ComparisonTable({ rows, topK }: { rows: MetricRow[]; topK: number }) {
  return <Card><CardContent className="p-5"><div className="mb-4 flex items-center gap-2"><Table2 size={17} className="text-indigo-300" /><div><h2 className="font-semibold">Comparação recalculada</h2><p className="text-xs text-muted-foreground">Métricas calculadas após executar as consultas importadas.</p></div></div>{rows.some((row) => row.retrieved) ? <div className="overflow-x-auto"><table className="w-full min-w-[760px] text-left text-sm"><thead className="border-b border-border text-xs text-muted-foreground"><tr><th className="px-3 py-3">Método</th><th className="px-3 py-3">Docs</th><th className="px-3 py-3">P@{topK}</th><th className="px-3 py-3">Recall@{topK}</th><th className="px-3 py-3">F1@{topK}</th><th className="px-3 py-3">nDCG@{topK}</th></tr></thead><tbody>{rows.map((row) => <tr key={row.method} className="border-b border-border/60"><td className="px-3 py-3 font-medium">{LABELS[row.method]}</td><td className="px-3 py-3 text-muted-foreground">{row.retrieved}</td><td className="px-3 py-3 font-mono">{row.precision.toFixed(4)}</td><td className="px-3 py-3 font-mono">{row.recall.toFixed(4)}</td><td className="px-3 py-3 font-mono">{row.f1.toFixed(4)}</td><td className="px-3 py-3 font-mono">{row.ndcg.toFixed(4)}</td></tr>)}</tbody></table></div> : <InlineNotice>Execute a comparação para preencher as métricas recalculadas.</InlineNotice>}</CardContent></Card>;
}

function Charts({ summary, sweep }: { summary: MetricRow[]; sweep: SweepRow[] }) {
  const barData = summary.map((row) => ({ method: LABELS[row.method], precision: row.precision, recall: row.recall, f1: row.f1 }));
  return <div className="grid gap-5 lg:grid-cols-2"><Card><CardContent className="p-5"><SectionTitle icon={<BarChart3 size={17} />} title="Métricas médias" description="Comparação do run recalculado." /><div className="mt-5 h-64"><ResponsiveContainer width="100%" height="100%"><BarChart data={barData} margin={{ left: -20, right: 10 }}><CartesianGrid stroke="hsl(222 16% 19%)" strokeDasharray="3 3" vertical={false} /><XAxis dataKey="method" tick={{ fill: "hsl(220 10% 62%)", fontSize: 11 }} axisLine={false} tickLine={false} /><YAxis domain={[0, 1]} tick={{ fill: "hsl(220 10% 62%)", fontSize: 11 }} axisLine={false} tickLine={false} /><Tooltip contentStyle={tooltipStyle} /><Legend /><Bar dataKey="precision" name="Precision" fill="#818cf8" /><Bar dataKey="recall" name="Recall" fill="#34d399" /><Bar dataKey="f1" name="F1" fill="#fbbf24" /></BarChart></ResponsiveContainer></div></CardContent></Card><Card><CardContent className="p-5"><SectionTitle icon={<TrendingUp size={17} />} title="Efeito dos pesos" description="Desempenho do Hybrid conforme o peso NER varia." /><div className="mt-5 h-64">{sweep.length ? <ResponsiveContainer width="100%" height="100%"><LineChart data={sweep} margin={{ left: -20, right: 10 }}><CartesianGrid stroke="hsl(222 16% 19%)" strokeDasharray="3 3" vertical={false} /><XAxis dataKey="nerWeight" tickFormatter={(value) => Number(value).toFixed(1)} tick={{ fill: "hsl(220 10% 62%)", fontSize: 11 }} axisLine={false} tickLine={false} /><YAxis domain={[0, 1]} tick={{ fill: "hsl(220 10% 62%)", fontSize: 11 }} axisLine={false} tickLine={false} /><Tooltip contentStyle={tooltipStyle} /><Legend /><Line type="monotone" dataKey="precision" name="P@K" stroke="#818cf8" strokeWidth={2} dot={{ r: 3 }} /><Line type="monotone" dataKey="recall" name="Recall" stroke="#34d399" strokeWidth={2} dot={{ r: 3 }} /><Line type="monotone" dataKey="f1" name="F1" stroke="#fbbf24" strokeWidth={2} dot={{ r: 3 }} /></LineChart></ResponsiveContainer> : <InlineNotice>Execute o sweep para visualizar a curva de pesos.</InlineNotice>}</div></CardContent></Card></div>;
}

function SweepTable({ rows }: { rows: SweepRow[] }) {
  if (!rows.length) return null;
  const best = rows.reduce((current, row) => row.f1 > current.f1 ? row : current);
  return <Card><CardContent className="p-5"><div className="mb-4 flex items-center gap-2"><SlidersHorizontal size={17} className="text-indigo-300" /><div><h2 className="font-semibold">Sweep de pesos híbridos</h2><p className="text-xs text-muted-foreground">A soma dos pesos é sempre 1,0. Melhor configuração destacada por F1.</p></div></div><div className="overflow-x-auto"><table className="w-full min-w-[680px] text-left text-sm"><thead className="border-b border-border text-xs text-muted-foreground"><tr><th className="px-3 py-3">NER</th><th className="px-3 py-3">TF-IDF</th><th className="px-3 py-3">P@K</th><th className="px-3 py-3">Recall</th><th className="px-3 py-3">F1</th><th className="px-3 py-3">nDCG</th></tr></thead><tbody>{rows.map((row) => <tr key={`${row.nerWeight}-${row.tfidfWeight}`} className={`border-b border-border/60 ${row === best ? "bg-emerald-400/5" : ""}`}><td className="px-3 py-3 font-mono text-cyan-300">{row.nerWeight.toFixed(2)}</td><td className="px-3 py-3 font-mono text-violet-300">{row.tfidfWeight.toFixed(2)}</td><td className="px-3 py-3 font-mono">{row.precision.toFixed(4)}</td><td className="px-3 py-3 font-mono">{row.recall.toFixed(4)}</td><td className="px-3 py-3 font-mono">{row.f1.toFixed(4)}{row === best && <Badge className="ml-2" variant="success">melhor</Badge>}</td><td className="px-3 py-3 font-mono">{row.ndcg.toFixed(4)}</td></tr>)}</tbody></table></div></CardContent></Card>;
}

function average(rows: MetricRow[], key: keyof Pick<MetricRow, "precision" | "recall" | "f1" | "ndcg">) { return rows.length ? rows.reduce((sum, row) => sum + row[key], 0) / rows.length : 0; }
function SectionTitle({ icon, title, description }: { icon: React.ReactNode; title: string; description: string }) { return <div className="flex items-start gap-3"><div className="rounded-lg bg-indigo-400/10 p-2 text-indigo-300">{icon}</div><div><h2 className="font-semibold">{title}</h2><p className="mt-1 text-xs leading-5 text-muted-foreground">{description}</p></div></div>; }
function Field({ label, children }: { label: string; children: React.ReactNode }) { return <label className="block"><span className="mb-1.5 block text-xs font-medium text-muted-foreground">{label}</span>{children}</label>; }
function Stat({ label, value, detail }: { label: string; value: string; detail?: string }) { return <div className="rounded-xl border border-border bg-background/35 p-3"><div className="text-[11px] text-muted-foreground">{label}</div><div className="mt-1 truncate text-lg font-semibold" title={value}>{value}</div>{detail && <div className="mt-1 truncate text-[11px] text-muted-foreground" title={detail}>{detail}</div>}</div>; }
function InlineNotice({ children, tone = "neutral" }: { children: React.ReactNode; tone?: "neutral" | "warning" }) { return <div className={`flex items-center gap-2 rounded-lg border p-3 text-xs leading-5 ${tone === "warning" ? "border-amber-400/20 bg-amber-400/5 text-amber-200" : "border-dashed border-border text-muted-foreground"}`}><Info size={15} />{children}</div>; }
const tooltipStyle = { background: "hsl(222 20% 10%)", border: "1px solid hsl(222 16% 19%)", borderRadius: 10, color: "#fff" };
