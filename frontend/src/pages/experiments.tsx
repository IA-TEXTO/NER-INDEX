import { useMemo, useState } from "react";
import { useMutation } from "@tanstack/react-query";
import {
  BarChart3,
  Check,
  ClipboardCheck,
  Download,
  FileJson,
  Info,
  LineChart,
  Play,
  RotateCcw,
  Table2,
  TrendingUp,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart as RechartsLineChart,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { PageIntro } from "../components/page-intro";
import { Button } from "../components/ui/button";
import { Card, CardContent } from "../components/ui/card";
import { Input } from "../components/ui/input";
import { Textarea } from "../components/ui/textarea";
import { Badge } from "../components/ui/badge";
import { downloadText, formatScore } from "../lib/utils";
import {
  runExperiment,
  importExperimentDataset,
  loadExperimentDataset,
  type ExperimentExecutionConfig,
  type ExperimentMethod,
} from "../api/experiments";
import type { ExperimentResult } from "../types";

type ExperimentConfig = ExperimentExecutionConfig & {
  judgmentsText: string;
};

interface SummaryRow {
  query: string;
  method: ExperimentMethod;
  retrieved: number;
  topScore: number;
  precisionAtK?: number;
  recallAtK?: number;
  f1AtK?: number;
  hitRateAtK?: number;
  mrrAtK?: number;
  ndcgAtK?: number;
  relevantRetrievedAtK?: number;
  relevantDocuments?: number;
}

interface SweepRow {
  nerWeight: number;
  tfidfWeight: number;
  meanTopScore: number;
  precisionAtK?: number;
  recallAtK?: number;
  f1AtK?: number;
  hitRateAtK?: number;
  mrrAtK?: number;
  ndcgAtK?: number;
  results: number;
}

const methodLabels: Record<ExperimentMethod, string> = {
  ner: "NER",
  tfidf: "TF-IDF",
  hybrid: "Hybrid",
  embeddings: "Embeddings",
};

const defaultConfig: ExperimentConfig = {
  name: "Comparação inicial BertIndex",
  queries: ["João Neiva", "Espírito Santo", "Jan Carlos"],
  methods: ["ner", "tfidf", "hybrid", "embeddings"],
  topK: 10,
  nerWeight: 0.5,
  tfidfWeight: 0.5,
  minScore: 0.05,
  nerThreshold: 90,
  judgmentsText: "",
};

function normalizeQuery(value: string) {
  return value.trim().toLocaleLowerCase();
}

function parseJudgments(value: string) {
  const judgments = new Map<string, Set<string>>();

  for (const line of value.split("\n")) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    const separator = trimmed.includes("||") ? "||" : "\t";
    const [query, documentIds] = trimmed.split(separator, 2);
    if (!query || !documentIds) continue;

    const ids = documentIds
      .split(",")
      .map((item) => item.trim())
      .filter(Boolean);
    if (ids.length) judgments.set(normalizeQuery(query), new Set(ids));
  }

  return judgments;
}

function calculateMetrics(query: string, rows: ExperimentResult[], judgments: Map<string, Set<string>>, k: number) {
  const relevant = judgments.get(normalizeQuery(query));
  if (!relevant) return {};

  const rankedRows = [...rows]
    .sort((left, right) => (left.rank || 0) - (right.rank || 0))
  const topKRows = rankedRows.slice(0, k);
  const retrieved = new Set(topKRows.map((row) => row.documentId));
  const truePositives = [...retrieved].filter((id) => relevant.has(id)).length;
  const precisionAtK = k ? truePositives / k : 0;
  const recall = relevant.size ? truePositives / relevant.size : 0;
  const f1AtK = precisionAtK + recall ? (2 * precisionAtK * recall) / (precisionAtK + recall) : 0;
  const firstRelevantRank = rankedRows.findIndex((row) => relevant.has(row.documentId));
  const mrrAtK = firstRelevantRank >= 0 && firstRelevantRank < k ? 1 / (firstRelevantRank + 1) : 0;
  const dcgAtK = topKRows.reduce(
    (sum, row, index) => sum + (relevant.has(row.documentId) ? 1 / Math.log2(index + 2) : 0),
    0,
  );
  const idealHits = Math.min(relevant.size, k);
  const idealDcgAtK = Array.from({ length: idealHits }, (_, index) => 1 / Math.log2(index + 2))
    .reduce((sum, value) => sum + value, 0);
  const ndcgAtK = idealDcgAtK ? dcgAtK / idealDcgAtK : 0;
  return {
    precisionAtK,
    recallAtK: recall,
    f1AtK,
    hitRateAtK: truePositives > 0 ? 1 : 0,
    mrrAtK,
    ndcgAtK,
    relevantRetrievedAtK: truePositives,
    relevantDocuments: relevant.size,
  };
}

function summarizeResults(
  rows: ExperimentResult[],
  judgments: Map<string, Set<string>>,
  k: number,
  expectedQueries: string[] = [...new Set(rows.map((row) => row.query))],
  expectedMethods: ExperimentMethod[] = [...new Set(rows.map((row) => row.method as ExperimentMethod))],
) {
  const groups = new Map<string, ExperimentResult[]>();
  for (const row of rows) {
    const key = `${normalizeQuery(row.query)}::${row.method}`;
    groups.set(key, [...(groups.get(key) || []), row]);
  }

  return expectedQueries.flatMap((query) => expectedMethods.map((method) => {
    const group = groups.get(`${normalizeQuery(query)}::${method}`) || [];
    const metrics = calculateMetrics(query, group, judgments, k);
    return {
      query,
      method,
      retrieved: group.length,
      topScore: group.length ? Math.max(...group.map((row) => row.score)) : 0,
      ...metrics,
    } satisfies SummaryRow;
  }));
}

function average(values: Array<number | undefined>) {
  const available = values.filter((value): value is number => typeof value === "number");
  return available.length ? available.reduce((sum, value) => sum + value, 0) / available.length : undefined;
}

function csvCell(value: unknown) {
  const text = value == null ? "" : String(value);
  return `"${text.replaceAll('"', '""')}"`;
}

export function ExperimentsPage() {
  const [config, setConfig] = useState<ExperimentConfig>(defaultConfig);
  const [results, setResults] = useState<ExperimentResult[]>([]);
  const [sweepResults, setSweepResults] = useState<SweepRow[]>([]);
  const [sweepStart, setSweepStart] = useState(0);
  const [sweepEnd, setSweepEnd] = useState(1);
  const [sweepStep, setSweepStep] = useState(0.1);
  const [sweepProgress, setSweepProgress] = useState(0);
  const [runAt, setRunAt] = useState<string>();
  const [error, setError] = useState("");
  const [indexingDataset, setIndexingDataset] = useState(false);
  const [datasetInfo, setDatasetInfo] = useState<{ id: string; documents: number; queries: number }>();

  const runMutation = useMutation({ mutationFn: runExperiment });
  const judgments = useMemo(() => parseJudgments(config.judgmentsText), [config.judgmentsText]);
  const summaries = useMemo(() => results.length
    ? summarizeResults(results, judgments, config.topK, config.queries, config.methods)
    : [], [results, judgments, config.topK, config.queries, config.methods]);

  const averageData = useMemo(
    () => config.methods.map((method) => ({
      method: methodLabels[method],
      precisionAtK: average(summaries.filter((row) => row.method === method).map((row) => row.precisionAtK)) || 0,
      recallAtK: average(summaries.filter((row) => row.method === method).map((row) => row.recallAtK)) || 0,
      f1AtK: average(summaries.filter((row) => row.method === method).map((row) => row.f1AtK)) || 0,
      hitRateAtK: average(summaries.filter((row) => row.method === method).map((row) => row.hitRateAtK)) || 0,
      mrrAtK: average(summaries.filter((row) => row.method === method).map((row) => row.mrrAtK)) || 0,
      ndcgAtK: average(summaries.filter((row) => row.method === method).map((row) => row.ndcgAtK)) || 0,
    })),
    [config.methods, summaries],
  );

  const queryMetricData = useMemo(() => {
    const queries = [...new Set(results.map((row) => row.query))];
    return queries.map((query) => {
      const row: Record<string, string | number> = { query };
      for (const method of config.methods) {
        const summary = summaries.find((item) => item.query === query && item.method === method);
        const label = methodLabels[method];
        row[label] = summary?.precisionAtK || 0;
        row[`${label} P@K`] = summary?.precisionAtK || 0;
        row[`${label} R@K`] = summary?.recallAtK || 0;
        row[`${label} F1@K`] = summary?.f1AtK || 0;
      }
      return row;
    });
  }, [config.methods, summaries]);

  const queryChartData = queryMetricData;

  const curveData = useMemo(() => {
    const maxK = Math.min(
      config.topK,
      Math.max(1, ...results.map((row) => row.rank || 0)),
    );
    return Array.from({ length: maxK }, (_, index) => {
      const k = index + 1;
      const row: Record<string, string | number> = { k };
      for (const method of config.methods) {
        const methodMetrics = config.queries.map((query) => {
          const methodRows = results.filter((item) => item.query === query && item.method === method);
          return calculateMetrics(query, methodRows, judgments, k);
        });
        const label = methodLabels[method];
        row[`${label} P@K`] = average(methodMetrics.map((item) => item.precisionAtK)) || 0;
        row[`${label} R@K`] = average(methodMetrics.map((item) => item.recallAtK)) || 0;
        row[`${label} F1@K`] = average(methodMetrics.map((item) => item.f1AtK)) || 0;
      }
      return row;
    });
  }, [config.methods, config.queries, config.topK, judgments, results]);

  function setNerWeight(value: number) {
    const nerWeight = Math.min(1, Math.max(0, Number(value.toFixed(2))));
    setConfig((current) => ({
      ...current,
      nerWeight,
      tfidfWeight: Number((1 - nerWeight).toFixed(2)),
    }));
  }

  function toggleMethod(method: ExperimentMethod) {
    setConfig((current) => {
      const methods = current.methods.includes(method)
        ? current.methods.filter((item) => item !== method)
        : [...current.methods, method];
      return { ...current, methods: methods.length ? methods : [method] };
    });
  }

  function executionConfig(overrides: Partial<ExperimentExecutionConfig> = {}): ExperimentExecutionConfig {
    return {
      name: config.name,
      queries: config.queries,
      methods: config.methods,
      topK: Math.max(1, Math.min(1000, config.topK || 10)),
      nerWeight: config.nerWeight,
      tfidfWeight: config.tfidfWeight,
      minScore: config.minScore,
      nerThreshold: config.nerThreshold,
      ...overrides,
    };
  }

  async function execute() {
    if (!config.queries.some((query) => query.trim()) || !config.methods.length) {
      setError("Informe pelo menos uma consulta e um método.");
      return;
    }

    setError("");
    setSweepResults([]);
    try {
      const response = await runMutation.mutateAsync(executionConfig());
      setResults(response);
      setRunAt(new Date().toISOString());
    } catch (exception) {
      setError(exception instanceof Error ? exception.message : "Não foi possível executar o experimento.");
    }
  }

  async function executeSweep() {
    if (!config.queries.some((query) => query.trim())) {
      setError("Informe pelo menos uma consulta antes de executar a varredura.");
      return;
    }

    const start = Math.min(sweepStart, sweepEnd);
    const end = Math.max(sweepStart, sweepEnd);
    const step = Math.max(0.01, sweepStep);
    const weights: number[] = [];
    for (let weight = start; weight <= end + 0.0001; weight += step) {
      weights.push(Number(Math.min(end, weight).toFixed(2)));
    }

    setError("");
    setSweepResults([]);
    setSweepProgress(0);

    try {
      const collected: SweepRow[] = [];
      for (let index = 0; index < weights.length; index += 1) {
        const nerWeight = weights[index];
        const rows = await runMutation.mutateAsync(executionConfig({
          methods: ["hybrid"],
          nerWeight,
          tfidfWeight: Number((1 - nerWeight).toFixed(2)),
        }));
        const summary = summarizeResults(rows, judgments, config.topK, config.queries, ["hybrid"]);
        collected.push({
          nerWeight,
          tfidfWeight: Number((1 - nerWeight).toFixed(2)),
          meanTopScore: average(summary.map((item) => item.topScore)) || 0,
          precisionAtK: average(summary.map((item) => item.precisionAtK)),
          recallAtK: average(summary.map((item) => item.recallAtK)),
          f1AtK: average(summary.map((item) => item.f1AtK)),
          hitRateAtK: average(summary.map((item) => item.hitRateAtK)),
          mrrAtK: average(summary.map((item) => item.mrrAtK)),
          ndcgAtK: average(summary.map((item) => item.ndcgAtK)),
          results: rows.length,
        });
        setSweepResults([...collected]);
        setSweepProgress(Math.round(((index + 1) / weights.length) * 100));
      }
    } catch (exception) {
      setError(exception instanceof Error ? exception.message : "Não foi possível executar a varredura de pesos.");
    }
  }

  async function loadBenchmark() {
    setError("");
    setIndexingDataset(true);
    try {
      const indexed = await importExperimentDataset(true);
      const dataset = await loadExperimentDataset();
      const queries = dataset.queries.map((item) => item.text);
      const judgmentsText = dataset.queries
        .map((item) => `${item.text} || ${item.relevant_documents.join(",")}`)
        .join("\n");
      setConfig((current) => ({
        ...current,
        name: "Benchmark jurídico-documental v1",
        queries,
        topK: dataset.recommended_k?.includes(5) ? 5 : dataset.recommended_k?.[0] || 5,
        judgmentsText,
      }));
      setDatasetInfo({
        id: dataset.dataset_id,
        documents: indexed.indexed.documents,
        queries: dataset.queries.length,
      });
      setResults([]);
      setSweepResults([]);
    } catch (exception) {
      setError(exception instanceof Error ? exception.message : "Não foi possível carregar o dataset.");
    } finally {
      setIndexingDataset(false);
    }
  }

  function reset() {
    setConfig({ ...defaultConfig, queries: [...defaultConfig.queries], methods: [...defaultConfig.methods] });
    setResults([]);
    setSweepResults([]);
    setRunAt(undefined);
    setDatasetInfo(undefined);
    setError("");
  }

  function exportCsv() {
    const summaryByKey = new Map(summaries.map((row) => [`${normalizeQuery(row.query)}::${row.method}`, row]));
    const header = ["query", "method", "ner_weight", "tfidf_weight", "document_id", "document_title", "rank", "score", "ner_score", "tfidf_score", `precision_at_${config.topK}`, `recall_at_${config.topK}`, `f1_at_${config.topK}`, `hit_rate_at_${config.topK}`, `mrr_at_${config.topK}`, `ndcg_at_${config.topK}`];
    const lines = results.map((row) => {
      const summary = summaryByKey.get(`${normalizeQuery(row.query)}::${row.method}`);
      return [row.query, row.method, row.nerWeight, row.tfidfWeight, row.documentId, row.documentTitle, row.rank, row.score, row.nerScore, row.tfidfScore, summary?.precisionAtK, summary?.recallAtK, summary?.f1AtK, summary?.hitRateAtK, summary?.mrrAtK, summary?.ndcgAtK].map(csvCell).join(",");
    });
    downloadText("bertindex-experiment-results.csv", [header.join(","), ...lines].join("\n"), "text/csv");
  }

  const bestSweep = sweepResults.length ? sweepResults.reduce((best, row) => (row.f1AtK ?? row.meanTopScore) > (best.f1AtK ?? best.meanTopScore) ? row : best) : undefined;

  return (
    <div>
      <PageIntro
        eyebrow="Academic evaluation"
        title="Experimentos"
        description="Compare NER, TF-IDF, Hybrid (somente NER + TF-IDF) e embeddings no mesmo corpus, varie pesos e registre julgamentos de relevância."
        action={
          <div className="flex flex-wrap gap-2">
            <Button variant="outline" size="sm" onClick={reset}><RotateCcw size={15} />Resetar</Button>
            <Button variant="outline" size="sm" onClick={() => downloadText("bertindex-experiment-config.json", JSON.stringify({ ...config, runAt }, null, 2))}><Download size={15} />Exportar configuração</Button>
          </div>
        }
      />

      <div className="grid gap-5 xl:grid-cols-[390px_minmax(0,1fr)]">
        <Card>
          <CardContent className="p-5">
            <div className="mb-5 flex items-center gap-3"><div className="rounded-lg bg-indigo-400/10 p-2 text-indigo-300"><Play size={17} /></div><div><h2 className="font-semibold">Configuração do experimento</h2><p className="text-xs text-muted-foreground">Todos os parâmetros ficam visíveis e exportáveis.</p></div></div>
            <div className="space-y-4">
              <Field label="Nome do experimento"><Input value={config.name} onChange={(event) => setConfig({ ...config, name: event.target.value })} /></Field>
              <div className="rounded-xl border border-indigo-400/20 bg-indigo-400/5 p-3"><div className="mb-2 flex items-center gap-2"><FileJson size={15} className="text-indigo-300" /><span className="text-sm font-medium">Dataset de referência</span></div><p className="mb-3 text-[11px] leading-5 text-muted-foreground">Indexa os textos, entidades, TF-IDF e embeddings antes de carregar as consultas anotadas.</p><Button className="w-full" size="sm" variant="outline" onClick={loadBenchmark} disabled={indexingDataset}><FileJson size={15} />{indexingDataset ? "Indexando benchmark…" : "Indexar e carregar benchmark"}</Button>{datasetInfo && <p className="mt-2 text-[10px] text-indigo-200">{datasetInfo.id} · {datasetInfo.documents} documentos · {datasetInfo.queries} consultas</p>}</div>
              <Field label="Consultas (uma por linha)"><Textarea value={config.queries.join("\n")} onChange={(event) => setConfig({ ...config, queries: event.target.value.split("\n") })} placeholder="João Neiva\nEspírito Santo\nJan Carlos" /></Field>

              <div>
                <span className="mb-2 block text-xs font-medium text-muted-foreground">Métodos comparados</span>
                <p className="mb-2 text-[11px] text-muted-foreground">Embeddings é avaliado separadamente; o Hybrid continua restrito a NER + TF-IDF.</p>
                <div className="grid grid-cols-4 gap-2">
                  {(["ner", "tfidf", "hybrid", "embeddings"] as ExperimentMethod[]).map((method) => {
                    const selected = config.methods.includes(method);
                    return <button key={method} type="button" onClick={() => toggleMethod(method)} className={`rounded-lg border px-2 py-2 text-xs transition ${selected ? "border-primary/60 bg-primary/10 text-indigo-200" : "border-border text-muted-foreground hover:bg-accent"}`}><span className="mr-1.5 inline-flex align-middle">{selected ? <Check size={13} /> : "○"}</span>{methodLabels[method]}</button>;
                  })}
                </div>
              </div>

              <div className="grid grid-cols-3 gap-3">
                <Field label="Top-K"><Input type="number" min={1} max={1000} value={config.topK} onChange={(event) => setConfig({ ...config, topK: Number(event.target.value) })} /></Field>
                <Field label="Min score"><Input type="number" min={0} max={1} step={0.01} value={config.minScore} onChange={(event) => setConfig({ ...config, minScore: Number(event.target.value) })} /></Field>
                <Field label="NER threshold"><Input type="number" min={0} max={100} step={1} value={config.nerThreshold} onChange={(event) => setConfig({ ...config, nerThreshold: Number(event.target.value) })} /></Field>
              </div>

              {config.methods.includes("hybrid") && <div className="rounded-xl border border-border bg-background/35 p-3"><div className="mb-3 flex items-center justify-between"><div><div className="text-sm font-medium">Pesos do Hybrid</div><div className="text-[11px] text-muted-foreground">A soma é mantida em 1.0 e será registrada no resultado.</div></div><Badge variant="purple">{config.nerWeight.toFixed(2)} / {config.tfidfWeight.toFixed(2)}</Badge></div><div className="mb-3 grid grid-cols-2 gap-3"><Field label="Peso NER"><Input type="number" min={0} max={1} step={0.01} value={config.nerWeight} onChange={(event) => setNerWeight(Number(event.target.value))} /></Field><Field label="Peso TF-IDF"><Input type="number" min={0} max={1} step={0.01} value={config.tfidfWeight} onChange={(event) => setNerWeight(1 - Number(event.target.value))} /></Field></div><label className="block text-xs text-muted-foreground">NER: {config.nerWeight.toFixed(2)}<input className="mt-2 w-full accent-indigo-400" type="range" min={0} max={1} step={0.01} value={config.nerWeight} onChange={(event) => setNerWeight(Number(event.target.value))} /></label><label className="mt-3 block text-xs text-muted-foreground">TF-IDF: {config.tfidfWeight.toFixed(2)}<input className="mt-2 w-full accent-violet-400" type="range" min={0} max={1} step={0.01} value={config.tfidfWeight} onChange={(event) => setNerWeight(1 - Number(event.target.value))} /></label></div>}

              <div className="rounded-xl border border-border bg-background/35 p-3"><div className="mb-2 flex items-center gap-2"><ClipboardCheck size={15} className="text-emerald-300" /><span className="text-sm font-medium">Julgamentos de relevância</span></div><p className="mb-2 text-[11px] leading-5 text-muted-foreground">Uma linha por consulta: <code>consulta || id1,id2</code>. A métrica exibida é Precision@{config.topK}: os resultados ausentes até K contam como erros.</p><Textarea className="min-h-20 text-xs" value={config.judgmentsText} onChange={(event) => setConfig({ ...config, judgmentsText: event.target.value })} placeholder="João Neiva || 18952-2015, documento-02" /></div>

              {error && <div className="rounded-lg border border-amber-400/20 bg-amber-400/5 p-3 text-xs leading-5 text-amber-200">{error}</div>}
              <Button className="w-full" onClick={execute} disabled={runMutation.isPending || !config.queries.some((query) => query.trim())}>{runMutation.isPending ? "Executando consultas…" : "Executar comparação"}<Play size={15} /></Button>
            </div>
          </CardContent>
        </Card>

        <div className="space-y-5">
          <Card><CardContent className="p-5"><div className="mb-5 flex flex-wrap items-start justify-between gap-3"><div><h2 className="font-semibold">Configuração do run</h2><p className="mt-1 text-xs text-muted-foreground">O resultado abaixo vem exclusivamente da API real.</p></div>{runAt ? <Badge variant="success">Executado {new Date(runAt).toLocaleString("pt-BR")}</Badge> : <Badge variant="muted">Ainda não executado</Badge>}</div><div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4"><Stat label="Consultas" value={String(config.queries.filter((query) => query.trim()).length)} detail={config.queries.filter((query) => query.trim()).join(", ")} /><Stat label="Métodos" value={String(config.methods.length)} detail={config.methods.map((method) => methodLabels[method]).join(" + ")} /><Stat label="Resultados" value={String(results.length)} detail={`Top-K ${config.topK}`} /><Stat label={`Precision@${config.topK}`} value={summaries.length ? (average(summaries.map((item) => item.precisionAtK)) ?? 0).toFixed(4) : "—"} detail="média das consultas anotadas" /></div></CardContent></Card>

          <div className="grid gap-5 lg:grid-cols-2">
            <Card><CardContent className="p-5"><div className="mb-5 flex items-center justify-between"><div><h2 className="font-semibold">Precision@{config.topK} médio</h2><p className="mt-1 text-xs text-muted-foreground">Média da precisão no topo K por método.</p></div><BarChart3 size={18} className="text-muted-foreground" /></div><div className="h-60"><ResponsiveContainer width="100%" height="100%"><BarChart data={averageData} margin={{ left: -20, right: 10 }}><CartesianGrid strokeDasharray="3 3" stroke="hsl(222 16% 19%)" vertical={false} /><XAxis dataKey="method" tick={{ fill: "hsl(220 10% 62%)", fontSize: 11 }} axisLine={false} tickLine={false} /><YAxis domain={[0, 1]} tick={{ fill: "hsl(220 10% 62%)", fontSize: 11 }} axisLine={false} tickLine={false} /><Tooltip contentStyle={{ background: "hsl(222 20% 10%)", border: "1px solid hsl(222 16% 19%)", borderRadius: 10, color: "#fff" }} /><Bar dataKey="precisionAtK" name={`Precision@${config.topK}`} fill="#818cf8" radius={[5, 5, 0, 0]} /></BarChart></ResponsiveContainer></div></CardContent></Card>
            <Card><CardContent className="p-5"><div className="mb-5 flex items-center justify-between"><div><h2 className="font-semibold">Precision@{config.topK} por consulta</h2><p className="mt-1 text-xs text-muted-foreground">Precisão dos K primeiros resultados em cada consulta.</p></div><LineChart size={18} className="text-muted-foreground" /></div><div className="h-60"><ResponsiveContainer width="100%" height="100%"><RechartsLineChart data={queryChartData} margin={{ left: -20, right: 10 }}><CartesianGrid strokeDasharray="3 3" stroke="hsl(222 16% 19%)" vertical={false} /><XAxis dataKey="query" tick={{ fill: "hsl(220 10% 62%)", fontSize: 10 }} axisLine={false} tickLine={false} /><YAxis domain={[0, 1]} tick={{ fill: "hsl(220 10% 62%)", fontSize: 11 }} axisLine={false} tickLine={false} /><Tooltip contentStyle={{ background: "hsl(222 20% 10%)", border: "1px solid hsl(222 16% 19%)", borderRadius: 10, color: "#fff" }} />{config.methods.map((method) => <Line key={method} type="monotone" dataKey={methodLabels[method]} name={`Precision@${config.topK} ${methodLabels[method]}`} stroke={method === "ner" ? "#67e8f9" : method === "tfidf" ? "#a78bfa" : method === "hybrid" ? "#fbbf24" : "#34d399"} strokeWidth={2} dot={{ r: 3 }} />)}</RechartsLineChart></ResponsiveContainer></div></CardContent></Card>
          </div>

          <Card><CardContent className="p-5"><div className="mb-5 flex items-center justify-between"><div><h2 className="font-semibold">Resumo das métricas</h2><p className="mt-1 text-xs text-muted-foreground">Média macro por método no conjunto de consultas anotadas.</p></div><BarChart3 size={18} className="text-muted-foreground" /></div><div className="h-72"><ResponsiveContainer width="100%" height="100%"><BarChart data={averageData} margin={{ left: -20, right: 10 }}><CartesianGrid strokeDasharray="3 3" stroke="hsl(222 16% 19%)" vertical={false} /><XAxis dataKey="method" tick={{ fill: "hsl(220 10% 62%)", fontSize: 11 }} axisLine={false} tickLine={false} /><YAxis domain={[0, 1]} tick={{ fill: "hsl(220 10% 62%)", fontSize: 11 }} axisLine={false} tickLine={false} /><Tooltip contentStyle={{ background: "hsl(222 20% 10%)", border: "1px solid hsl(222 16% 19%)", borderRadius: 10, color: "#fff" }} /><Legend /><Bar dataKey="precisionAtK" name={`P@${config.topK}`} fill="#818cf8" /><Bar dataKey="recallAtK" name={`Recall@${config.topK}`} fill="#34d399" /><Bar dataKey="f1AtK" name={`F1@${config.topK}`} fill="#fbbf24" /></BarChart></ResponsiveContainer></div></CardContent></Card>

          <div className="grid gap-5 lg:grid-cols-2">
            <MetricQueryChart title={`Recall@${config.topK} por consulta`} description="Cobertura dos documentos relevantes em cada consulta." data={queryMetricData} methods={config.methods} suffix="R@K" />
            <MetricQueryChart title={`F1@${config.topK} por consulta`} description="Equilíbrio entre precisão e cobertura por consulta." data={queryMetricData} methods={config.methods} suffix="F1@K" />
          </div>

          <div className="grid gap-5 lg:grid-cols-2">
            <MetricCurveChart title="Curva média de Precision@K" data={curveData} methods={config.methods} suffix="P@K" />
            <MetricCurveChart title="Curva média de Recall@K" data={curveData} methods={config.methods} suffix="R@K" />
          </div>
        </div>
      </div>

      <Card className="mt-5"><CardContent className="p-5"><div className="mb-5 flex flex-wrap items-center justify-between gap-3"><div><h2 className="font-semibold">Comparação dos métodos</h2><p className="mt-1 text-xs text-muted-foreground">Métricas binárias calculadas no topo K={config.topK}; sem ground truth, elas não aparecem.</p></div><div className="flex gap-2"><Button size="sm" variant="outline" disabled={!results.length} onClick={exportCsv}><Table2 size={15} />Exportar CSV</Button><Button size="sm" variant="outline" disabled={!results.length} onClick={() => downloadText("bertindex-experiment-results.json", JSON.stringify({ config, runAt, summaries, results, sweepResults }, null, 2))}><Download size={15} />Exportar JSON</Button></div></div>{summaries.length ? <div className="overflow-x-auto"><table className="w-full min-w-[1050px] text-left text-sm"><thead className="border-b border-border text-xs text-muted-foreground"><tr><th className="px-3 py-3">Consulta</th><th className="px-3 py-3">Método</th><th className="px-3 py-3">Docs</th><th className="px-3 py-3">Top score</th><th className="px-3 py-3">P@{config.topK}</th><th className="px-3 py-3">Recall@{config.topK}</th><th className="px-3 py-3">F1@{config.topK}</th><th className="px-3 py-3">Hit@{config.topK}</th><th className="px-3 py-3">MRR@{config.topK}</th><th className="px-3 py-3">nDCG@{config.topK}</th></tr></thead><tbody>{summaries.map((row) => <tr key={`${row.query}-${row.method}`} className="border-b border-border/60"><td className="max-w-[220px] truncate px-3 py-3">{row.query}</td><td className="px-3 py-3"><Badge variant={row.method === "hybrid" ? "purple" : row.method === "ner" ? "default" : "muted"}>{methodLabels[row.method]}</Badge></td><td className="px-3 py-3 text-muted-foreground">{row.retrieved}</td><td className="px-3 py-3 font-mono">{formatScore(row.topScore)}</td><td className="px-3 py-3 font-mono">{row.precisionAtK == null ? "—" : row.precisionAtK.toFixed(4)}</td><td className="px-3 py-3 font-mono">{row.recallAtK == null ? "—" : row.recallAtK.toFixed(4)}</td><td className="px-3 py-3 font-mono">{row.f1AtK == null ? "—" : row.f1AtK.toFixed(4)}</td><td className="px-3 py-3 font-mono">{row.hitRateAtK == null ? "—" : row.hitRateAtK.toFixed(4)}</td><td className="px-3 py-3 font-mono">{row.mrrAtK == null ? "—" : row.mrrAtK.toFixed(4)}</td><td className="px-3 py-3 font-mono">{row.ndcgAtK == null ? "—" : row.ndcgAtK.toFixed(4)}</td></tr>)}</tbody></table></div> : <Empty text="Execute uma comparação para preencher esta tabela." />}</CardContent></Card>

      <Card className="mt-5"><CardContent className="p-5"><div className="mb-5 flex flex-wrap items-center justify-between gap-3"><div><h2 className="font-semibold">Avaliação automática de pesos</h2><p className="mt-1 text-xs text-muted-foreground">Executa Hybrid várias vezes e mede o impacto do peso NER no Precision@{config.topK}.</p></div><Badge variant={sweepResults.length ? "success" : "muted"}>{sweepProgress ? `${sweepProgress}% concluído` : "Não executada"}</Badge></div><div className="grid gap-3 sm:grid-cols-4"><Field label="Peso inicial"><Input type="number" min={0} max={1} step={0.1} value={sweepStart} onChange={(event) => setSweepStart(Number(event.target.value))} /></Field><Field label="Peso final"><Input type="number" min={0} max={1} step={0.1} value={sweepEnd} onChange={(event) => setSweepEnd(Number(event.target.value))} /></Field><Field label="Passo"><Input type="number" min={0.01} max={1} step={0.1} value={sweepStep} onChange={(event) => setSweepStep(Number(event.target.value))} /></Field><div className="flex items-end"><Button className="w-full" variant="outline" onClick={executeSweep} disabled={runMutation.isPending || !config.queries.length}><TrendingUp size={15} />Executar sweep</Button></div></div>{sweepResults.length ? <><div className="mt-5 overflow-x-auto"><table className="w-full min-w-[680px] text-left text-sm"><thead className="border-b border-border text-xs text-muted-foreground"><tr><th className="px-3 py-3">NER</th><th className="px-3 py-3">TF-IDF</th><th className="px-3 py-3">Score médio</th><th className="px-3 py-3">P@{config.topK}</th><th className="px-3 py-3">Recall@{config.topK}</th><th className="px-3 py-3">F1@{config.topK}</th><th className="px-3 py-3">Docs</th></tr></thead><tbody>{sweepResults.map((row) => <tr key={row.nerWeight} className={`${bestSweep === row ? "bg-emerald-400/5" : ""} border-b border-border/60`}><td className="px-3 py-3 font-mono text-cyan-300">{row.nerWeight.toFixed(2)}</td><td className="px-3 py-3 font-mono text-violet-300">{row.tfidfWeight.toFixed(2)}</td><td className="px-3 py-3 font-mono">{row.meanTopScore.toFixed(4)}</td><td className="px-3 py-3 font-mono">{row.precisionAtK == null ? "—" : row.precisionAtK.toFixed(4)}</td><td className="px-3 py-3 font-mono">{row.recallAtK == null ? "—" : row.recallAtK.toFixed(4)}</td><td className="px-3 py-3 font-mono">{row.f1AtK == null ? "—" : row.f1AtK.toFixed(4)}{bestSweep === row && <Badge className="ml-2" variant="success">melhor</Badge>}</td><td className="px-3 py-3 text-muted-foreground">{row.results}</td></tr>)}</tbody></table></div><div className="mt-5 h-60"><ResponsiveContainer width="100%" height="100%"><RechartsLineChart data={sweepResults} margin={{ left: -20, right: 10 }}><CartesianGrid strokeDasharray="3 3" stroke="hsl(222 16% 19%)" vertical={false} /><XAxis dataKey="nerWeight" tickFormatter={(value) => Number(value).toFixed(2)} tick={{ fill: "hsl(220 10% 62%)", fontSize: 11 }} axisLine={false} tickLine={false} /><YAxis domain={[0, 1]} tick={{ fill: "hsl(220 10% 62%)", fontSize: 11 }} axisLine={false} tickLine={false} /><Tooltip formatter={(value: number) => value.toFixed(4)} labelFormatter={(value) => `Peso NER: ${Number(value).toFixed(2)}`} contentStyle={{ background: "hsl(222 20% 10%)", border: "1px solid hsl(222 16% 19%)", borderRadius: 10, color: "#fff" }} /><Legend /><Line type="monotone" dataKey="precisionAtK" name={`P@${config.topK}`} stroke="#818cf8" strokeWidth={2} dot={{ r: 3 }} /><Line type="monotone" dataKey="recallAtK" name={`Recall@${config.topK}`} stroke="#34d399" strokeWidth={2} dot={{ r: 3 }} /><Line type="monotone" dataKey="f1AtK" name={`F1@${config.topK}`} stroke="#fbbf24" strokeWidth={2} dot={{ r: 3 }} /></RechartsLineChart></ResponsiveContainer></div></> : <div className="mt-5 flex items-center gap-3 rounded-lg border border-dashed border-border p-4 text-xs text-muted-foreground"><Info size={16} />Configure o intervalo e execute o sweep. Sem julgamentos, o sistema exibirá apenas score médio.</div>}</CardContent></Card>

      <Card className="mt-5"><CardContent className="p-5"><div className="mb-4 flex items-center gap-2"><Table2 size={16} className="text-indigo-300" /><h2 className="font-semibold">Documentos recuperados</h2></div>{results.length ? <div className="overflow-x-auto"><table className="w-full min-w-[820px] text-left text-sm"><thead className="border-b border-border text-xs text-muted-foreground"><tr><th className="px-3 py-3">Consulta</th><th className="px-3 py-3">Método</th><th className="px-3 py-3">Rank</th><th className="px-3 py-3">Documento</th><th className="px-3 py-3">Score</th><th className="px-3 py-3">NER</th><th className="px-3 py-3">TF-IDF</th></tr></thead><tbody>{results.map((row, index) => <tr key={`${row.query}-${row.method}-${row.documentId}-${index}`} className="border-b border-border/60"><td className="max-w-[170px] truncate px-3 py-3">{row.query}</td><td className="px-3 py-3">{methodLabels[row.method as ExperimentMethod] || row.method}</td><td className="px-3 py-3 font-mono text-muted-foreground">{row.rank}</td><td className="max-w-[260px] truncate px-3 py-3" title={row.documentId}>{row.documentTitle || row.documentId}</td><td className="px-3 py-3 font-mono text-indigo-200">{formatScore(row.score)}</td><td className="px-3 py-3 font-mono text-cyan-200">{formatScore(row.nerScore)}</td><td className="px-3 py-3 font-mono text-violet-200">{formatScore(row.tfidfScore)}</td></tr>)}</tbody></table></div> : <Empty text="Os documentos retornados pelos métodos aparecerão aqui." />}</CardContent></Card>
    </div>
  );
}

function Field({ label, children }: { label: string; children: React.ReactNode }) {
  return <label className="block"><span className="mb-1.5 block text-xs font-medium text-muted-foreground">{label}</span>{children}</label>;
}

function Stat({ label, value, detail }: { label: string; value: string; detail: string }) {
  return <div className="rounded-lg border border-border bg-background/35 p-3"><div className="text-[11px] text-muted-foreground">{label}</div><div className="mt-1 text-xl font-semibold tracking-tight">{value}</div><div className="mt-1 truncate text-[11px] text-muted-foreground" title={detail}>{detail}</div></div>;
}

function Empty({ text }: { text: string }) {
  return <div className="flex items-center gap-3 rounded-lg border border-dashed border-border p-4 text-xs text-muted-foreground"><Info size={16} />{text}</div>;
}

const methodColors: Record<ExperimentMethod, string> = {
  ner: "#67e8f9",
  tfidf: "#a78bfa",
  hybrid: "#fbbf24",
  embeddings: "#34d399",
};

function MetricQueryChart({
  title,
  description,
  data,
  methods,
  suffix,
}: {
  title: string;
  description: string;
  data: Array<Record<string, string | number>>;
  methods: ExperimentMethod[];
  suffix: "R@K" | "F1@K";
}) {
  return <Card><CardContent className="p-5"><div className="mb-5 flex items-center justify-between"><div><h2 className="font-semibold">{title}</h2><p className="mt-1 text-xs text-muted-foreground">{description}</p></div><LineChart size={18} className="text-muted-foreground" /></div><div className="h-60"><ResponsiveContainer width="100%" height="100%"><RechartsLineChart data={data} margin={{ left: -20, right: 10 }}><CartesianGrid strokeDasharray="3 3" stroke="hsl(222 16% 19%)" vertical={false} /><XAxis dataKey="query" tick={{ fill: "hsl(220 10% 62%)", fontSize: 10 }} axisLine={false} tickLine={false} /><YAxis domain={[0, 1]} tick={{ fill: "hsl(220 10% 62%)", fontSize: 11 }} axisLine={false} tickLine={false} /><Tooltip formatter={(value) => typeof value === "number" ? value.toFixed(4) : value} contentStyle={{ background: "hsl(222 20% 10%)", border: "1px solid hsl(222 16% 19%)", borderRadius: 10, color: "#fff" }} /><Legend />{methods.map((method) => <Line key={method} type="monotone" dataKey={`${methodLabels[method]} ${suffix}`} name={`${methodLabels[method]} ${suffix}`} stroke={methodColors[method]} strokeWidth={2} dot={{ r: 3 }} />)}</RechartsLineChart></ResponsiveContainer></div></CardContent></Card>;
}

function MetricCurveChart({
  title,
  data,
  methods,
  suffix,
}: {
  title: string;
  data: Array<Record<string, string | number>>;
  methods: ExperimentMethod[];
  suffix: "P@K" | "R@K";
}) {
  return <Card><CardContent className="p-5"><div className="mb-5 flex items-center justify-between"><div><h2 className="font-semibold">{title}</h2><p className="mt-1 text-xs text-muted-foreground">Média das consultas para cada posição do ranking.</p></div><LineChart size={18} className="text-muted-foreground" /></div><div className="h-60"><ResponsiveContainer width="100%" height="100%"><RechartsLineChart data={data} margin={{ left: -20, right: 10 }}><CartesianGrid strokeDasharray="3 3" stroke="hsl(222 16% 19%)" vertical={false} /><XAxis dataKey="k" label={{ value: "K", position: "insideBottomRight", offset: -5 }} tick={{ fill: "hsl(220 10% 62%)", fontSize: 11 }} axisLine={false} tickLine={false} /><YAxis domain={[0, 1]} tick={{ fill: "hsl(220 10% 62%)", fontSize: 11 }} axisLine={false} tickLine={false} /><Tooltip formatter={(value) => typeof value === "number" ? value.toFixed(4) : value} contentStyle={{ background: "hsl(222 20% 10%)", border: "1px solid hsl(222 16% 19%)", borderRadius: 10, color: "#fff" }} /><Legend />{methods.map((method) => <Line key={method} type="monotone" dataKey={`${methodLabels[method]} ${suffix}`} name={`${methodLabels[method]} ${suffix}`} stroke={methodColors[method]} strokeWidth={2} dot={{ r: 3 }} />)}</RechartsLineChart></ResponsiveContainer></div></CardContent></Card>;
}
