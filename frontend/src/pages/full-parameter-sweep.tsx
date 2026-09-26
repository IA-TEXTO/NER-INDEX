import { useMemo, useState, type ReactNode } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { FlaskConical, Play, Table2, TrendingUp } from "lucide-react";
import { PageIntro } from "../components/page-intro";
import { Badge } from "../components/ui/badge";
import { Button } from "../components/ui/button";
import { Card, CardContent } from "../components/ui/card";
import {
  getFullParameterSweepResults,
  getFullParameterSweepStatus,
  listPersistedCorpora,
  startFullParameterSweep,
  type FullParameterSweepConfiguration,
  type FullParameterSweepJob,
} from "../api/experiments";

const P_AT_KS = [1, 3, 5, 10] as const;

function pAtK(row: FullParameterSweepConfiguration, k: (typeof P_AT_KS)[number]) {
  return Number(row.p_at_k?.[String(k) as keyof typeof row.p_at_k] || 0);
}

function meanPAtK(row: FullParameterSweepConfiguration) {
  return Number(row.mean_p_at_k || 0);
}

function selectionPAt10(row: FullParameterSweepConfiguration) {
  return pAtK(row, 10);
}

function format(value: number) {
  return value.toFixed(4);
}

export function FullParameterSweepPage() {
  const [corpusId, setCorpusId] = useState("");
  const [lexicalMethod, setLexicalMethod] = useState<"bm25" | "tfidf">("bm25");
  const [jobId, setJobId] = useState(() => window.localStorage.getItem("bertindex-full-sweep-job") || "");
  const [groupingFilter, setGroupingFilter] = useState("");
  const [searchFilter, setSearchFilter] = useState("");
  const [error, setError] = useState("");

  const corporaQuery = useQuery({
    queryKey: ["persisted-experiment-corpora"],
    queryFn: listPersistedCorpora,
    staleTime: 10_000,
  });
  const statusQuery = useQuery({
    queryKey: ["full-parameter-sweep-status", jobId],
    queryFn: () => getFullParameterSweepStatus(jobId),
    enabled: Boolean(jobId),
    refetchInterval: (query) => {
      const status = query.state.data?.status;
      return status === "queued" || status === "running" ? 3_000 : false;
    },
  });
  const reportQuery = useQuery({
    queryKey: ["full-parameter-sweep-results", jobId],
    queryFn: () => getFullParameterSweepResults(jobId),
    enabled: statusQuery.data?.status === "completed",
  });
  const startMutation = useMutation({ mutationFn: startFullParameterSweep });

  const job: FullParameterSweepJob | undefined = statusQuery.data || startMutation.data;
  const report = reportQuery.data;
  const groupingValues = report?.grouping_thresholds || [60, 70, 80, 90, 100];
  const searchValues = report?.search_thresholds || [50, 60, 70, 80, 90, 100];
  const selectedGrouping = Number(groupingFilter || groupingValues[0]);
  const selectedSearch = Number(searchFilter || searchValues[0]);

  const rowsForFilters = useMemo(
    () => (report?.configurations || [])
      .filter((row) => row.grouping_threshold === selectedGrouping && row.search_threshold === selectedSearch)
      .sort((left, right) => selectionPAt10(right) - selectionPAt10(left)),
    [report, selectedGrouping, selectedSearch],
  );
  const bestByGrouping = useMemo(
    () => groupingValues.map((grouping) => {
      const best = (report?.configurations || [])
        .filter((row) => row.grouping_threshold === grouping)
        .reduce<FullParameterSweepConfiguration | undefined>(
          (current, row) => !current || selectionPAt10(row) > selectionPAt10(current) ? row : current,
          undefined,
        );
      return { label: `${grouping}%`, value: best ? selectionPAt10(best) : 0 };
    }),
    [report, groupingValues],
  );
  const bestBySearch = useMemo(
    () => searchValues.map((search) => {
      const best = (report?.configurations || [])
        .filter((row) => row.grouping_threshold === selectedGrouping && row.search_threshold === search)
        .reduce<FullParameterSweepConfiguration | undefined>(
          (current, row) => !current || selectionPAt10(row) > selectionPAt10(current) ? row : current,
          undefined,
        );
      return { label: `${search}%`, value: best ? selectionPAt10(best) : 0 };
    }),
    [report, searchValues, selectedGrouping],
  );
  const topConfigurations = useMemo(
    () => [...(report?.configurations || [])]
      .sort((left, right) => selectionPAt10(right) - selectionPAt10(left))
      .slice(0, 12)
      .map((row) => ({
        label: `I${row.grouping_threshold} B${row.search_threshold} N${row.ner_weight}/${row.bm25_weight}`,
        value: selectionPAt10(row),
      })),
    [report],
  );
  const best = report?.best.precision_at_10;

  async function start() {
    if (!corpusId) return;
    setError("");
    try {
      const started = await startMutation.mutateAsync({ corpus_id: corpusId, lexical_method: lexicalMethod });
      window.localStorage.setItem("bertindex-full-sweep-job", started.job_id);
      setJobId(started.job_id);
    } catch (exception) {
      setError(exception instanceof Error ? exception.message : "Não foi possível iniciar o sweep.");
    }
  }

  return <div className="space-y-5">
    <PageIntro
      eyebrow="P@10 · BERTimbau"
      title="Sweep completo NER + busca lexical"
      description="Todas as métricas P@K são registradas; a configuração vencedora é escolhida exclusivamente por P@10, usando os julgamentos de relevância do corpus selecionado."
    />

    <Card>
      <CardContent className="space-y-4 p-5">
        <div className="flex items-start gap-3">
          <FlaskConical size={20} className="mt-0.5 text-indigo-300" />
          <div>
            <h2 className="font-semibold">Nova execução</h2>
            <p className="text-sm text-muted-foreground">150 configurações: busca de 50% a 100%, indexação de 60% a 100% e NER de 10% a 50%; o método lexical escolhido recebe o peso complementar.</p>
          </div>
        </div>
        <div className="rounded-lg border border-cyan-400/25 bg-cyan-400/5 px-3 py-2 text-sm text-cyan-100">
          Modelo obrigatório: <strong>BERTimbau LeNER-Br</strong> local (GPU). O sweep reindexa documentos e extrai entidades das consultas com este modelo.
        </div>
        <Control label="Corpus com qrels">
          <select className="h-10 w-full rounded-lg border border-border bg-background px-3 text-sm" value={corpusId} onChange={(event) => { const id = event.target.value; setCorpusId(id); setLexicalMethod(corporaQuery.data?.corpora.find((corpus) => corpus.id === id)?.lexical_method || "bm25"); }} disabled={job?.status === "queued" || job?.status === "running"}>
            <option value="">Selecionar corpus…</option>
            {(corporaQuery.data?.corpora || []).map((corpus) => <option key={corpus.id} value={corpus.id} disabled={!corpus.queries || !corpus.qrels}>{corpus.active ? "● " : "○ "}{corpus.title} · {corpus.documents.toLocaleString("pt-BR")} documentos{corpus.queries && corpus.qrels ? "" : " · sem qrels"}</option>)}
          </select>
        </Control>
        <Control label="Método lexical do cruzamento">
          <select className="h-10 w-full rounded-lg border border-border bg-background px-3 text-sm" value={lexicalMethod} onChange={(event) => setLexicalMethod(event.target.value as "bm25" | "tfidf")} disabled={job?.status === "queued" || job?.status === "running" || startMutation.isPending}>
            <option value="bm25">BM25 Okapi</option>
            <option value="tfidf">TF-IDF (similaridade de cosseno)</option>
          </select>
        </Control>
        <div className="flex flex-wrap items-center justify-between gap-3">
          <p className="text-xs text-muted-foreground">P@1, P@3, P@5 e P@10 são medidos; somente P@10 escolhe a melhor configuração. Os qrels são vinculados ao corpus selecionado; o índice lexical escolhido é preparado antes da execução.</p>
          <Button onClick={start} disabled={!corpusId || startMutation.isPending || job?.status === "queued" || job?.status === "running"}>{job?.status === "queued" || job?.status === "running" ? "Sweep em execução…" : "Iniciar sweep"}<Play size={15} /></Button>
        </div>
        {error && <Notice tone="warning">{error}</Notice>}
        {corporaQuery.isError && <Notice tone="warning">Não foi possível carregar os corpora.</Notice>}
      </CardContent>
    </Card>

    {job && <Card>
      <CardContent className="space-y-3 p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div><h2 className="font-semibold">Status da execução</h2><p className="text-xs text-muted-foreground">Corpus: {job.corpus_id} · Benchmark: {job.benchmark} · Método lexical: {(job.lexical_method || "bm25").toUpperCase()} · Modelo: {job.ner_model || "BERTimbau LeNER-Br"}</p></div>
          <Badge variant={job.status === "completed" ? "success" : job.status === "failed" ? "warning" : "purple"}>{job.status === "completed" ? "Concluído" : job.status === "failed" ? "Falhou" : "Em execução"}</Badge>
        </div>
        <div className="h-2 overflow-hidden rounded-full bg-muted"><div className="h-full bg-primary transition-all" style={{ width: `${job.progress}%` }} /></div>
        <div className="flex flex-wrap justify-between gap-2 text-xs text-muted-foreground"><span>{job.progress}% · {job.completed_grouping_runs}/{job.total_grouping_runs} reindexações</span><span>{job.configuration_count.toLocaleString("pt-BR")} configurações</span></div>
        <p className="text-sm text-muted-foreground">{job.message}</p>
      </CardContent>
    </Card>}
    {statusQuery.isError && <Notice tone="warning">Não foi possível recuperar o status salvo do sweep.</Notice>}
    {reportQuery.isError && <Notice tone="warning">O sweep concluiu, mas o relatório não pôde ser carregado.</Notice>}

    {report && report.report_version !== 4 && <Notice tone="warning">Este relatório usa um protocolo anterior ou não registra o método lexical. Execute um novo sweep para avaliar BM25 ou TF-IDF e selecionar por P@10.</Notice>}
    {report?.report_version === 4 && <>
      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <Stat label="Métrica de seleção" value="P@10" detail="Média macro das consultas avaliáveis" />
        <Stat label="Melhor P@10" value={best ? format(selectionPAt10(best)) : "—"} detail={report.benchmark} />
        <Stat label="Melhor indexação" value={best ? `${best.grouping_threshold}%` : "—"} detail={best ? `Busca ${best.search_threshold}%` : "—"} />
        <Stat label="Melhores pesos" value={best ? `${best.ner_weight}% / ${best.bm25_weight}%` : "—"} detail={`NER / ${report.lexical_method.toUpperCase()}`} />
      </div>
      <Notice>Configuração vencedora já aplicada ao corpus: método {report.lexical_method.toUpperCase()}, indexação {report.applied_configuration.grouping_threshold}%, threshold {report.applied_configuration.search_threshold}%, NER/{report.lexical_method.toUpperCase()} {report.applied_configuration.ner_weight}%/{report.applied_configuration.bm25_weight}%, min score 0 e Top-K 10.</Notice>

      <Card>
        <CardContent className="space-y-4 p-5">
          <div className="flex items-center gap-2"><TrendingUp size={17} className="text-indigo-300" /><div><h2 className="font-semibold">Tendência de P@10</h2><p className="text-xs text-muted-foreground">Cada ponto usa a melhor distribuição de pesos por P@10 naquela combinação.</p></div></div>
          <div className="grid gap-3 md:grid-cols-2">
            <Control label="Similaridade na indexação"><select className="h-10 w-full rounded-lg border border-border bg-background px-3 text-sm" value={String(selectedGrouping)} onChange={(event) => setGroupingFilter(event.target.value)}>{groupingValues.map((value) => <option key={value} value={value}>{value}%</option>)}</select></Control>
            <Control label="Threshold de busca"><select className="h-10 w-full rounded-lg border border-border bg-background px-3 text-sm" value={String(selectedSearch)} onChange={(event) => setSearchFilter(event.target.value)}>{searchValues.map((value) => <option key={value} value={value}>{value}%</option>)}</select></Control>
          </div>
          <div className="grid gap-5 xl:grid-cols-2">
            <Chart title="Melhor P@10 por similaridade na indexação" data={bestByGrouping} />
            <Chart title={`Melhor P@10 por threshold de busca (indexação ${selectedGrouping}%)`} data={bestBySearch} />
          </div>
        </CardContent>
      </Card>

      <div className="grid gap-5 xl:grid-cols-[minmax(0,1.1fr)_minmax(0,.9fr)]">
        <Card><CardContent className="p-5"><div className="mb-4 flex items-center gap-2"><TrendingUp size={17} className="text-indigo-300" /><div><h2 className="font-semibold">Top 12 por P@10</h2><p className="text-xs text-muted-foreground">I = indexação, B = busca, N = NER/{report.lexical_method.toUpperCase()}.</p></div></div><div className="h-80"><ResponsiveContainer width="100%" height="100%"><BarChart data={topConfigurations} layout="vertical" margin={{ left: 10, right: 25 }}><CartesianGrid strokeDasharray="3 3" stroke="currentColor" opacity={0.12} /><XAxis type="number" domain={[0, 1]} tickFormatter={(value) => Number(value).toFixed(2)} /><YAxis type="category" dataKey="label" width={135} tick={{ fontSize: 11 }} /><Tooltip formatter={(value) => format(Number(value))} /><Bar dataKey="value" radius={[0, 4, 4, 0]}>{topConfigurations.map((entry, index) => <Cell key={entry.label} fill={index === 0 ? "#22d3ee" : "#818cf8"} />)}</Bar></BarChart></ResponsiveContainer></div></CardContent></Card>
        <Card><CardContent className="p-5"><h2 className="font-semibold">Cobertura das reindexações</h2><p className="mb-4 text-xs text-muted-foreground">A busca e a avaliação P@K usam o corpus inteiro; esta seção só mostra a cobertura NER.</p><div className="space-y-3">{report.grouping_runs.map((run) => <div key={run.grouping_threshold} className="rounded-lg border border-border bg-background/40 p-3"><div className="flex justify-between gap-3 text-sm"><span>Indexação {run.grouping_threshold}%</span><span className="font-mono">{run.corpus_documents.toLocaleString("pt-BR")} docs no corpus</span></div><p className="mt-1 text-xs text-muted-foreground">{run.ner_documents_with_mentions.toLocaleString("pt-BR")} com menções NER · {run.evaluable_queries} consultas avaliáveis</p></div>)}</div></CardContent></Card>
      </div>

      <Card>
        <CardContent className="p-5">
          <div className="mb-4 flex items-center gap-2"><Table2 size={17} className="text-indigo-300" /><div><h2 className="font-semibold">Distribuição de pesos</h2><p className="text-xs text-muted-foreground">Peso NER/{report.lexical_method.toUpperCase()}; as cinco distribuições para indexação {selectedGrouping}% e busca {selectedSearch}%. Use os filtros acima para percorrer as 150 configurações.</p></div></div>
          <div className="overflow-x-auto"><table className="w-full min-w-[860px] text-left text-sm"><thead className="border-b border-border text-xs text-muted-foreground"><tr><th className="px-3 py-3">NER</th><th className="px-3 py-3">{report.lexical_method.toUpperCase()}</th><th className="px-3 py-3">Peso efetivo NER/{report.lexical_method.toUpperCase()}</th>{P_AT_KS.map((k) => <th key={k} className="px-3 py-3">P@{k}</th>)}<th className="px-3 py-3">Média P@K</th></tr></thead><tbody>{rowsForFilters.map((row) => <tr key={`${row.ner_weight}-${row.bm25_weight}`} className="border-b border-border/60"><td className="px-3 py-3 font-mono">{row.ner_weight}%</td><td className="px-3 py-3 font-mono">{row.bm25_weight}%</td><td className="px-3 py-3 font-mono">{row.effective_ner_weight.toFixed(2)} / {row.effective_bm25_weight.toFixed(2)}</td>{P_AT_KS.map((k) => <td key={k} className="px-3 py-3 font-mono">{format(pAtK(row, k))}</td>)}<td className="px-3 py-3 font-mono text-cyan-300">{format(meanPAtK(row))}</td></tr>)}</tbody></table></div>
        </CardContent>
      </Card>
    </>}
  </div>;
}

function Control({ label, children }: { label: string; children: ReactNode }) {
  return <label className="block text-sm font-medium"><span className="mb-2 block text-xs text-muted-foreground">{label}</span>{children}</label>;
}

function Notice({ children, tone }: { children: ReactNode; tone?: "warning" }) {
  return <div className={tone === "warning" ? "rounded-lg border border-amber-400/30 bg-amber-400/5 px-3 py-2 text-sm text-amber-200" : "rounded-lg border border-border px-3 py-2 text-sm"}>{children}</div>;
}

function Stat({ label, value, detail }: { label: string; value: string; detail: string }) {
  return <Card><CardContent className="p-4"><p className="text-xs text-muted-foreground">{label}</p><p className="mt-1 text-xl font-semibold">{value}</p><p className="mt-1 text-xs text-muted-foreground">{detail}</p></CardContent></Card>;
}

function Chart({ title, data }: { title: string; data: Array<{ label: string; value: number }> }) {
  return <div><h3 className="mb-3 text-sm font-medium">{title}</h3><div className="h-64"><ResponsiveContainer width="100%" height="100%"><LineChart data={data}><CartesianGrid strokeDasharray="3 3" stroke="currentColor" opacity={0.12} /><XAxis dataKey="label" /><YAxis domain={[0, 1]} tickFormatter={(value) => Number(value).toFixed(1)} /><Tooltip formatter={(value) => format(Number(value))} /><Line type="monotone" dataKey="value" stroke="#22d3ee" strokeWidth={2} dot={{ r: 4 }} /></LineChart></ResponsiveContainer></div></div>;
}
