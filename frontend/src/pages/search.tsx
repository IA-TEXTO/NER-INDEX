import { useEffect, useRef, useState, type FormEvent } from "react";
import { AlertCircle, Command, Filter, Keyboard, Search as SearchIcon, SlidersHorizontal, Sparkles } from "lucide-react";
import type { SearchResponse, SearchResult, SeparateSearchResponse, HybridConfig, RetrievalMethod } from "../types";
import { useSearch } from "../hooks/useSearch";
import { PageIntro } from "../components/page-intro";
import { SearchResultCard } from "../components/search-result-card";
import { Button } from "../components/ui/button";
import { Card, CardContent } from "../components/ui/card";
import { EmptyState } from "../components/ui/empty-state";
import { Input } from "../components/ui/input";
import { Slider } from "../components/ui/slider";
import { Skeleton } from "../components/ui/skeleton";
import { Badge } from "../components/ui/badge";

const methods: Array<{ id: RetrievalMethod; label: string; description: string }> = [
  { id: "ner", label: "NER", description: "Entidades" },
  { id: "bm25", label: "BM25", description: "Lexical" },
  { id: "hybrid", label: "Híbrido", description: "NER + BM25" },
  { id: "embeddings", label: "Embeddings", description: "Semântico" },
  { id: "separate", label: "Comparar", description: "Dois rankings" },
];

export function SearchPage() {
  const [query, setQuery] = useState("");
  const [submittedQuery, setSubmittedQuery] = useState("");
  const [method, setMethod] = useState<RetrievalMethod>("hybrid");
  const [result, setResult] = useState<SearchResponse | SeparateSearchResponse | null>(null);
  const [config, setConfig] = useState<HybridConfig>({
    nerWeight: 0.5,
    bm25Weight: 0.5,
    topK: 10,
    minScore: 0,
    nerThreshold: 85,
  });
  const inputRef = useRef<HTMLInputElement>(null);
  const search = useSearch();

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        inputRef.current?.focus();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  function updateNerWeight(value: number) {
    const nerWeight = Math.round(value * 100) / 100;
    if (submittedQuery && method === "hybrid") setResult(null);
    setConfig((current) => ({ ...current, nerWeight, bm25Weight: Math.round((1 - nerWeight) * 100) / 100 }));
  }

  function updateBM25Weight(value: number) {
    const bm25Weight = Math.round(value * 100) / 100;
    if (submittedQuery && method === "hybrid") setResult(null);
    setConfig((current) => ({ ...current, bm25Weight, nerWeight: Math.round((1 - bm25Weight) * 100) / 100 }));
  }

  // Reexecute the active hybrid query after the slider settles. Without this,
  // only the displayed formula changed while the previous API response stayed
  // on screen, making it appear that the weights had no effect.
  useEffect(() => {
    if (!submittedQuery || method !== "hybrid") return;
    const timer = window.setTimeout(() => {
      search.mutateAsync({ query: submittedQuery, method, config })
        .then(setResult)
        .catch(() => {
          // The mutation already exposes the error state rendered below.
        });
    }, 350);
    return () => window.clearTimeout(timer);
  }, [config.nerWeight, config.bm25Weight]);

  async function submit(event?: FormEvent) {
    event?.preventDefault();
    const cleanQuery = query.trim();
    if (!cleanQuery) return;
    setSubmittedQuery(cleanQuery);
    const data = await search.mutateAsync({ query: cleanQuery, method, config });
    setResult(data);
  }

  const results = result && "results" in result ? result.results : [];
  const separate = result && "ner" in result ? result : null;

  return (
    <div>
      <PageIntro
        eyebrow="Retrieval workspace"
        title="Pesquisar documentos"
        description="Execute NER, BM25, embeddings, o Hybrid explicável ou compare os rankings NER/BM25 simultaneamente."
        action={<Badge variant="muted"><Keyboard size={13} /> Ctrl + K</Badge>}
      />

      <Card className="overflow-hidden border-primary/20">
        <CardContent className="p-3 sm:p-4">
          <form onSubmit={submit} className="flex flex-col gap-3 sm:flex-row">
            <div className="relative flex-1">
              <SearchIcon className="absolute left-4 top-1/2 -translate-y-1/2 text-muted-foreground" size={19} />
              <Input ref={inputRef} value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Digite sua consulta..." className="h-12 border-transparent bg-background/70 pl-11 pr-4 text-base focus:border-primary/50" />
            </div>
            <Button type="submit" size="lg" disabled={!query.trim() || search.isPending}><SearchIcon size={17} />{search.isPending ? "Pesquisando…" : "Buscar"}</Button>
          </form>
        </CardContent>
      </Card>

      <div className="mt-5 grid gap-5 xl:grid-cols-[minmax(0,1fr)_300px]">
        <div>
          <div className="mb-5 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
            <div>
              <div className="text-sm font-semibold">Método de recuperação</div>
              <div className="mt-1 text-xs text-muted-foreground">Escolha como a consulta será avaliada.</div>
            </div>
            <div className="grid grid-cols-5 rounded-lg border border-border bg-surface p-1">
              {methods.map((item) => (
                <button key={item.id} onClick={() => { setMethod(item.id); setResult(null); }} className={"rounded-md px-3 py-2 text-xs transition " + (method === item.id ? "bg-primary text-primary-foreground shadow-sm" : "text-muted-foreground hover:text-foreground")}>
                  <span className="block font-medium">{item.label}</span><span className={"mt-0.5 hidden text-[10px] sm:block " + (method === item.id ? "text-indigo-100" : "text-muted-foreground/70")}>{item.description}</span>
                </button>
              ))}
            </div>
          </div>

          {method === "hybrid" && (
            <Card className="mb-5">
              <CardContent className="p-5">
                <div className="mb-5 flex items-center justify-between">
                  <div className="flex items-center gap-3"><div className="rounded-lg bg-indigo-400/10 p-2 text-indigo-300"><SlidersHorizontal size={17} /></div><div><div className="text-sm font-semibold">Configuração da busca híbrida</div><div className="text-xs text-muted-foreground">Os pesos somam obrigatoriamente 1.0. A busca é reexecutada após alterar um slider.</div></div></div>
                  <button className="text-xs text-indigo-300 hover:text-indigo-200" onClick={() => setConfig((current) => ({ ...current, nerWeight: 0.5, bm25Weight: 0.5 }))}>Restaurar pesos</button>
                </div>
                <div className="grid gap-6 md:grid-cols-2">
                  <WeightControl label="Peso NER" value={config.nerWeight} color="bg-cyan-400" onChange={updateNerWeight} />
                  <WeightControl label="Peso BM25" value={config.bm25Weight} color="bg-violet-400" onChange={updateBM25Weight} />
                </div>
                <div className="mt-5 rounded-lg border border-border bg-background/40 p-3 text-center font-mono text-xs text-muted-foreground">Hybrid Score = <span className="text-cyan-300">{config.nerWeight.toFixed(2)} × NER</span> + <span className="text-violet-300">{config.bm25Weight.toFixed(2)} × BM25</span></div>
              </CardContent>
            </Card>
          )}

          <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2 text-sm font-semibold"><Filter size={15} className="text-muted-foreground" />Parâmetros</div>
            <div className="flex flex-wrap items-center gap-3 text-xs text-muted-foreground">
              <label className="flex items-center gap-2">Top-K <input type="number" min={1} max={100} value={config.topK} onChange={(event) => setConfig((current) => ({ ...current, topK: Number(event.target.value) || 1 }))} className="h-8 w-16 rounded-md border border-border bg-surface px-2 text-center text-foreground" /></label>
              <label className="flex items-center gap-2">Threshold NER <input type="number" min={0} max={100} step={1} value={config.nerThreshold} onChange={(event) => setConfig((current) => ({ ...current, nerThreshold: Math.max(0, Math.min(100, Number(event.target.value) || 0)) }))} className="h-8 w-16 rounded-md border border-border bg-surface px-2 text-center text-foreground" /></label>
              <label className="flex items-center gap-2">Min score <input type="number" min={0} max={1} step={0.01} value={config.minScore} onChange={(event) => setConfig((current) => ({ ...current, minScore: Number(event.target.value) }))} className="h-8 w-16 rounded-md border border-border bg-surface px-2 text-center text-foreground" /></label>
            </div>
          </div>

          {search.isError && <div className="mb-5 flex items-start gap-3 rounded-xl border border-amber-400/20 bg-amber-400/5 p-4 text-sm text-amber-200"><AlertCircle size={18} className="mt-0.5 shrink-0" /><div><div className="font-medium">Não foi possível realizar a busca.</div><div className="mt-1 text-xs text-amber-200/70">{search.error instanceof Error ? search.error.message : "Verifique se a API está disponível."}</div></div></div>}

          {search.isPending && <div className="space-y-3">{[1, 2, 3].map((item) => <Skeleton key={item} className="h-48 w-full" />)}</div>}
          {!search.isPending && !search.isError && submittedQuery && separate && (
            <div className="grid gap-5 lg:grid-cols-2">
              <ResultColumn title="NER / Entity Search" color="text-cyan-300" results={separate.ner.results} query={submittedQuery} />
              <ResultColumn title="BM25 / Lexical" color="text-violet-300" results={separate.bm25.results} query={submittedQuery} />
            </div>
          )}
          {!search.isPending && !search.isError && submittedQuery && !separate && results.length > 0 && <div className="space-y-3">{results.map((item) => <SearchResultCard key={item.documentId + item.rank} result={item} query={submittedQuery} />)}</div>}
          {!search.isPending && !search.isError && submittedQuery && !separate && results.length === 0 && <EmptyState title="Nenhum documento encontrado" description="Tente ajustar a consulta, o método ou o score mínimo." />}
          {!submittedQuery && <EmptyState title="Comece uma busca" description="Digite uma consulta para recuperar documentos do corpus indexado." action={<Sparkles size={18} className="text-indigo-300" />} />}
        </div>

        <aside className="space-y-4">
          <Card><CardContent className="p-5"><div className="mb-4 flex items-center gap-2 text-sm font-semibold"><Command size={16} className="text-indigo-300" />Como interpretar</div><div className="space-y-4 text-xs leading-5 text-muted-foreground"><div><span className="font-medium text-cyan-300">NER</span> encontra entidades e variantes normalizadas.</div><div><span className="font-medium text-violet-300">BM25</span> mede a similaridade dos termos do texto.</div><div><span className="font-medium text-amber-300">Hybrid</span> mostra a contribuição de NER e BM25 no score final.</div><div><span className="font-medium text-emerald-300">Embeddings</span> recupera por proximidade semântica sem entrar no Hybrid.</div></div></CardContent></Card>
          {result && "weights" in result && result.weights && <Card><CardContent className="p-5"><div className="mb-4 text-sm font-semibold">Configuração registrada</div><div className="space-y-3 text-xs"><div className="flex justify-between"><span className="text-muted-foreground">NER weight</span><span className="font-mono text-cyan-300">{result.weights.ner.toFixed(2)}</span></div><div className="flex justify-between"><span className="text-muted-foreground">BM25 weight</span><span className="font-mono text-violet-300">{result.weights.bm25.toFixed(2)}</span></div><div className="flex justify-between"><span className="text-muted-foreground">Documentos</span><span className="font-mono">{results.length}</span></div></div></CardContent></Card>}
        </aside>
      </div>
    </div>
  );
}

function WeightControl({ label, value, color, onChange }: { label: string; value: number; color: string; onChange: (value: number) => void }) {
  return <div><div className="mb-3 flex justify-between text-xs"><span className="text-muted-foreground">{label}</span><span className="font-mono font-semibold">{value.toFixed(2)}</span></div><div className="flex items-center gap-3"><input type="range" min={0} max={1} step={0.01} value={value} onChange={(event) => onChange(Number(event.target.value))} className={"h-1.5 w-full cursor-pointer appearance-none rounded-full bg-muted accent-primary " + color} /><span className="w-10 text-right font-mono text-xs text-muted-foreground">{Math.round(value * 100)}%</span></div></div>;
}

function ResultColumn({ title, color, results, query }: { title: string; color: string; results: SearchResult[]; query: string }) {
  return <div><div className="mb-3 flex items-center justify-between"><h3 className={"text-sm font-semibold " + color}>{title}</h3><Badge variant="muted">{results.length} resultados</Badge></div><div className="space-y-3">{results.length ? results.map((item) => <SearchResultCard key={item.documentId + item.rank} result={item} query={query} />) : <EmptyState title="Nenhum resultado" description="A estratégia não retornou documentos." />}</div></div>;
}
