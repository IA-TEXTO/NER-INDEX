import { useEffect, useState } from "react";
import { ArrowDown, Check, Database, FileText, Loader2, Network, RefreshCw, ScanText, Sparkles } from "lucide-react";
import { PageIntro } from "../components/page-intro";
import { Button } from "../components/ui/button";
import { Card, CardContent } from "../components/ui/card";
import { Badge } from "../components/ui/badge";
import { Progress } from "../components/ui/progress";
import { rebuildEmbeddings, rebuildBM25 } from "../api/search";
import { getNERCorpora, getNERModels, reindexNER, type NERCorpusOption, type NERModelOption } from "../api/documents";

const nerSteps = ["Documento", "OCR", "Texto", "NER", "Normalização", "Índice NER"];
const bm25Steps = ["Documento", "Texto", "Pré-processamento", "BM25", "Índice BM25"];
const embeddingSteps = ["Documento", "Texto", "Modelo semântico", "Vetores normalizados", "Índice Embeddings"];

export function IndexingPage() {
  const [running, setRunning] = useState(false);
  const [message, setMessage] = useState("");
  const [models, setModels] = useState<NERModelOption[]>([]);
  const [selectedModel, setSelectedModel] = useState("");
  const [corpora, setCorpora] = useState<NERCorpusOption[]>([]);
  const [selectedCorpusId, setSelectedCorpusId] = useState("");
  const [allCorpora, setAllCorpora] = useState(false);
  const [groupingThreshold, setGroupingThreshold] = useState(85);
  const [lexicalMethod, setLexicalMethod] = useState<"bm25" | "tfidf">("bm25");

  useEffect(() => {
    Promise.all([getNERModels(), getNERCorpora()])
      .then(([response, corpusResponse]) => {
        setModels(response.models);
        setSelectedModel(response.selected_provider);
        setCorpora(corpusResponse.corpora);
        setSelectedCorpusId(response.corpus_id || corpusResponse.active_corpus_id);
        const selected = corpusResponse.corpora.find((corpus) => corpus.id === (response.corpus_id || corpusResponse.active_corpus_id));
        setLexicalMethod(selected?.lexical_method || "bm25");
        setGroupingThreshold(response.grouping_threshold);
      })
      .catch(() => setMessage("Não foi possível carregar os modelos e corpora NER."));
  }, []);

  async function rebuildNERIndex() {
    if (!selectedModel) return;
    setRunning(true);
    setMessage("");
    try {
      const response = await reindexNER(selectedModel, selectedCorpusId, allCorpora, groupingThreshold, lexicalMethod);
      setMessage(`NER ${models.find((model) => model.id === selectedModel)?.name || selectedModel} + ${response.lexical_method === "tfidf" ? "TF-IDF" : "BM25"} aplicado(s) em ${response.reindexed.length} base(s), com agrupamento por similaridade ≥ ${response.grouping_threshold.toFixed(1)}%.`);
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "Não foi possível reindexar as entidades.");
    } finally {
      setRunning(false);
    }
  }

  async function rebuildEmbeddingsIndex() {
    setRunning(true);
    setMessage("");
    try {
      const response = await rebuildEmbeddings();
      setMessage("Índice de embeddings reconstruído: " + JSON.stringify(response.index));
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "Não foi possível reconstruir o índice de embeddings.");
    } finally {
      setRunning(false);
    }
  }

  async function rebuild() {
    setRunning(true);
    setMessage("");
    try {
      const response = await rebuildBM25(selectedCorpusId || undefined, lexicalMethod);
      setMessage(`Índice ${response.method === "tfidf" ? "TF-IDF" : "BM25"} reconstruído para ${response.corpus_id}: ` + JSON.stringify(response.index));
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "Não foi possível reconstruir o índice.");
    } finally {
      setRunning(false);
    }
  }

  return (
    <div>
      <PageIntro eyebrow="Pipeline control" title="Indexação" description="O texto OCR alimenta os índices de NER, recuperação lexical (BM25 ou TF-IDF) e embeddings." action={<Button onClick={rebuildNERIndex} disabled={running || !selectedModel}><RefreshCw size={16} className={running ? "animate-spin" : ""} />Aplicar configuração</Button>} />

      {message && <div className="mb-5 rounded-xl border border-border bg-surface px-4 py-3 text-sm text-muted-foreground">{message}</div>}

      <div className="grid gap-5 xl:grid-cols-3">
        <PipelineCard title="NER / Entity Index" description="Entidades nomeadas, normalização e menções no PostgreSQL." icon={Network} color="text-cyan-300" steps={nerSteps} />
        <PipelineCard title={`${lexicalMethod === "tfidf" ? "TF-IDF" : "BM25"} / Lexical Index`} description={lexicalMethod === "tfidf" ? "Vetores TF-IDF e similaridade de cosseno sobre o texto completo." : "Índice invertido BM25 de frequências e comprimentos do documento completo."} icon={Sparkles} color="text-violet-300" steps={lexicalMethod === "tfidf" ? ["Documento", "Texto", "Vetorização TF-IDF", "Índice esparso"] : bm25Steps} />
        <PipelineCard title="Embeddings / Semantic Index" description="Vetores semânticos persistidos e consultados por similaridade." icon={Sparkles} color="text-emerald-300" steps={embeddingSteps} />
      </div>

      <Card className="mt-5">
        <CardContent className="p-6">
          <div className="mb-5"><h2 className="font-semibold">Modelo de reconhecimento de entidades</h2><p className="mt-1 text-sm text-muted-foreground">A troca só é aplicada após reindexar; assim, consultas e entidades persistidas usam sempre o mesmo NER.</p></div>
          <div className="grid gap-3 lg:grid-cols-2">
            <label className="block text-sm font-medium">NER selecionado
              <select value={selectedModel} onChange={(event) => setSelectedModel(event.target.value)} disabled={running || !models.length} className="mt-2 h-10 w-full rounded-lg border border-border bg-background px-3 text-sm">
                {!models.length && <option>Carregando modelos…</option>}
                {models.map((model) => <option key={model.id} value={model.id}>{model.name}</option>)}
              </select>
            </label>
            <label className="block text-sm font-medium">Base a reindexar
              <select value={selectedCorpusId} onChange={(event) => { const corpusId = event.target.value; setSelectedCorpusId(corpusId); const corpus = corpora.find((item) => item.id === corpusId); if (corpus) { setGroupingThreshold(corpus.grouping_threshold); setLexicalMethod(corpus.lexical_method || "bm25"); } }} disabled={running || allCorpora || !corpora.length} className="mt-2 h-10 w-full rounded-lg border border-border bg-background px-3 text-sm">
                {!corpora.length && <option>Carregando bases…</option>}
                {corpora.map((corpus) => <option key={corpus.id} value={corpus.id}>{corpus.active ? "● " : "○ "}{corpus.title} · {corpus.documents.toLocaleString("pt-BR")} documentos · {corpus.grouping_threshold.toFixed(0)}%</option>)}
              </select>
            </label>
          </div>
          <div className="mt-4 grid gap-3 lg:grid-cols-2">
            <label className="block text-sm font-medium">Método de indexação lexical
              <select value={lexicalMethod} onChange={(event) => setLexicalMethod(event.target.value as "bm25" | "tfidf")} disabled={running} className="mt-2 h-10 w-full rounded-lg border border-border bg-background px-3 text-sm">
                <option value="bm25">BM25 Okapi</option>
                <option value="tfidf">TF-IDF (cosseno)</option>
              </select>
            </label>
            <div className="rounded-lg border border-border bg-background/35 px-3 py-2 text-xs leading-5 text-muted-foreground">Esta escolha será aplicada junto com o modelo NER e a similaridade ao clicar em “Aplicar e reindexar”.</div>
          </div>
          <div className="mt-4 rounded-xl border border-border bg-background/45 p-4">
            <div className="flex flex-wrap items-center justify-between gap-3"><div><p className="text-sm font-medium">Similaridade para agrupar entidades</p><p className="mt-1 text-xs leading-5 text-muted-foreground">Variantes do mesmo tipo são unificadas quando atingem este valor. O limiar é salvo no corpus e registrado nos relatórios do experimento.</p></div><span className="font-mono text-lg text-cyan-300">{groupingThreshold.toFixed(1)}%</span></div>
            <div className="mt-3 flex items-center gap-3"><input className="w-full accent-cyan-300" type="range" min="50" max="100" step="1" value={groupingThreshold} disabled={running} onChange={(event) => setGroupingThreshold(Number(event.target.value))} /><input className="h-9 w-20 rounded-lg border border-border bg-background px-2 text-sm" type="number" min="50" max="100" step="1" value={groupingThreshold} disabled={running} onChange={(event) => setGroupingThreshold(Math.max(50, Math.min(100, Number(event.target.value) || 50)))} /></div>
          </div>
          {models.find((model) => model.id === selectedModel) && <p className="mt-3 text-xs leading-5 text-muted-foreground">{models.find((model) => model.id === selectedModel)?.description} {models.find((model) => model.id === selectedModel)?.provider === "huggingface" && "A inferência roda na GPU; o download ocorre somente no primeiro uso."}</p>}
          <div className="mt-4 flex flex-wrap items-center gap-4"><label className="flex items-center gap-2 text-xs text-muted-foreground"><input type="checkbox" checked={allCorpora} onChange={(event) => setAllCorpora(event.target.checked)} disabled={running} />Reindexar todas as bases persistidas</label><Button onClick={rebuildNERIndex} disabled={running || !selectedModel || (!allCorpora && !selectedCorpusId)}>{running ? <><Loader2 size={16} className="animate-spin" />Reindexando…</> : <><ScanText size={16} />Aplicar e reindexar</>}</Button></div>
        </CardContent>
      </Card>

      <Card className="mt-5">
        <CardContent className="p-6">
          <div className="mb-5 flex items-center justify-between"><div><h2 className="font-semibold">Ações de indexação</h2><p className="mt-1 text-sm text-muted-foreground">O upload executa OCR + NER + índice lexical escolhido e tenta reconstruir embeddings automaticamente.</p></div><Badge variant="success">Backend conectado</Badge></div>
          <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-4">
            <ActionCard title="Indexar NER + lexical" description="Aplique o modelo, a similaridade e o método BM25/TF-IDF selecionados." icon={Network} onClick={rebuildNERIndex} loading={running} />
            <ActionCard title={`Indexar ${lexicalMethod === "tfidf" ? "TF-IDF" : "BM25"}`} description="Reconstrua o índice lexical do corpus e selecione esse método para as buscas." icon={Database} onClick={rebuild} loading={running} />
            <ActionCard title="Indexar embeddings" description="Reconstrua o índice semântico do corpus atual." icon={Sparkles} onClick={rebuildEmbeddingsIndex} loading={running} />
            <ActionCard title="Indexar tudo" description="Envie documentos e execute os índices independentes." icon={FileText} href="/documents" />
          </div>
        </CardContent>
      </Card>
    </div>
  );
}

function PipelineCard({ title, description, icon: Icon, color, steps }: { title: string; description: string; icon: typeof Network; color: string; steps: string[] }) {
  return <Card><CardContent className="p-6"><div className="mb-6 flex gap-3"><div className={"rounded-lg bg-indigo-400/10 p-2.5 " + color}><Icon size={20} /></div><div><h2 className="font-semibold">{title}</h2><p className="mt-1 text-xs leading-5 text-muted-foreground">{description}</p></div></div><div className="space-y-2">{steps.map((step, index) => <div key={step}><div className="flex items-center gap-3 rounded-lg border border-border bg-background/35 px-3 py-2.5"><div className={"flex h-6 w-6 items-center justify-center rounded-full text-xs " + (index === steps.length - 1 ? "bg-emerald-400/15 text-emerald-300" : "bg-primary/10 text-indigo-300")}>{index === steps.length - 1 ? <Check size={14} /> : index + 1}</div><span className="text-sm">{step}</span>{index === steps.length - 1 && <Badge className="ml-auto" variant="success">Ativo</Badge>}</div>{index < steps.length - 1 && <div className="flex justify-center py-1 text-muted-foreground/50"><ArrowDown size={14} /></div>}</div>)}</div></CardContent></Card>;
}

function ActionCard({ title, description, icon: Icon, href, onClick, loading }: { title: string; description: string; icon: typeof Network; href?: string; onClick?: () => void; loading?: boolean }) {
  const content = <><div className="mb-4 flex items-center justify-between"><Icon size={19} className="text-indigo-300" />{loading && <Loader2 size={15} className="animate-spin text-muted-foreground" />}</div><div className="text-sm font-medium">{title}</div><p className="mt-2 text-xs leading-5 text-muted-foreground">{description}</p><div className="mt-4 text-xs font-medium text-indigo-300">Abrir ação →</div></>;
  return href ? <a href={href} className="rounded-xl border border-border bg-background/35 p-4 transition hover:-translate-y-0.5 hover:border-primary/40">{content}</a> : <button onClick={onClick} disabled={loading} className="rounded-xl border border-border bg-background/35 p-4 text-left transition hover:-translate-y-0.5 hover:border-primary/40 disabled:opacity-60">{content}</button>;
}
