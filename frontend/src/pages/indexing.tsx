import { useState } from "react";
import { ArrowDown, Check, Database, FileText, Loader2, Network, RefreshCw, ScanText, Sparkles } from "lucide-react";
import { PageIntro } from "../components/page-intro";
import { Button } from "../components/ui/button";
import { Card, CardContent } from "../components/ui/card";
import { Badge } from "../components/ui/badge";
import { Progress } from "../components/ui/progress";
import { rebuildEmbeddings, rebuildTfidf } from "../api/search";

const nerSteps = ["Documento", "OCR", "Texto", "NER", "Normalização", "Índice NER"];
const tfidfSteps = ["Documento", "Texto", "Pré-processamento", "TF-IDF", "Índice TF-IDF"];
const embeddingSteps = ["Documento", "Texto", "Modelo semântico", "Vetores normalizados", "Índice Embeddings"];

export function IndexingPage() {
  const [running, setRunning] = useState(false);
  const [message, setMessage] = useState("");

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
      const response = await rebuildTfidf();
      setMessage("Índice TF-IDF reconstruído: " + JSON.stringify(response.index));
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "Não foi possível reconstruir o índice.");
    } finally {
      setRunning(false);
    }
  }

  return (
    <div>
      <PageIntro eyebrow="Pipeline control" title="Indexação" description="O mesmo texto OCR alimenta índices independentes de NER, TF-IDF e embeddings; o Hybrid usa somente NER + TF-IDF." action={<Button onClick={rebuild} disabled={running}><RefreshCw size={16} className={running ? "animate-spin" : ""} />Reconstruir TF-IDF</Button>} />

      {message && <div className="mb-5 rounded-xl border border-border bg-surface px-4 py-3 text-sm text-muted-foreground">{message}</div>}

      <div className="grid gap-5 xl:grid-cols-3">
        <PipelineCard title="NER / Entity Index" description="Entidades nomeadas, normalização e menções no PostgreSQL." icon={Network} color="text-cyan-300" steps={nerSteps} />
        <PipelineCard title="TF-IDF / Lexical Index" description="Termos do documento completo e matriz esparsa persistida." icon={Sparkles} color="text-violet-300" steps={tfidfSteps} />
        <PipelineCard title="Embeddings / Semantic Index" description="Vetores semânticos persistidos e consultados por similaridade." icon={Sparkles} color="text-emerald-300" steps={embeddingSteps} />
      </div>

      <Card className="mt-5">
        <CardContent className="p-6">
          <div className="mb-5 flex items-center justify-between"><div><h2 className="font-semibold">Ações de indexação</h2><p className="mt-1 text-sm text-muted-foreground">O upload executa OCR + NER + TF-IDF e tenta reconstruir embeddings automaticamente.</p></div><Badge variant="success">Backend conectado</Badge></div>
          <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-4">
            <ActionCard title="Indexar NER" description="Selecione documentos para iniciar o pipeline de OCR e NER." icon={Network} href="/documents" />
            <ActionCard title="Indexar TF-IDF" description="Reconstrua o índice lexical completo do corpus atual." icon={Database} onClick={rebuild} loading={running} />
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
