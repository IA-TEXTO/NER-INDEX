import {
  ArrowUpRight,
  BrainCircuit,
  Database,
  FileText,
  FlaskConical,
  Network,
  Search,
  Sparkles,
} from "lucide-react";
import { Link } from "react-router-dom";
import { Badge } from "../components/ui/badge";
import { Button } from "../components/ui/button";
import { Card, CardContent } from "../components/ui/card";
import { Skeleton } from "../components/ui/skeleton";
import { PageIntro } from "../components/page-intro";
import { useApiHealth } from "../hooks/useApiHealth";

const methods = [
  {
    name: "NER",
    subtitle: "Entity-based Retrieval",
    description: "Recuperação orientada por entidades nomeadas e evidências semânticas.",
    icon: BrainCircuit,
    color: "text-cyan-300",
    badge: "Indexado",
  },
  {
    name: "TF-IDF",
    subtitle: "Lexical Retrieval",
    description: "Similaridade lexical baseada na distribuição dos termos do corpus.",
    icon: Search,
    color: "text-violet-300",
    badge: "Indexado",
  },
  {
    name: "Hybrid",
    subtitle: "Hybrid Retrieval",
    description: "Combinação explicável dos scores de NER e TF-IDF com pesos ajustáveis.",
    icon: Network,
    color: "text-amber-300",
    badge: "Disponível",
  },
  {
    name: "Embeddings",
    subtitle: "Semantic Retrieval",
    description: "Recuperação por proximidade semântica com índice independente.",
    icon: Sparkles,
    color: "text-emerald-300",
    badge: "Experimental",
  },
];

export function DashboardPage() {
  const health = useApiHealth();

  return (
    <div>
      <PageIntro
        eyebrow="Experimental Information Retrieval Platform"
        title="Painel experimental"
        description="Monitore o corpus, configure estratégias de recuperação e compare evidências em um único espaço de pesquisa."
        action={
          <Link to="/search">
            <Button>
              Abrir busca <ArrowUpRight size={16} />
            </Button>
          </Link>
        }
      />

      <section className="grid gap-4 md:grid-cols-2 xl:grid-cols-4">
        {[
          { label: "Documentos indexados", value: "—", detail: "Endpoint de métricas pendente", icon: FileText },
          { label: "Entidades indexadas", value: "—", detail: "Disponível após API de métricas", icon: Database },
          { label: "Vocabulário TF-IDF", value: "—", detail: "Consulte a reconstrução do índice", icon: Sparkles },
          { label: "Último experimento", value: "—", detail: "Avaliação ainda não exposta pela API", icon: FlaskConical },
        ].map((stat) => {
          const Icon = stat.icon;
          return (
            <Card key={stat.label} className="group overflow-hidden">
              <CardContent className="relative p-5">
                <div className="mb-5 flex items-center justify-between">
                  <span className="text-xs font-medium text-muted-foreground">{stat.label}</span>
                  <div className="rounded-lg border border-border bg-background/50 p-2 text-muted-foreground transition group-hover:text-indigo-300">
                    <Icon size={16} />
                  </div>
                </div>
                <div className="text-3xl font-semibold tracking-tight">{stat.value}</div>
                <div className="mt-2 text-[11px] text-muted-foreground">{stat.detail}</div>
              </CardContent>
            </Card>
          );
        })}
      </section>

      <section className="mt-8 grid gap-5 xl:grid-cols-[1.5fr_1fr]">
        <Card>
          <CardContent className="p-6">
            <div className="mb-6 flex items-start justify-between">
              <div>
                <h2 className="font-semibold">Métodos disponíveis</h2>
                <p className="mt-1 text-sm text-muted-foreground">Estratégias configuradas para o experimento atual.</p>
              </div>
              <Badge variant="success"><span className="h-1.5 w-1.5 rounded-full bg-emerald-300" />4 métodos</Badge>
            </div>
            <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-4">
              {methods.map((method) => {
                const Icon = method.icon;
                return (
                  <div key={method.name} className="rounded-xl border border-border bg-background/45 p-4 transition hover:-translate-y-0.5 hover:border-primary/40">
                    <div className="mb-5 flex items-center justify-between">
                      <Icon size={21} className={method.color} />
                      <Badge variant={method.name === "Hybrid" ? "purple" : "success"}>{method.badge}</Badge>
                    </div>
                    <div className="font-semibold">{method.name}</div>
                    <div className="mt-1 text-xs font-medium text-muted-foreground">{method.subtitle}</div>
                    <p className="mt-3 text-xs leading-5 text-muted-foreground">{method.description}</p>
                  </div>
                );
              })}
            </div>
          </CardContent>
        </Card>

        <Card className="overflow-hidden">
          <CardContent className="relative flex h-full flex-col p-6">
            <div className="absolute -right-10 -top-10 h-40 w-40 rounded-full bg-indigo-500/10 blur-3xl" />
            <div className="relative">
              <div className="mb-5 flex items-center gap-3">
                <div className="rounded-lg bg-indigo-400/10 p-2.5 text-indigo-300"><FlaskConical size={18} /></div>
                <div>
                  <h2 className="font-semibold">Laboratório</h2>
                  <p className="text-xs text-muted-foreground">Próximo passo sugerido</p>
                </div>
              </div>
              <p className="text-sm leading-6 text-muted-foreground">
                Indexe documentos, execute uma consulta híbrida e observe como as evidências dos dois métodos contribuem para o ranking.
              </p>
              <div className="mt-auto pt-8">
                <Link to="/indexing"><Button variant="outline" className="w-full">Preparar indexação <ArrowUpRight size={15} /></Button></Link>
              </div>
            </div>
          </CardContent>
        </Card>
      </section>

      <section className="mt-5 grid gap-5 md:grid-cols-3">
        {[
          { label: "API", value: health.isLoading ? "Verificando…" : health.isSuccess ? "Online" : "Offline", color: health.isSuccess ? "text-emerald-300" : "text-amber-300" },
          { label: "Corpus", value: "Mesmo OCR para NER e TF-IDF", color: "text-indigo-300" },
          { label: "Reprodutibilidade", value: "Pesos e Top-K explícitos", color: "text-violet-300" },
        ].map((item) => (
          <div key={item.label} className="flex items-center justify-between rounded-xl border border-border bg-surface/50 px-4 py-3">
            <span className="text-xs text-muted-foreground">{item.label}</span>
            <span className={"text-xs font-semibold " + item.color}>{item.value}</span>
          </div>
        ))}
      </section>
    </div>
  );
}
