import { Check, ExternalLink, Moon, Palette, Server, Sun } from "lucide-react";
import { PageIntro } from "../components/page-intro";
import { Badge } from "../components/ui/badge";
import { Button } from "../components/ui/button";
import { Card, CardContent } from "../components/ui/card";
import { Input } from "../components/ui/input";
import { getApiUrl } from "../api/client";
import { useApiHealth } from "../hooks/useApiHealth";
import { useTheme } from "../components/theme-provider";

export function SettingsPage() {
  const health = useApiHealth();
  const { theme, setTheme } = useTheme();

  return (
    <div>
      <PageIntro eyebrow="System preferences" title="Configurações" description="Verifique a conexão do laboratório e as preferências da interface." />
      <div className="grid max-w-4xl gap-5">
        <Card><CardContent className="p-6"><div className="mb-5 flex items-center gap-3"><div className="rounded-lg bg-indigo-400/10 p-2 text-indigo-300"><Server size={18} /></div><div><h2 className="font-semibold">Conexão com a API</h2><p className="text-xs text-muted-foreground">A URL é definida em VITE_API_URL no build do frontend.</p></div></div><label className="block text-xs font-medium text-muted-foreground">API URL<Input value={getApiUrl()} readOnly className="mt-2 font-mono text-xs" /></label><div className="mt-4 flex items-center justify-between rounded-lg border border-border bg-background/40 p-3"><div className="flex items-center gap-2 text-sm"><span className={"h-2 w-2 rounded-full " + (health.isSuccess ? "bg-emerald-400" : "bg-amber-400")} />{health.isSuccess ? "API Online" : "API indisponível"}</div><Badge variant={health.isSuccess ? "success" : "warning"}>{health.isSuccess ? "Conectada" : "Offline"}</Badge></div></CardContent></Card>
        <Card><CardContent className="p-6"><div className="mb-5 flex items-center gap-3"><div className="rounded-lg bg-violet-400/10 p-2 text-violet-300"><Palette size={18} /></div><div><h2 className="font-semibold">Aparência</h2><p className="text-xs text-muted-foreground">Dark mode é o padrão para sessões de laboratório.</p></div></div><div className="flex flex-wrap gap-3"><Button variant={theme === "dark" ? "primary" : "outline"} onClick={() => setTheme("dark")}><Moon size={15} />Dark mode{theme === "dark" && <Check size={14} />}</Button><Button variant={theme === "light" ? "primary" : "outline"} onClick={() => setTheme("light")}><Sun size={15} />Light mode{theme === "light" && <Check size={14} />}</Button></div></CardContent></Card>
        <Card><CardContent className="flex items-center justify-between p-6"><div><h2 className="font-semibold">Documentação da API</h2><p className="mt-1 text-xs text-muted-foreground">Abra o Swagger do backend para verificar os contratos disponíveis.</p></div><a href={getApiUrl() + "/docs"} target="_blank" rel="noreferrer"><Button variant="outline">Abrir Swagger <ExternalLink size={15} /></Button></a></CardContent></Card>
      </div>
    </div>
  );
}
