import { useState, type ReactNode } from "react";
import { NavLink, useLocation } from "react-router-dom";
import {
  BarChart3,
  BookOpen,
  Database,
  FlaskConical,
  Gauge,
  Menu,
  Moon,
  Search,
  Settings,
  Sun,
  TrendingUp,
  UploadCloud,
  X,
} from "lucide-react";
import { useApiHealth } from "../hooks/useApiHealth";
import { useTheme } from "./theme-provider";
import { cn } from "../lib/utils";
import { Button } from "./ui/button";

const navigation = [
  { to: "/", label: "Dashboard", icon: Gauge },
  { to: "/search", label: "Busca", icon: Search },
  { to: "/documents", label: "Documentos", icon: BookOpen },
  { to: "/indexing", label: "Indexação", icon: Database },
  { to: "/experiments", label: "Experimentos", icon: FlaskConical },
  { to: "/full-parameter-sweep", label: "Sweep completo", icon: TrendingUp },
  { to: "/settings", label: "Configurações", icon: Settings },
];

const pageNames: Record<string, string> = {
  "/": "Dashboard",
  "/search": "Busca",
  "/documents": "Documentos",
  "/indexing": "Indexação",
  "/experiments": "Experimentos",
  "/full-parameter-sweep": "Sweep completo",
  "/settings": "Configurações",
};

export function AppShell({ children }: { children: ReactNode }) {
  const [mobileOpen, setMobileOpen] = useState(false);
  const location = useLocation();
  const health = useApiHealth();
  const { theme, toggleTheme } = useTheme();
  const connected = health.isSuccess;

  return (
    <div className="min-h-screen bg-background text-foreground">
      <aside
        className={cn(
          "fixed inset-y-0 left-0 z-40 flex w-64 flex-col border-r border-border bg-surface/95 px-4 py-5 backdrop-blur-xl transition-transform lg:translate-x-0",
          mobileOpen ? "translate-x-0" : "-translate-x-full",
        )}
      >
        <div className="mb-8 flex items-center justify-between px-2">
          <NavLink to="/" className="flex items-center gap-3" onClick={() => setMobileOpen(false)}>
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-primary text-primary-foreground shadow-glow">
              <BarChart3 size={19} strokeWidth={2.4} />
            </div>
            <div>
              <div className="text-sm font-bold tracking-tight">BertIndex</div>
              <div className="text-[10px] uppercase tracking-[0.16em] text-muted-foreground">Information Retrieval Lab</div>
            </div>
          </NavLink>
          <button className="text-muted-foreground lg:hidden" onClick={() => setMobileOpen(false)} aria-label="Fechar menu">
            <X size={18} />
          </button>
        </div>

        <div className="mb-3 px-2 text-[10px] font-semibold uppercase tracking-[0.18em] text-muted-foreground/70">Workspace</div>
        <nav className="space-y-1">
          {navigation.map((item) => {
            const Icon = item.icon;
            return (
              <NavLink
                key={item.to}
                to={item.to}
                end={item.to === "/"}
                onClick={() => setMobileOpen(false)}
                className={({ isActive }) =>
                  cn(
                    "group flex items-center gap-3 rounded-lg px-3 py-2.5 text-sm transition",
                    isActive
                      ? "bg-primary/12 font-medium text-indigo-300"
                      : "text-muted-foreground hover:bg-accent hover:text-foreground",
                  )
                }
              >
                <Icon size={17} strokeWidth={1.8} />
                <span>{item.label}</span>
              </NavLink>
            );
          })}
        </nav>

        <div className="mt-auto space-y-4">
          <div className="rounded-xl border border-border bg-background/50 p-3">
            <div className="mb-2 flex items-center gap-2 text-xs font-medium">
              <span className={cn("h-2 w-2 rounded-full", connected ? "bg-emerald-400 shadow-[0_0_10px_#34d399]" : "bg-amber-400")} />
              Status da API
            </div>
            <div className="text-xs text-muted-foreground">
              {connected ? "API conectada" : "API indisponível"}
            </div>
            <div className="mt-2 text-[10px] text-muted-foreground/70">BertIndex v0.1.0</div>
          </div>
          <div className="flex items-center justify-between px-2 text-xs text-muted-foreground">
            <span>Interface</span>
            <button onClick={toggleTheme} className="rounded-md p-1.5 hover:bg-accent hover:text-foreground" aria-label="Alternar tema">
              {theme === "dark" ? <Sun size={15} /> : <Moon size={15} />}
            </button>
          </div>
        </div>
      </aside>

      {mobileOpen && <div className="fixed inset-0 z-30 bg-black/60 lg:hidden" onClick={() => setMobileOpen(false)} />}

      <div className="min-h-screen lg:pl-64">
        <header className="sticky top-0 z-20 flex h-16 items-center justify-between border-b border-border bg-background/85 px-5 backdrop-blur-xl lg:px-8">
          <div className="flex items-center gap-3">
            <button className="rounded-lg p-2 text-muted-foreground hover:bg-accent hover:text-foreground lg:hidden" onClick={() => setMobileOpen(true)} aria-label="Abrir menu">
              <Menu size={20} />
            </button>
            <div>
              <div className="text-xs text-muted-foreground">BertIndex / Lab</div>
              <div className="text-sm font-semibold">{pageNames[location.pathname] || "Information Retrieval"}</div>
            </div>
          </div>
          <div className="flex items-center gap-3">
            <span className={cn("hidden items-center gap-2 text-xs sm:flex", connected ? "text-emerald-300" : "text-amber-300")}>
              <span className={cn("h-1.5 w-1.5 rounded-full", connected ? "bg-emerald-400" : "bg-amber-400")} />
              {connected ? "API conectada" : "API offline"}
            </span>
            <Button variant="ghost" size="icon" onClick={toggleTheme} aria-label="Alternar tema">
              {theme === "dark" ? <Sun size={17} /> : <Moon size={17} />}
            </Button>
          </div>
        </header>
        <main className="mx-auto max-w-[1500px] px-5 py-7 lg:px-8">{children}</main>
      </div>
    </div>
  );
}
