import { Navigate, Route, Routes } from "react-router-dom";
import { AppShell } from "./components/app-shell";
import { DashboardPage } from "./pages/dashboard";
import { SearchPage } from "./pages/search";
import { DocumentsPage } from "./pages/documents";
import { IndexingPage } from "./pages/indexing";
import { ExperimentsPage } from "./pages/experiments";
import { FullParameterSweepPage } from "./pages/full-parameter-sweep";
import { SettingsPage } from "./pages/settings";

export default function App() {
  return (
    <AppShell>
      <Routes>
        <Route path="/" element={<DashboardPage />} />
        <Route path="/search" element={<SearchPage />} />
        <Route path="/documents" element={<DocumentsPage />} />
        <Route path="/indexing" element={<IndexingPage />} />
        <Route path="/experiments" element={<ExperimentsPage />} />
        <Route path="/full-parameter-sweep" element={<FullParameterSweepPage />} />
        <Route path="/settings" element={<SettingsPage />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </AppShell>
  );
}
