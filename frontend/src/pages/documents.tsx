import { useRef, useState } from "react";
import { CheckCircle2, FileUp, FolderOpen, UploadCloud, X } from "lucide-react";
import { PageIntro } from "../components/page-intro";
import { Badge } from "../components/ui/badge";
import { Button } from "../components/ui/button";
import { Card, CardContent } from "../components/ui/card";
import { EmptyState } from "../components/ui/empty-state";
import { useDocuments, useIndexDocument } from "../hooks/useDocuments";

export function DocumentsPage() {
  const inputRef = useRef<HTMLInputElement>(null);
  const [files, setFiles] = useState<File[]>([]);
  const [dragging, setDragging] = useState(false);
  const documents = useDocuments();
  const upload = useIndexDocument();

  function addFiles(nextFiles: FileList | File[]) {
    const accepted = Array.from(nextFiles).filter((file) => /\.(pdf|png|jpe?g|webp|tiff?)$/i.test(file.name));
    setFiles((current) => [...current, ...accepted.filter((file) => !current.some((item) => item.name === file.name))]);
  }

  async function uploadFiles() {
    for (const file of files) {
      await upload.mutateAsync(file);
    }
    setFiles([]);
  }

  return (
    <div>
      <PageIntro eyebrow="Corpus management" title="Documentos" description="Consulte o corpus persistido e envie documentos para o pipeline real de OCR, NER, TF-IDF e embeddings do BertIndex." action={<Button onClick={() => inputRef.current?.click()}><FileUp size={16} />Adicionar documentos</Button>} />

      <Card className="mb-6">
        <CardContent className="p-6">
          <div
            onDragOver={(event) => { event.preventDefault(); setDragging(true); }}
            onDragLeave={() => setDragging(false)}
            onDrop={(event) => { event.preventDefault(); setDragging(false); addFiles(event.dataTransfer.files); }}
            className={"rounded-xl border border-dashed p-10 text-center transition " + (dragging ? "border-primary bg-primary/10" : "border-border bg-background/30")}
          >
            <div className="mx-auto mb-4 flex h-12 w-12 items-center justify-center rounded-xl bg-indigo-400/10 text-indigo-300"><UploadCloud size={23} /></div>
            <div className="font-medium">Arraste seus documentos aqui</div>
            <div className="mt-2 text-sm text-muted-foreground">ou selecione arquivos PDF, PNG, JPG e JPEG</div>
            <Button variant="outline" size="sm" className="mt-5" onClick={() => inputRef.current?.click()}><FolderOpen size={15} />Selecionar arquivos</Button>
            <input ref={inputRef} type="file" multiple accept=".pdf,.png,.jpg,.jpeg,.webp,.tif,.tiff" className="hidden" onChange={(event) => event.target.files && addFiles(event.target.files)} />
          </div>

          {files.length > 0 && (
            <div className="mt-5">
              <div className="mb-3 flex items-center justify-between"><span className="text-sm font-medium">{files.length} arquivo(s) selecionado(s)</span><Button size="sm" onClick={uploadFiles} disabled={upload.isPending}>{upload.isPending ? "Processando…" : "Indexar tudo"}</Button></div>
              <div className="space-y-2">{files.map((file) => <div key={file.name} className="flex items-center justify-between rounded-lg border border-border bg-background/40 px-3 py-2 text-sm"><span className="truncate">{file.name}</span><button className="text-muted-foreground hover:text-foreground" onClick={() => setFiles((current) => current.filter((item) => item.name !== file.name))}><X size={15} /></button></div>)}</div>
            </div>
          )}
          {upload.isError && <p className="mt-4 text-sm text-amber-300">{upload.error instanceof Error ? upload.error.message : "Não foi possível indexar o documento."}</p>}
        </CardContent>
      </Card>

      <Card>
        <CardContent className="p-0">
          <div className="flex items-center justify-between border-b border-border px-5 py-4"><div><h2 className="text-sm font-semibold">Corpus persistido</h2><p className="mt-1 text-xs text-muted-foreground">Documentos carregados diretamente da tabela documents.</p></div><Badge variant="muted">{documents.data?.total ?? 0} documento(s)</Badge></div>
          {documents.isLoading ? (
            <div className="p-5 text-sm text-muted-foreground">Carregando documentos do banco…</div>
          ) : documents.isError ? (
            <div className="p-5 text-sm text-amber-300">Não foi possível carregar o corpus. Verifique se a API está disponível.</div>
          ) : documents.data?.documents.length ? (
            <div className="overflow-x-auto"><table className="w-full text-left text-sm"><thead className="border-b border-border text-xs text-muted-foreground"><tr><th className="px-5 py-3 font-medium">Documento</th><th className="px-5 py-3 font-medium">Status</th><th className="px-5 py-3 font-medium">NER</th><th className="px-5 py-3 font-medium">TF-IDF</th><th className="px-5 py-3 font-medium">Embeddings</th><th className="px-5 py-3 font-medium">Data</th></tr></thead><tbody>{documents.data.documents.map((document) => <tr key={document.id} className="border-b border-border/70 last:border-0"><td className="px-5 py-3 font-medium">{document.title}</td><td className="px-5 py-3"><Badge variant="success"><CheckCircle2 size={12} />Indexado</Badge></td><td className="px-5 py-3 text-emerald-300">{document.nerIndexed ? "✓" : "—"}</td><td className="px-5 py-3 text-emerald-300">{document.tfidfIndexed ? "✓" : "—"}</td><td className="px-5 py-3 text-emerald-300">{document.embeddingsIndexed ? "✓" : "—"}</td><td className="px-5 py-3 text-muted-foreground">{document.createdAt ? new Date(document.createdAt).toLocaleDateString("pt-BR") : "—"}</td></tr>)}</tbody></table></div>
          ) : (
            <div className="p-5"><EmptyState title="Nenhum documento encontrado" description="Envie um documento para iniciar o corpus do BertIndex." /></div>
          )}
        </CardContent>
      </Card>
    </div>
  );
}
