"""Persist reproducible interactive experiment runs and Markdown reports."""

from __future__ import annotations

import csv
import json
import re
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo


class ExperimentArchiveService:
    """Write UI executions using the same dated layout as Docker benchmarks."""

    def __init__(
        self,
        runs_root: Path,
        reports_root: Path,
        *,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self.runs_root = Path(runs_root)
        self.reports_root = Path(reports_root)
        self._now = now or (lambda: datetime.now(ZoneInfo("America/Sao_Paulo")))

    @staticmethod
    def _slug(value: str) -> str:
        ascii_value = "".join(
            character
            for character in unicodedata.normalize("NFKD", value)
            if not unicodedata.combining(character)
        )
        slug = re.sub(r"[^a-z0-9]+", "-", ascii_value.lower()).strip("-")
        return slug[:80] or "experimento"

    @staticmethod
    def _number(value: Any) -> float:
        try:
            return round(float(value), 6)
        except (TypeError, ValueError):
            return 0.0

    def _allocate_run(self, name: str) -> tuple[str, Path, Path, datetime]:
        moment = self._now()
        date_part = moment.date().isoformat()
        time_part = moment.strftime("%H-%M-%S")
        base_slug = self._slug(name)
        suffix = 0
        while True:
            slug = base_slug if suffix == 0 else f"{base_slug}-{suffix:02d}"
            run_dir = self.runs_root / date_part / time_part / slug
            report_dir = self.reports_root / date_part / time_part / slug
            if not run_dir.exists() and not report_dir.exists():
                return f"{date_part}/{time_part}/{slug}", run_dir, report_dir, moment
            suffix += 1

    def save(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Save all evidence required to reopen, audit and report one UI run."""

        name = str(payload.get("name") or "Experimento BertIndex").strip()
        run_id, run_dir, report_dir, moment = self._allocate_run(name)
        run_dir.mkdir(parents=True, exist_ok=False)
        report_dir.mkdir(parents=True, exist_ok=False)

        top_k = max(1, int(payload.get("top_k") or 10))
        summary = list(payload.get("summary") or [])
        metrics: dict[str, dict[str, dict[str, float]]] = {}
        for item in summary:
            method = str(item.get("method") or "").strip().lower()
            if not method:
                continue
            p_at_k = item.get("pAtK") or item.get("p_at_k") or {}
            metrics[method] = {
                str(k): {"precision_at_k": self._number(p_at_k.get(str(k), p_at_k.get(k, 0)))}
                for k in (1, 3, 5, 10)
            }
            metrics[method][str(top_k)].update({
                "precision_at_k": self._number(item.get("precision")),
                "recall_at_k": self._number(item.get("recall")),
                "f1_at_k": self._number(item.get("f1")),
                "ndcg_at_k": self._number(item.get("ndcg")),
                "mean_p_at_k": self._number(item.get("meanPAtK", item.get("mean_p_at_k"))),
            })

        config = dict(payload.get("config") or {})
        config.update({
            "top_k": top_k,
            "ner_threshold": self._number(config.get("nerThreshold", config.get("ner_threshold", 0.85))),
            "ner_grouping_threshold": self._number(config.get("nerGroupingThreshold", config.get("ner_grouping_threshold", 85.0))),
            "saved_from": "bertindex-frontend",
        })
        benchmark = {
            "benchmark": str(payload.get("dataset") or name),
            "name": name,
            "created_at": moment.isoformat(),
            "timezone": "America/Sao_Paulo",
            "source": "interactive-ui",
            "corpus_id": payload.get("corpus_id"),
            "top_k": top_k,
            "queries": len(payload.get("queries_data") or []),
            "qrels": len(payload.get("qrels_data") or []),
            "candidate_pool_size": int(payload.get("candidate_pool_size") or 0),
            "ner_comparable": bool(payload.get("ner_comparable")),
            "metrics": metrics,
            "per_query": list(payload.get("per_query") or []),
            "results": list(payload.get("results") or []),
            "config": config,
            "import": {"corpus_id": payload.get("corpus_id"), "dataset": payload.get("dataset")},
        }

        self._write_json(run_dir / "benchmark_results.json", benchmark)
        self._write_json(run_dir / "config.json", config)
        self._write_json(run_dir / "hybrid_weight_sweep.json", {"weights": list(payload.get("sweep") or [])})
        self._write_csv(run_dir / "summary.csv", summary)
        self._write_csv(run_dir / "per_query.csv", list(payload.get("per_query") or []))
        self._write_csv(run_dir / "results.csv", list(payload.get("results") or []))
        self._write_csv(
            run_dir / "queries.csv",
            [
                {"ID": row.get("query_id", row.get("ID", "")), "TEXT": row.get("text", row.get("TEXT", ""))}
                for row in list(payload.get("queries_data") or [])
            ],
        )
        self._write_csv(
            run_dir / "qrels.csv",
            [
                {
                    "QUERY_ID": row.get("query_id", row.get("QUERY_ID", "")),
                    "DOC_ID": row.get("document_id", row.get("DOC_ID", "")),
                    "SCORE": row.get("score", row.get("SCORE", 0)),
                }
                for row in list(payload.get("qrels_data") or [])
            ],
        )

        report = self._render_report(benchmark, summary, list(payload.get("sweep") or []), run_id)
        (report_dir / "relatorio.md").write_text(report, encoding="utf-8")
        return {"run_id": run_id, "run_dir": str(run_dir), "report_dir": str(report_dir), "report": report}

    @staticmethod
    def _write_json(path: Path, value: Any) -> None:
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")

    @staticmethod
    def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
        fields = list(dict.fromkeys(key for row in rows for key in row.keys()))
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows([{key: row.get(key, "") for key in fields} for row in rows])

    def _render_report(
        self,
        benchmark: dict[str, Any],
        summary: list[dict[str, Any]],
        sweep: list[dict[str, Any]],
        run_id: str,
    ) -> str:
        top_k = benchmark["top_k"]
        config = benchmark["config"]
        lines = [
            f"# Relatório de recuperação de informação — {benchmark['benchmark']}",
            "",
            f"**Nome:** {benchmark['name']}  ",
            f"**Execução:** `{benchmark['created_at']}` ({benchmark['timezone']})  ",
            f"**Pasta da execução:** `experiments/runs/{run_id}`  ",
            f"**Corpus:** `{benchmark.get('corpus_id') or 'não informado'}`",
            "",
            "## Configuração reprodutível",
            "",
            f"- Top-K: **{top_k}**.",
            f"- Métodos: **{', '.join(str(item) for item in config.get('methods', [])) or 'não informado'}**.",
            f"- Threshold de similaridade NER: **{self._number(config.get('nerThreshold', config.get('ner_threshold', 0.85))):.2f}**.",
            f"- Similaridade de agrupamento na indexação NER: **{self._number(config.get('nerGroupingThreshold', config.get('ner_grouping_threshold', 85.0))):.2f}%**.",
            f"- Peso NER/BM25: **{self._number(config.get('nerWeight', 0.0)):.2f} / {self._number(config.get('bm25Weight', 0.0)):.2f}**.",
            f"- Consultas: **{benchmark['queries']}**; julgamentos: **{benchmark['qrels']}**.",
            "",
            "## Métricas agregadas",
            "",
            f"| Método | P@{top_k} | Recall@{top_k} | F1@{top_k} | nDCG@{top_k} |",
            "|---|---:|---:|---:|---:|",
        ]
        for item in summary:
            lines.append(
                "| {method} | {precision:.4f} | {recall:.4f} | {f1:.4f} | {ndcg:.4f} |".format(
                    method=str(item.get("method") or "—").upper(),
                    precision=self._number(item.get("precision")),
                    recall=self._number(item.get("recall")),
                    f1=self._number(item.get("f1")),
                    ndcg=self._number(item.get("ndcg")),
                )
            )
        if not summary:
            lines.append("| — | 0.0000 | 0.0000 | 0.0000 | 0.0000 |")

        lines.extend(["", "## Varredura de pesos híbridos", ""])
        if sweep:
            lines.extend([
                "| Peso NER | Peso BM25 | P@K | Recall@K | F1@K | nDCG@K |",
                "|---:|---:|---:|---:|---:|---:|",
            ])
            for row in sweep:
                lines.append(
                    "| {ner:.2f} | {bm25:.2f} | {precision:.4f} | {recall:.4f} | {f1:.4f} | {ndcg:.4f} |".format(
                        ner=self._number(row.get("nerWeight", row.get("ner_weight"))),
                        bm25=self._number(row.get("bm25Weight", row.get("bm25_weight"))),
                        precision=self._number(row.get("precision")),
                        recall=self._number(row.get("recall")),
                        f1=self._number(row.get("f1")),
                        ndcg=self._number(row.get("ndcg")),
                    )
                )
        else:
            lines.append("Nenhuma varredura de pesos foi executada nesta execução.")

        lines.extend([
            "",
            "## Evidências arquivadas",
            "",
            "- `benchmark_results.json`: parâmetros, métricas, resultados e métricas por consulta.",
            "- `config.json`: configuração reproduzível da interface.",
            "- `summary.csv`, `per_query.csv`, `results.csv`, `queries.csv` e `qrels.csv`: dados tabulares para auditoria e exportação.",
            "- `hybrid_weight_sweep.json`: resultados da varredura de pesos, quando executada.",
        ])
        return "\n".join(lines) + "\n"
