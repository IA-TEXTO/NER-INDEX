import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from app.services.experiment_archive_service import ExperimentArchiveService


class ExperimentArchiveServiceTests(unittest.TestCase):
    def test_save_writes_dated_evidence_and_report(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            service = ExperimentArchiveService(
                root / "experiments" / "runs",
                root / "reports",
                now=lambda: datetime(2026, 9, 25, 14, 30, 45, tzinfo=ZoneInfo("America/Sao_Paulo")),
            )
            saved = service.save({
                "name": "Comparação NER e BM25",
                "dataset": "Corpus de teste",
                "corpus_id": "corpus_teste",
                "top_k": 10,
                "config": {"methods": ["ner", "bm25"], "nerThreshold": 85, "nerGroupingThreshold": 88, "nerWeight": 0.4, "bm25Weight": 0.6},
                "summary": [{"method": "ner", "precision": 0.4, "recall": 0.5, "f1": 0.4444, "ndcg": 0.45, "pAtK": {"1": 0.6, "3": 0.5, "5": 0.4, "10": 0.4}, "meanPAtK": 0.475}],
                "per_query": [{"query_id": "q1", "text": "João Silva", "ner_precision_at_10": 0.4}],
                "results": [{"query": "João Silva", "method": "ner", "documentId": "doc-1", "rank": 1, "score": 0.8}],
                "sweep": [{"nerWeight": 0.4, "bm25Weight": 0.6, "precision": 0.4, "recall": 0.5, "f1": 0.4444, "ndcg": 0.45, "pAtK": {"1": 0.6, "3": 0.5, "5": 0.4, "10": 0.4}, "meanPAtK": 0.475}],
                "queries_data": [{"query_id": "q1", "text": "João Silva"}],
                "qrels_data": [{"query_id": "q1", "document_id": "doc-1", "score": 1}],
                "candidate_pool_size": 1,
                "ner_comparable": True,
            })

            self.assertEqual(saved["run_id"], "2026-09-25/14-30-45/comparacao-ner-e-bm25")
            run_dir = Path(saved["run_dir"])
            report_path = Path(saved["report_dir"]) / "relatorio.md"
            self.assertTrue((run_dir / "benchmark_results.json").exists())
            self.assertTrue((run_dir / "summary.csv").exists())
            self.assertTrue((run_dir / "queries.csv").exists())
            self.assertTrue((run_dir / "qrels.csv").exists())
            self.assertTrue(report_path.exists())
            benchmark = json.loads((run_dir / "benchmark_results.json").read_text(encoding="utf-8"))
            self.assertEqual(benchmark["metrics"]["ner"]["10"]["precision_at_k"], 0.4)
            report = report_path.read_text(encoding="utf-8")
            self.assertIn("Threshold de similaridade NER: **85.00**", report)
            self.assertIn("Similaridade de agrupamento na indexação NER: **88.00%**", report)
            self.assertIn("| Método | P@1 | P@3 | P@5 | P@10 | Média P@K |", report)
            self.assertIn("## Avaliação por consulta", report)
            self.assertIn("## Rankings recuperados", report)
            self.assertIn("## Consultas", report)
            self.assertIn("## Julgamentos de relevância (qrels)", report)


if __name__ == "__main__":
    unittest.main()
