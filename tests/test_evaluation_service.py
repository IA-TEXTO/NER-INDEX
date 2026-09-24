import unittest

from app.services.evaluation_service import (
    evaluate_ranking,
    precision_at_k,
    restrict_qrels_to_pool,
    validate_evaluation_dataset,
)


class EvaluationServiceTests(unittest.TestCase):
    def test_precision_at_k_uses_k_as_denominator_when_fewer_results_return(self):
        self.assertEqual(
            precision_at_k(["doc-1"], ["doc-1", "doc-2"], 3),
            1 / 3,
        )

    def test_precision_at_k_only_counts_hits_in_top_k(self):
        self.assertEqual(
            precision_at_k(["doc-1", "doc-2", "doc-3"], ["doc-2", "doc-3"], 2),
            0.5,
        )

    def test_evaluate_ranking_returns_recall_and_f1(self):
        metrics = evaluate_ranking(
            ["doc-1", "doc-2", "doc-3"],
            ["doc-2", "doc-3"],
            2,
        )
        self.assertEqual(metrics["precision_at_k"], 0.5)
        self.assertEqual(metrics["recall_at_k"], 0.5)
        self.assertEqual(metrics["f1_at_k"], 0.5)

    def test_dataset_rejects_query_referencing_unknown_document(self):
        dataset = {
            "corpus": [{"document_id": "doc-1", "text": "Texto"}],
            "queries": [
                {
                    "query_id": "q1",
                    "text": "consulta",
                    "relevant_documents": ["doc-404"],
                }
            ],
        }
        with self.assertRaises(ValueError):
            validate_evaluation_dataset(dataset)

    def test_restrict_qrels_to_common_pool_excludes_unavailable_relevant_documents(self):
        qrels = {"pool-hit": 2, "outside-pool": 3, "pool-negative": 0}
        self.assertEqual(
            restrict_qrels_to_pool(qrels, {"pool-hit", "pool-negative"}),
            {"pool-hit": 2, "pool-negative": 0},
        )


if __name__ == "__main__":
    unittest.main()
