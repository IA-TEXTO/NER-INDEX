import unittest

from app.services.hybrid_service import HybridSearchService


class HybridSearchServiceTests(unittest.TestCase):
    def test_fusion_preserves_scores_and_ranks_documents_with_both_sources_first(self):
        results = HybridSearchService.fuse(
            [
                {
                    "document_id": "doc-a",
                    "title": "A",
                    "score": 0.7,
                    "rank": 1,
                },
                {
                    "document_id": "doc-b",
                    "title": "B",
                    "score": 0.9,
                    "rank": 2,
                },
            ],
            [
                {
                    "id": "doc-a",
                    "title": "A",
                    "score": 1.0,
                    "rank": 1,
                    "matched_entities": [{"value": "João Neiva"}],
                },
            ],
            tfidf_weight=0.6,
            ner_weight=0.4,
        )

        self.assertEqual(results[0]["document_id"], "doc-a")
        self.assertEqual(results[0]["source"], "both")
        self.assertEqual(results[0]["tfidf_score"], 0.7)
        self.assertEqual(results[0]["ner_score"], 1.0)
        self.assertIn("tfidf", results[0]["explanation"])
        self.assertIn("ner", results[0]["explanation"])

    def test_fusion_can_return_only_one_source_when_the_other_weight_is_zero(self):
        results = HybridSearchService.fuse(
            [{"document_id": "doc-a", "title": "A", "score": 0.8, "rank": 1}],
            [{"id": "doc-b", "title": "B", "score": 1.0, "rank": 1}],
            tfidf_weight=1.0,
            ner_weight=0.0,
        )

        self.assertEqual(results[0]["document_id"], "doc-a")
        self.assertEqual(results[0]["score"], 0.8)

    def test_zero_weight_source_cannot_break_ties_in_active_source(self):
        tfidf = [
            {"document_id": "zeta", "score": 0.9, "rank": 1},
            {"document_id": "alpha", "score": 0.1, "rank": 2},
        ]
        ner = [
            {"id": "zeta", "score": 1.0, "rank": 1},
            {"id": "alpha", "score": 1.0, "rank": 2},
        ]

        ner_only = HybridSearchService.fuse(tfidf, ner, tfidf_weight=0.0, ner_weight=1.0)
        tfidf_only = HybridSearchService.fuse(tfidf, ner, tfidf_weight=1.0, ner_weight=0.0)

        self.assertEqual([item["document_id"] for item in ner_only], ["alpha", "zeta"])
        self.assertEqual([item["document_id"] for item in tfidf_only], ["zeta", "alpha"])


if __name__ == "__main__":
    unittest.main()
