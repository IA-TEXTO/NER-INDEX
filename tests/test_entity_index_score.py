import unittest

from app.services.entity_index_score import EntityIndexScore
from app.services.entity_normalizer import EntityNormalizer


class EntityIndexScoreTests(unittest.TestCase):
    def setUp(self):
        self.service = EntityIndexScore()

    def test_fuzzy_person_match_has_high_similarity_and_weight(self):
        result = self.service.score(
            [{"text": "João Silva", "label": "PESSOA"}],
            [
                {
                    "text": "João da Silva",
                    "label": "PESSOA",
                    "frequency": 3,
                    "document_frequency": 1,
                }
            ],
            total_documents=10,
        )

        match = result["matches"][0]
        self.assertTrue(match["matched"])
        self.assertGreater(match["similarity_score"], 0.90)
        self.assertGreater(match["entity_weight"], 0.0)
        self.assertGreater(result["entity_score"], 0.0)

    def test_same_text_with_different_label_scores_zero(self):
        result = self.service.score(
            [{"text": "Linhares", "label": "LOCAL"}],
            [
                {
                    "text": "Linhares",
                    "label": "PESSOA",
                    "frequency": 10,
                    "document_frequency": 1,
                }
            ],
            total_documents=100,
        )

        self.assertEqual(result["entity_score"], 0.0)
        self.assertFalse(result["matches"][0]["matched"])

    def test_document_matching_two_query_entities_outranks_partial_document(self):
        query = [
            {"text": "João Silva", "label": "PESSOA"},
            {"text": "Linhares", "label": "LOCAL"},
        ]
        complete = self.service.score(
            query,
            [
                {"text": "João da Silva", "label": "PESSOA", "frequency": 3, "document_frequency": 2},
                {"text": "Linhares", "label": "LOCAL", "frequency": 2, "document_frequency": 5},
            ],
            total_documents=100,
        )
        partial = self.service.score(
            query,
            [{"text": "João da Silva", "label": "PESSOA", "frequency": 3, "document_frequency": 2}],
            total_documents=100,
        )

        self.assertGreater(complete["entity_score"], partial["entity_score"])
        self.assertEqual(complete["matched_entity_count"], 2)
        self.assertEqual(partial["matched_entity_count"], 1)

    def test_exact_same_label_is_maximum_similarity(self):
        result = self.service.score(
            [{"text": "Linhares", "label": "LOCAL"}],
            [{"text": "LINHARES", "label": "LOCAL", "frequency": 1, "document_frequency": 2}],
            total_documents=20,
        )
        self.assertEqual(result["matches"][0]["similarity_score"], 1.0)
        self.assertEqual(result["matches"][0]["match_type"], "exact")

    def test_confidence_does_not_change_score_or_explanation(self):
        query = [{"text": "Linhares", "label": "LOCAL"}]
        low_confidence = self.service.score(
            query,
            [{"text": "Linhares", "label": "LOCAL", "frequency": 2, "document_frequency": 4, "confidence": 0.01}],
            total_documents=100,
        )
        high_confidence = self.service.score(
            query,
            [{"text": "Linhares", "label": "LOCAL", "frequency": 2, "document_frequency": 4, "confidence": 0.99}],
            total_documents=100,
        )
        self.assertEqual(low_confidence["entity_score"], high_confidence["entity_score"])
        self.assertNotIn("confidence", low_confidence["matches"][0])

    def test_fusion_score_is_monotonic_and_never_reaches_one(self):
        self.assertEqual(self.service.fusion_score(0.0), 0.0)
        self.assertGreater(self.service.fusion_score(22.0), self.service.fusion_score(2.0))
        self.assertLess(self.service.fusion_score(22.0), 1.0)


if __name__ == "__main__":
    unittest.main()


class EntityIndexScoreThresholdTests(unittest.TestCase):
    def test_default_threshold_is_eighty_five_percent(self):
        self.assertEqual(EntityIndexScore.DEFAULT_MIN_SIMILARITY, 0.85)

    def test_entity_grouping_default_threshold_is_eighty_five_percent(self):
        self.assertEqual(EntityNormalizer.DEFAULT_THRESHOLD, 85.0)
