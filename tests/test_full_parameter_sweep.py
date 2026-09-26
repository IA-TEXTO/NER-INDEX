import unittest

from scripts.parameter_sweep import (
    EVALUATION_K,
    EVALUATION_KS,
    EVALUATION_NER_PROVIDER,
    INDEXING_GROUPING_THRESHOLDS,
    NER_WEIGHTS,
    SEARCH_THRESHOLDS,
    SELECTION_K,
    average_p_at_ks,
    parameter_grid,
    selection_score,
)


class FullParameterSweepTests(unittest.TestCase):
    def test_grid_matches_the_p_at_10_selection_protocol(self):
        configurations = list(parameter_grid())

        self.assertEqual(SEARCH_THRESHOLDS, (50, 60, 70, 80, 90, 100))
        self.assertEqual(INDEXING_GROUPING_THRESHOLDS, (60, 70, 80, 90, 100))
        self.assertEqual(NER_WEIGHTS, (10, 20, 30, 40, 50))
        self.assertEqual(EVALUATION_K, 10)
        self.assertEqual(EVALUATION_KS, (1, 3, 5, 10))
        self.assertEqual(SELECTION_K, 10)
        self.assertEqual(EVALUATION_NER_PROVIDER, "bertimbau-lenerbr")
        self.assertEqual(len(configurations), 6 * 5 * 5)
        self.assertEqual(len(set(configurations)), len(configurations))
        self.assertEqual(
            set(configurations),
            {
                (grouping_threshold, search_threshold, ner_weight, 100 - ner_weight)
                for grouping_threshold in INDEXING_GROUPING_THRESHOLDS
                for search_threshold in SEARCH_THRESHOLDS
                for ner_weight in NER_WEIGHTS
            },
        )
        self.assertEqual(configurations[0], (60, 50, 10, 90))
        self.assertEqual(configurations[-1], (100, 100, 50, 50))
        for configuration in configurations:
            self.assertIn(configuration.grouping_threshold, INDEXING_GROUPING_THRESHOLDS)
            self.assertIn(configuration.search_threshold, SEARCH_THRESHOLDS)
            self.assertIn(configuration.ner_weight, NER_WEIGHTS)
            self.assertEqual(configuration.ner_weight + configuration.bm25_weight, 100)

    def test_all_p_at_k_values_are_reported_but_p_at_10_selects_the_winner(self):
        p_at_k, mean_p_at_k = average_p_at_ks(
            {1: 2.0, 3: 1.2, 5: 0.8, 10: 0.4},
            query_count=2,
        )

        self.assertEqual(p_at_k, {"1": 1.0, "3": 0.6, "5": 0.4, "10": 0.2})
        self.assertEqual(mean_p_at_k, 0.55)
        self.assertEqual(selection_score(p_at_k), 0.2)
        self.assertGreater(
            selection_score({"1": 0.1, "3": 0.1, "5": 0.1, "10": 0.3}),
            selection_score({"1": 1.0, "3": 1.0, "5": 1.0, "10": 0.2}),
        )


if __name__ == "__main__":
    unittest.main()
