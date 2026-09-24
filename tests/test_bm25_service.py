import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path

from app.services.bm25_service import BM25Service


@dataclass
class Document:
    id: int
    content: str
    external_id: str = ""
    title: str = ""


class BM25ServiceTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.service = BM25Service(Path(self.temp_dir.name))
        self.docs = [
            Document(1, "João Neiva possui uma prefeitura e serviços municipais.", "doc-a", "A"),
            Document(2, "Vitória possui uma universidade e um porto.", "doc-b", "B"),
            Document(3, "A prefeitura de João Neiva fica no Espírito Santo.", "doc-c", "C"),
        ]
        self.service.rebuild_from_documents(self.docs)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_bm25_ranks_documents_matching_both_query_terms(self):
        results = self.service.search("prefeitura João Neiva", top_k=3)
        self.assertEqual(results[0]["document_id_internal"], 3)
        self.assertGreater(results[0]["bm25_score"], 0)
        self.assertEqual(results[0]["score"], 1.0)
        self.assertGreater(results[0]["score"], results[1]["score"])

    def test_bigrams_are_indexed_and_stopwords_removed(self):
        terms = self.service.preprocess_text("João Neiva possui uma prefeitura")
        self.assertIn("joao__neiva", terms)
        self.assertNotIn("uma", terms)

    def test_unknown_query_returns_no_results(self):
        self.assertEqual(self.service.search("termo inexistente zebra", top_k=10), [])

    def test_persisted_index_can_be_loaded(self):
        loaded = BM25Service(Path(self.temp_dir.name))
        self.assertTrue(loaded.status()["persisted"])
        self.assertEqual(loaded.search("João Neiva", top_k=3)[0]["document_id_internal"], 1)

    def test_document_length_normalization_and_relevance_scores_exist(self):
        results = self.service.search("prefeitura", top_k=3)
        self.assertEqual([item["rank"] for item in results], [1, 2])
        self.assertGreaterEqual(results[0]["score"], results[1]["score"])


if __name__ == "__main__":
    unittest.main()
