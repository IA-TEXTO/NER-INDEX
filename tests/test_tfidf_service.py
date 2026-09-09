import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from app.services.tfidf_service import TfidfService


def document(document_id: int, title: str, content: str):
    return SimpleNamespace(
        id=document_id,
        external_id=f"documento-{document_id}",
        title=title,
        content=content,
    )


class TfidfServiceTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.service = TfidfService(Path(self.temp_dir.name))
        self.documents = [
            document(1, "A.pdf", "João Neiva possui uma prefeitura."),
            document(2, "B.pdf", "Vitória possui uma universidade."),
        ]
        self.service.rebuild_from_documents(self.documents)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_query_with_entity_terms_ranks_matching_document_first(self):
        results = self.service.search("João Neiva", min_score=0.0)

        self.assertEqual(results[0]["document_id_internal"], 1)
        self.assertGreater(results[0]["score"], results[1]["score"])

    def test_unknown_term_has_zero_score_and_is_filtered_by_default(self):
        self.assertEqual(self.service.search("termo inexistente"), [])
        results = self.service.search("termo inexistente", min_score=0.0)
        self.assertTrue(all(result["score"] == 0.0 for result in results))

    def test_query_with_two_terms_keeps_document_containing_both_first(self):
        results = self.service.search("prefeitura João Neiva", min_score=0.0)

        self.assertEqual(results[0]["document_id_internal"], 1)

    def test_index_contains_bigrams(self):
        self.assertIn("joao neiva", self.service._vectorizer.vocabulary_)

    def test_persisted_index_can_be_loaded(self):
        reloaded = TfidfService(Path(self.temp_dir.name))

        stats = reloaded.load()
        results = reloaded.search("João Neiva")

        self.assertEqual(stats["documents"], 2)
        self.assertEqual(results[0]["document_id_internal"], 1)

    def test_preprocessing_is_independent_from_entity_normalizer(self):
        self.assertEqual(
            TfidfService.preprocess_text("JOÃO Neiva, prefeitura!"),
            "joao neiva prefeitura",
        )


if __name__ == "__main__":
    unittest.main()
