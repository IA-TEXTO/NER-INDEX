import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from app.services.embedding_service import EmbeddingService


def document(document_id: int, title: str, content: str):
    return SimpleNamespace(
        id=document_id,
        external_id=f"documento-{document_id}",
        title=title,
        content=content,
    )


class FakeEmbeddingModel:
    """Deterministic stand-in for unit tests; no model download is needed."""

    def encode(self, texts, **_kwargs):
        vectors = []
        for text in texts:
            lowered = text.lower()
            if "joão" in lowered or "neiva" in lowered:
                vectors.append([1.0, 0.0])
            elif "vitória" in lowered or "universidade" in lowered:
                vectors.append([0.0, 1.0])
            else:
                vectors.append([0.7, 0.7])
        return np.asarray(vectors, dtype=np.float32)


class EmbeddingServiceTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.service = EmbeddingService(
            Path(self.temp_dir.name),
            model_name="test/fake-embedding-model",
            model=FakeEmbeddingModel(),
        )
        self.documents = [
            document(1, "A.pdf", "João Neiva possui uma prefeitura."),
            document(2, "B.pdf", "Vitória possui uma universidade."),
        ]
        self.service.rebuild_from_documents(self.documents)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_semantic_query_ranks_matching_document_first(self):
        results = self.service.search("informações sobre João Neiva", min_score=0.0)

        self.assertEqual(results[0]["document_id_internal"], 1)
        self.assertGreater(results[0]["score"], results[1]["score"])

    def test_index_persists_model_and_vectors(self):
        reloaded = EmbeddingService(
            Path(self.temp_dir.name),
            model_name="test/fake-embedding-model",
            model=FakeEmbeddingModel(),
        )

        stats = reloaded.load()
        results = reloaded.search("João Neiva")

        self.assertEqual(stats["documents"], 2)
        self.assertEqual(stats["dimension"], 2)
        self.assertEqual(results[0]["document_id_internal"], 1)

    def test_unknown_query_can_be_filtered_by_threshold(self):
        self.assertEqual(self.service.search("termo inexistente", min_score=0.99), [])


if __name__ == "__main__":
    unittest.main()
