import unittest

from app.services.ner_client import _merge_wordpiece_fragments


class NERWordPieceMergeTests(unittest.TestCase):
    def test_merges_adjacent_same_label_wordpieces(self):
        predictions = [
            {"entity_group": "LOCAL", "word": "Ja", "start": 0, "end": 2, "score": 0.99},
            {"entity_group": "LOCAL", "word": "##la", "start": 2, "end": 4, "score": 0.98},
            {"entity_group": "LOCAL", "word": "##pão", "start": 4, "end": 7, "score": 0.97},
        ]

        merged = _merge_wordpiece_fragments(predictions)

        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["word"], "Jalapão")
        self.assertEqual((merged[0]["start"], merged[0]["end"]), (0, 7))
        self.assertEqual(merged[0]["score"], 0.97)

    def test_does_not_merge_entities_separated_by_whitespace_or_label(self):
        predictions = [
            {"entity_group": "PESSOA", "word": "João", "start": 0, "end": 4, "score": 0.99},
            {"entity_group": "PESSOA", "word": "Maria", "start": 5, "end": 10, "score": 0.99},
            {"entity_group": "LOCAL", "word": "ES", "start": 10, "end": 12, "score": 0.99},
        ]

        self.assertEqual(len(_merge_wordpiece_fragments(predictions)), 3)


if __name__ == "__main__":
    unittest.main()


class CanonicalEntityRegistryTests(unittest.TestCase):
    def test_groups_fuzzy_variants_at_eighty_five_percent(self):
        from sqlalchemy import create_engine
        from sqlalchemy.orm import Session
        from app.db.database import Base
        from app.db.models import Corpus
        from app.services.entity_normalizer import EntityNormalizer
        from app.services.ner_index_service import _CanonicalEntityRegistry

        engine = create_engine("sqlite://")
        Base.metadata.create_all(engine)
        with Session(engine) as db:
            db.add(Corpus(id="test", title="Teste"))
            db.flush()
            registry = _CanonicalEntityRegistry("test", EntityNormalizer(), 85.0)
            canonical = registry.get_or_create(db, "LOCAL", "João Neiva - ES")
            variant = registry.get_or_create(db, "LOCAL", "JOAO NEIVA")
            self.assertEqual(canonical.id, variant.id)
