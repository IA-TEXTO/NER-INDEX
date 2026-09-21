import unittest

from app.services.ner_query_service import fallback_query_terms


class NerQueryServiceTests(unittest.TestCase):
    def test_fallback_keeps_explicit_name_span_in_natural_language_query(self):
        terms = fallback_query_terms("Motivos para a saída de Jorge Jesus da Benfica?")
        self.assertIn("Jorge Jesus", terms)

    def test_fallback_preserves_location_with_number(self):
        terms = fallback_query_terms("Onde está localizada a Praça XV de Novembro?")
        self.assertIn("Praça XV", terms)


if __name__ == "__main__":
    unittest.main()
