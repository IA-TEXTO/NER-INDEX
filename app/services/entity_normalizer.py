# betindex/app/services/entity_normalizer.py

import re
import unicodedata
from rapidfuzz.fuzz import ratio, partial_ratio, token_set_ratio, token_sort_ratio

class EntityNormalizer:
    """Normalização e fuzzy matching tolerante a erros de OCR/NER."""

    MIN_FUZZY_LENGTH = 4
    # 85 mantém proteção contra aproximações muito diferentes, mas agrupa
    # variantes de OCR/NER que o limiar anterior de 90 deixava separadas.
    DEFAULT_THRESHOLD = 85.0

    def normalize(self, value: str) -> str:
        # 1. Transforma em minúsculo (Resolve o problema do uppercase)
        value = (value or "").strip().lower()

        # 2. Remove todos os acentos e diacríticos (ex: João -> joao, Ibiraçu -> ibiracu)
        value = unicodedata.normalize("NFD", value)
        value = value.encode("ascii", "ignore").decode("utf-8")

        # 3. Remove pontuações e caracteres especiais, mantendo apenas letras, números e espaços
        value = re.sub(r"[^a-z0-9\s]", " ", value)
        
        # 4. Remove espaços duplicados
        value = re.sub(r"\s+", " ", value)

        return value.strip()

    def _tokens(self, value: str):
        return self.normalize(value).split()
    
    def _is_valid(self, value: str):
        normalized = self.normalize(value)
        if len(normalized) < self.MIN_FUZZY_LENGTH:
            return False
        return bool(normalized.split())

    def _is_probable_truncation(
        self,
        short_tokens,
        long_tokens,
        full_ratio,
        token_set,
        token_sort,
    ):
        if not short_tokens or not long_tokens:
            return False

        if len(short_tokens) >= len(long_tokens):
            return False

        if len(short_tokens) < 2:
            return False

        token_ratio = len(short_tokens) / len(long_tokens)

        if token_ratio < 0.40:
            return False

        if token_set < 95:
            return False

        if full_ratio < 60 and token_sort < 60:
            return False

        return True

    def similarity_details(self, a: str, b: str) -> dict:
        # Aqui as duas strings (a_n e b_n) já entram totalmente sem acento e minúsculas
        a_n = self.normalize(a)
        b_n = self.normalize(b)

        if not a_n or not b_n:
            return {
                "score": 0.0,
                "method": "empty",
                "full_ratio": 0.0,
                "partial_ratio": 0.0,
                "token_set_ratio": 0.0,
                "token_sort_ratio": 0.0,
                "compact_ratio": 0.0,
                "contiguous_tokens": False,
                "prefix": False,
                "suffix": False,
            }

        if a_n == b_n:
            return {
                "score": 100.0,
                "method": "exact",
                "full_ratio": 100.0,
                "partial_ratio": 100.0,
                "token_set_ratio": 100.0,
                "token_sort_ratio": 100.0,
                "compact_ratio": 100.0,
                "contiguous_tokens": True,
                "prefix": True,
                "suffix": True,
            }

        full = ratio(a_n, b_n)
        partial = partial_ratio(a_n, b_n)
        token_set = token_set_ratio(a_n, b_n)
        token_sort = token_sort_ratio(a_n, b_n)

        compact_a = a_n.replace(" ", "")
        compact_b = b_n.replace(" ", "")
        compact = ratio(compact_a, compact_b)

        ta = self._tokens(a)
        tb = self._tokens(b)

        if len(ta) <= len(tb):
            shorter = ta
            longer = tb
        else:
            shorter = tb
            longer = ta

        contiguous = False

        if shorter and len(shorter) < len(longer):
            for i in range(
                len(longer) - len(shorter) + 1
            ):
                if longer[i:i + len(shorter)] == shorter:
                    contiguous = True
                    break

        prefix = bool(
            shorter
            and len(shorter) < len(longer)
            and longer[:len(shorter)] == shorter
        )

        suffix = bool(
            shorter
            and len(shorter) < len(longer)
            and longer[-len(shorter):] == shorter
        )

        truncation = self._is_probable_truncation(
            shorter,
            longer,
            full,
            token_set,
            token_sort,
        )

        score = (
            (full * 0.40)
            + (token_sort * 0.25)
            + (compact * 0.20)
            + (partial * 0.15)
        )

        method = "fuzzy"

        if truncation and contiguous:
            score = max(
                score,
                (full * 0.40)
                + (token_sort * 0.25)
                + (compact * 0.20)
                + (partial * 0.15),
            )
            method = "token_truncation"

        elif truncation and (prefix or suffix):
            method = "truncation"

        return {
            "score": round(min(score, 100.0), 2),
            "method": method,
            "full_ratio": round(full, 2),
            "partial_ratio": round(partial, 2),
            "token_set_ratio": round(token_set, 2),
            "token_sort_ratio": round(token_sort, 2),
            "compact_ratio": round(compact, 2),
            "contiguous_tokens": contiguous,
            "prefix": prefix,
            "suffix": suffix,
        }

    def similarity(self, a: str, b: str) -> float:
        return self.similarity_details(a, b)["score"]

    def are_same_entity(
        self,
        a: str,
        b: str,
        threshold: float = DEFAULT_THRESHOLD,
    ) -> bool:
        a_n = self.normalize(a)
        b_n = self.normalize(b)

        if not a_n or not b_n:
            return False

        if a_n == b_n:
            return True

        if len(a_n) < self.MIN_FUZZY_LENGTH:
            return False

        if len(b_n) < self.MIN_FUZZY_LENGTH:
            return False

        details = self.similarity_details(a, b)

        if details["method"] in {
            "token_truncation",
            "truncation",
        }:
            tokens_a = self._tokens(a)
            tokens_b = self._tokens(b)

            shorter = (
                tokens_a
                if len(tokens_a) <= len(tokens_b)
                else tokens_b
            )
            longer = (
                tokens_b
                if len(tokens_a) <= len(tokens_b)
                else tokens_a
            )

            if len(shorter) < 2:
                return False

            if len(shorter) / max(len(longer), 1) < 0.40:
                return False

        return details["score"] >= threshold
