"""Dependency-free definitions shared by the full parameter sweep and its tests."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import NamedTuple


SEARCH_THRESHOLDS = tuple(range(50, 101, 10))
INDEXING_GROUPING_THRESHOLDS = tuple(range(60, 101, 10))
NER_WEIGHTS = tuple(range(10, 51, 10))
EVALUATION_K = 10
EVALUATION_KS = (1, 3, 5, 10)
EVALUATION_NER_PROVIDER = "bertimbau-lenerbr"


class SweepParameters(NamedTuple):
    grouping_threshold: int
    search_threshold: int
    ner_weight: int
    bm25_weight: int


def parameter_grid() -> Iterator[SweepParameters]:
    """Yield the protocol grid with complementary NER/BM25 weights."""

    for grouping_threshold in INDEXING_GROUPING_THRESHOLDS:
        for search_threshold in SEARCH_THRESHOLDS:
            for ner_weight in NER_WEIGHTS:
                yield SweepParameters(
                    grouping_threshold,
                    search_threshold,
                    ner_weight,
                    100 - ner_weight,
                )


def average_p_at_ks(
    totals: Mapping[int, float],
    query_count: int,
) -> tuple[dict[str, float], float]:
    """Return macro P@K values and their unweighted arithmetic mean.

    The individual P@K values are first averaged over evaluable queries.  The
    winner's score then gives the four protocol cutoffs equal weight, instead
    of letting P@10 alone select a configuration.
    """

    divisor = max(query_count, 1)
    raw_p_at_k = {k: value / divisor for k, value in totals.items()}
    return (
        {str(k): round(value, 6) for k, value in raw_p_at_k.items()},
        round(sum(raw_p_at_k.values()) / len(EVALUATION_KS), 6),
    )
