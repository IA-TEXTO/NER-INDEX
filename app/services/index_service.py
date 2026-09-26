# betindex/app/services/index_service.py

from sqlalchemy import select
from app.db.models import Document, Entity, EntityMention
from app.services.entity_normalizer import EntityNormalizer

class IndexService:
    def __init__(self, db, corpus_id="default", grouping_threshold=None):
        self.db = db
        self.corpus_id = corpus_id
        self.normalizer = EntityNormalizer()
        self.grouping_threshold = (
            self.normalizer.DEFAULT_THRESHOLD
            if grouping_threshold is None
            else min(max(float(grouping_threshold), 50.0), 100.0)
        )

    def _fuzzy_match(self, entity_type, value):
        normalized = self.normalizer.normalize(value)

        if not normalized:
            return None, {
                "matched": False,
                "score": 0.0,
                "threshold": self.grouping_threshold,
                "method": "empty",
                "source": value,
                "candidate": None,
            }

        exact = self.db.execute(
            select(Entity).where(
                Entity.corpus_id == self.corpus_id,
                Entity.type == entity_type,
                Entity.normalized_value == normalized,
            )
        ).scalar_one_or_none()

        if exact:
            return exact, {
                "matched": True,
                "score": 100.0,
                "threshold": self.grouping_threshold,
                "method": "exact",
                "source": value,
                "candidate": exact.value,
            }

        candidates = self.db.execute(
            select(Entity).where(
                Entity.corpus_id == self.corpus_id,
                Entity.type == entity_type
            )
        ).scalars().all()

        best = None
        best_details = None
        best_score = 0.0

        source_tokens = self.normalizer._tokens(value)

        for existing in candidates:
            details = self.normalizer.similarity_details(
                value,
                existing.value,
            )

            score = details["score"]

            candidate_tokens = self.normalizer._tokens(
                existing.value
            )

            shorter = (
                source_tokens
                if len(source_tokens) <= len(candidate_tokens)
                else candidate_tokens
            )

            longer = (
                candidate_tokens
                if len(source_tokens) <= len(candidate_tokens)
                else source_tokens
            )

            if details["method"] in {
                "token_truncation",
                "truncation",
            }:
                if len(shorter) < 2:
                    continue

                if (
                    len(shorter)
                    / max(len(longer), 1)
                    < 0.40
                ):
                    continue

            if len(self.normalizer.normalize(value)) < 7:
                if details.get("full_ratio", 0) < 85:
                    continue

            if score > best_score:
                best = existing
                best_score = score
                best_details = details

        threshold = self.grouping_threshold

        if best is not None and best_score >= threshold:
            return best, {
                "matched": True,
                "score": round(best_score, 2),
                "threshold": threshold,
                "method": best_details["method"],
                "source": value,
                "candidate": best.value,
                "details": best_details,
            }

        return None, {
            "matched": False,
            "score": round(best_score, 2),
            "threshold": threshold,
            "method": "new_entity",
            "source": value,
            "candidate": (
                best.value
                if best is not None
                else None
            ),
            "details": best_details,
        }

    def get_or_create_entity(self, entity_type, value):
        normalized = self.normalizer.normalize(value)

        exact = self.db.execute(
            select(Entity).where(
                Entity.corpus_id == self.corpus_id,
                Entity.type == entity_type,
                Entity.normalized_value == normalized,
            )
        ).scalar_one_or_none()

        if exact:
            fuzzy = {
                "matched": True,
                "score": 100.0,
                "threshold": self.grouping_threshold,
                "method": "exact",
                "source": value,
                "candidate": exact.value,
            }
            return exact, fuzzy

        entity, fuzzy = self._fuzzy_match(
            entity_type,
            value,
        )

        if entity:
            return entity, fuzzy

        entity = Entity(
            corpus_id=self.corpus_id,
            type=entity_type,
            value=value,
            normalized_value=normalized,
        )

        self.db.add(entity)
        self.db.flush()

        fuzzy["candidate"] = entity.value

        return entity, fuzzy

    @staticmethod
    def context(text, start, end, window=80):
        return text[
            max(0, start - window):
            min(len(text), end + window)
        ].strip()

    def index_document(
        self,
        external_id,
        content,
        entities,
        title=None,
        file_path=None,
    ):
        doc = Document(
            corpus_id=self.corpus_id,
            external_id=external_id,
            title=title,
            content=content,
            file_path=file_path,
        )

        self.db.add(doc)
        self.db.flush()

        total = 0
        response_entities = {}

        for entity_type, values in entities.items():

            if entity_type not in response_entities:
                response_entities[entity_type] = []

            for data in values:

                value = data.get("entidade")

                if not value:
                    continue

                entity, fuzzy_match = self.get_or_create_entity(
                    entity_type,
                    value,
                )

                if entity is None:
                    continue
                    
                positions = data.get("posicoes", [])

                for pos in positions:

                    start = pos.get("inicio")
                    end = pos.get("fim")

                    if start is None or end is None:
                        continue

                    self.db.add(
                        EntityMention(
                            document_id=doc.id,
                            entity_id=entity.id,
                            start_position=start,
                            end_position=end,
                            confidence=data.get("confianca"),
                            context=self.context(
                                content,
                                start,
                                end,
                            ),
                        )
                    )

                    total += 1

                # Mantém a entidade original na resposta da API sem agrupar o dicionário (revertido para a forma original do dict)
                # apenas anexando as novas chaves
                response_entity = dict(data)
                response_entity["id"] = entity.id
                response_entity["tipo"] = entity_type
                response_entity["fuzzy_match"] = fuzzy_match
                response_entity["entidade_canonica"] = entity.value

                response_entities[entity_type].append(response_entity)

        # Ordena cada lista alfabeticamente pela entidade detectada
        for entity_type in response_entities:
            response_entities[entity_type].sort(
                key=lambda item: (
                    item.get("entidade") or ""
                ).lower()
            )

        self.db.commit()

        return doc, total, response_entities
