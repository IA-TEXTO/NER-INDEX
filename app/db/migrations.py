"""Idempotent PostgreSQL upgrade for persisted corpus isolation."""
from __future__ import annotations

import shutil
from pathlib import Path

from sqlalchemy import text


DEFAULT_CORPUS_ID = "default"


def upgrade_schema(engine) -> None:
    """Move legacy rows into ``default`` and add per-corpus constraints."""

    if engine.dialect.name != "postgresql":
        return
    with engine.begin() as connection:
        connection.execute(text("""
            CREATE TABLE IF NOT EXISTS corpora (
                id VARCHAR(100) PRIMARY KEY,
                title VARCHAR(255) NOT NULL,
                description TEXT,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                is_active BOOLEAN NOT NULL DEFAULT FALSE,
                created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """))
        connection.execute(text("""
            INSERT INTO corpora (id, title, description, metadata_json, is_active, created_at, updated_at)
            VALUES ('default', 'Corpus principal', 'Documentos enviados ao BertIndex.', '{}', TRUE, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
            ON CONFLICT (id) DO NOTHING
        """))
        for table in ("documents", "entities"):
            connection.execute(text(f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS corpus_id VARCHAR(100)"))
            connection.execute(text(f"UPDATE {table} SET corpus_id = 'default' WHERE corpus_id IS NULL"))
            connection.execute(text(f"ALTER TABLE {table} ALTER COLUMN corpus_id SET NOT NULL"))
            connection.execute(text(f"CREATE INDEX IF NOT EXISTS ix_{table}_corpus_id ON {table} (corpus_id)"))
        connection.execute(text("""
            DO $$
            BEGIN
                IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'fk_documents_corpus') THEN
                    ALTER TABLE documents ADD CONSTRAINT fk_documents_corpus FOREIGN KEY (corpus_id) REFERENCES corpora(id);
                END IF;
                IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'fk_entities_corpus') THEN
                    ALTER TABLE entities ADD CONSTRAINT fk_entities_corpus FOREIGN KEY (corpus_id) REFERENCES corpora(id);
                END IF;
            END $$;
        """))
        # SQLAlchemy created a separate unique index for the legacy
        # ``external_id`` column.  It must become non-unique because two
        # isolated corpora may legitimately use the same external identifier.
        connection.execute(text("DROP INDEX IF EXISTS ix_documents_external_id"))
        connection.execute(text("CREATE INDEX IF NOT EXISTS ix_documents_external_id ON documents (external_id)"))
        connection.execute(text("""
            DO $$
            DECLARE constraint_name TEXT;
            BEGIN
                SELECT con.conname INTO constraint_name
                FROM pg_constraint con
                WHERE con.conrelid = 'documents'::regclass AND con.contype = 'u'
                  AND array_length(con.conkey, 1) = 1
                  AND (SELECT att.attname FROM pg_attribute att WHERE att.attrelid = con.conrelid AND att.attnum = con.conkey[1]) = 'external_id'
                LIMIT 1;
                IF constraint_name IS NOT NULL THEN
                    EXECUTE format('ALTER TABLE documents DROP CONSTRAINT %I', constraint_name);
                END IF;
                IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'uq_documents_corpus_external') THEN
                    ALTER TABLE documents ADD CONSTRAINT uq_documents_corpus_external UNIQUE (corpus_id, external_id);
                END IF;
            END $$;
        """))
        connection.execute(text("""
            DO $$
            DECLARE constraint_name TEXT;
            BEGIN
                SELECT con.conname INTO constraint_name
                FROM pg_constraint con
                WHERE con.conrelid = 'entities'::regclass AND con.contype = 'u'
                  AND array_length(con.conkey, 1) = 2
                  AND EXISTS (SELECT 1 FROM pg_attribute att WHERE att.attrelid = con.conrelid AND att.attnum = ANY(con.conkey) AND att.attname = 'type')
                  AND EXISTS (SELECT 1 FROM pg_attribute att WHERE att.attrelid = con.conrelid AND att.attnum = ANY(con.conkey) AND att.attname = 'normalized_value')
                LIMIT 1;
                IF constraint_name IS NOT NULL THEN
                    EXECUTE format('ALTER TABLE entities DROP CONSTRAINT %I', constraint_name);
                END IF;
                IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'uq_entity_corpus_type_value') THEN
                    ALTER TABLE entities ADD CONSTRAINT uq_entity_corpus_type_value UNIQUE (corpus_id, type, normalized_value);
                END IF;
            END $$;
        """))
        connection.execute(text("""
            UPDATE corpora SET is_active = TRUE
            WHERE id = 'default' AND NOT EXISTS (SELECT 1 FROM corpora WHERE is_active = TRUE)
        """))


def migrate_legacy_index_files(data_root: str | Path = "data") -> None:
    """Copy pre-collection artifacts into ``default`` without rebuilding."""

    root = Path(data_root)
    marker = root / ".corpus-index-layout-v1"
    if marker.exists():
        return
    layouts = {
        "bm25": ("bm25_index.json", "bm25_metadata.json"),
        "embeddings": ("embedding_matrix.npy", "embedding_document_ids.json", "embedding_metadata.json"),
    }
    for name, filenames in layouts.items():
        index_root = root / name
        destination = index_root / DEFAULT_CORPUS_ID
        if destination.exists() or not all((index_root / filename).exists() for filename in filenames):
            continue
        destination.mkdir(parents=True, exist_ok=True)
        for filename in filenames:
            shutil.copy2(index_root / filename, destination / filename)
    marker.touch()


def move_corpus_index_files(source_corpus_id: str, target_corpus_id: str, data_root: str | Path = "data") -> None:
    """Move complete persisted indexes when a legacy collection is adopted."""

    root = Path(data_root)
    for name in ("bm25", "embeddings"):
        source = root / name / source_corpus_id
        target = root / name / target_corpus_id
        if source.exists() and not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(source), str(target))
