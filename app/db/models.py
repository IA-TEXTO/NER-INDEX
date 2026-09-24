from datetime import datetime

from sqlalchemy import Boolean, Column, DateTime, Float, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import relationship

from app.db.database import Base


class Corpus(Base):
    """An isolated, persisted document collection used by every index."""

    __tablename__ = "corpora"

    id = Column(String(100), primary_key=True)
    title = Column(String(255), nullable=False)
    description = Column(Text)
    metadata_json = Column(Text, nullable=False, default="{}")
    is_active = Column(Boolean, nullable=False, default=False, index=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)

    documents = relationship("Document", back_populates="corpus", cascade="all, delete-orphan")
    entities = relationship("Entity", back_populates="corpus", cascade="all, delete-orphan")


class Document(Base):
    __tablename__ = "documents"

    id = Column(Integer, primary_key=True)
    corpus_id = Column(String(100), ForeignKey("corpora.id"), nullable=False, index=True)
    external_id = Column(String(255), nullable=False, index=True)
    title = Column(String(500))
    content = Column(Text, nullable=False)
    file_path = Column(String(1000))
    created_at = Column(DateTime, default=datetime.utcnow)

    corpus = relationship("Corpus", back_populates="documents")
    mentions = relationship("EntityMention", back_populates="document", cascade="all, delete-orphan")

    __table_args__ = (UniqueConstraint("corpus_id", "external_id", name="uq_documents_corpus_external"),)


class Entity(Base):
    __tablename__ = "entities"

    id = Column(Integer, primary_key=True)
    corpus_id = Column(String(100), ForeignKey("corpora.id"), nullable=False, index=True)
    type = Column(String(50), nullable=False, index=True)
    value = Column(String(500), nullable=False)
    normalized_value = Column(String(500), nullable=False, index=True)

    corpus = relationship("Corpus", back_populates="entities")
    mentions = relationship("EntityMention", back_populates="entity", cascade="all, delete-orphan")

    __table_args__ = (UniqueConstraint("corpus_id", "type", "normalized_value", name="uq_entity_corpus_type_value"),)


class EntityMention(Base):
    __tablename__ = "entity_mentions"

    id = Column(Integer, primary_key=True)
    document_id = Column(Integer, ForeignKey("documents.id"), nullable=False, index=True)
    entity_id = Column(Integer, ForeignKey("entities.id"), nullable=False, index=True)
    start_position = Column(Integer, nullable=False)
    end_position = Column(Integer, nullable=False)
    confidence = Column(Float)
    context = Column(Text)

    document = relationship("Document", back_populates="mentions")
    entity = relationship("Entity", back_populates="mentions")
