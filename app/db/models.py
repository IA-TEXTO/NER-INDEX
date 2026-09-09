from datetime import datetime
from sqlalchemy import Column, DateTime, Float, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import relationship
from app.db.database import Base

class Document(Base):
    __tablename__ = "documents"
    id = Column(Integer, primary_key=True)
    external_id = Column(String(255), unique=True, nullable=False, index=True)
    title = Column(String(500))
    content = Column(Text, nullable=False)
    file_path = Column(String(1000))
    created_at = Column(DateTime, default=datetime.utcnow)
    mentions = relationship("EntityMention", back_populates="document", cascade="all, delete-orphan")

class Entity(Base):
    __tablename__ = "entities"
    id = Column(Integer, primary_key=True)
    type = Column(String(50), nullable=False, index=True)
    value = Column(String(500), nullable=False)
    normalized_value = Column(String(500), nullable=False, index=True)
    mentions = relationship("EntityMention", back_populates="entity", cascade="all, delete-orphan")
    __table_args__ = (UniqueConstraint("type","normalized_value",name="uq_entity_type_value"),)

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
