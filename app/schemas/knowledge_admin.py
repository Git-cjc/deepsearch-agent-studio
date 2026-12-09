"""知识库与高频题库在线管理 Pydantic Schema 定义。"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class KBCollectionItem(BaseModel):
    kb_name: str
    description: str
    doc_count: int
    chunk_count: int


class KBCollectionsResponse(BaseModel):
    retrieval_mode: str
    collections: list[KBCollectionItem] = Field(default_factory=list)


class KBDocumentItem(BaseModel):
    note_id: int
    title: str
    kb_name: str
    sub_category: str
    source_type: str
    file_path: str
    word_count: int
    line_count: int
    question_heading_count: int
    updated_at: str
    chunk_count: int = 0


class KBDocumentListResponse(BaseModel):
    items: list[KBDocumentItem] = Field(default_factory=list)
    total: int


class KBIndexUpdateInfo(BaseModel):
    mode: str
    chunks_added: int
    total_chunks: int
    retrieval_mode: str


class KBTextIngestRequest(BaseModel):
    kb_name: str = Field(..., min_length=1, max_length=64)
    title: str = Field(..., min_length=1, max_length=200)
    content: str = Field(..., min_length=1)
    sub_category: str = Field(default="研搜沉淀", max_length=64)
    source_type: str = Field(default="AI研搜沉淀", max_length=64)
    filename: str | None = Field(default=None, max_length=180)
    linked_question_codes: list[str] = Field(default_factory=list)


class KBIngestResponse(BaseModel):
    status: str = "ok"
    document: KBDocumentItem
    index_update: KBIndexUpdateInfo
    linked_questions_updated: list[str] = Field(default_factory=list)


class KBDeleteResponse(BaseModel):
    status: str = "deleted"
    note_id: int
    file_path: str
    chunks_removed: int
    remaining_chunks: int


class CompanyStatItem(BaseModel):
    company: str = Field(..., min_length=1, max_length=32)
    hit_count: int = Field(..., ge=1)


class QuestionItem(BaseModel):
    question_code: str
    question_type: str
    category: str
    title: str
    frequency: int
    big_tech_hits: int
    has_note_answer: int
    note_id: int | None = None
    source_period: str
    company_stats: list[CompanyStatItem] = Field(default_factory=list)


class QuestionListResponse(BaseModel):
    items: list[QuestionItem] = Field(default_factory=list)
    total: int
    categories: list[str] = Field(default_factory=list)
    companies: list[str] = Field(default_factory=list)


class QuestionCreateRequest(BaseModel):
    question_code: str | None = Field(default=None, max_length=16)
    question_type: str = Field(default="技术问题", min_length=1, max_length=32)
    category: str = Field(..., min_length=1, max_length=64)
    title: str = Field(..., min_length=1, max_length=500)
    frequency: int = Field(..., ge=1)
    has_note_answer: int = Field(default=0, ge=0, le=1)
    note_id: int | None = Field(default=None, ge=1)
    source_period: str = Field(default="2026-08~2026-11", min_length=1, max_length=32)
    company_stats: list[CompanyStatItem] = Field(default_factory=list)


class QuestionUpdateRequest(BaseModel):
    question_type: str | None = Field(default=None, min_length=1, max_length=32)
    category: str | None = Field(default=None, min_length=1, max_length=64)
    title: str | None = Field(default=None, min_length=1, max_length=500)
    frequency: int | None = Field(default=None, ge=1)
    has_note_answer: int | None = Field(default=None, ge=0, le=1)
    note_id: int | None = Field(default=None, ge=1)
    source_period: str | None = Field(default=None, min_length=1, max_length=32)
    company_stats: list[CompanyStatItem] | None = None


class QuestionMutationResponse(BaseModel):
    status: str = "ok"
    question: QuestionItem
    semantics_refreshed: bool


class QuestionDeleteResponse(BaseModel):
    status: str = "deleted"
    question_code: str
    semantics_refreshed: bool


class QuestionImportRequest(BaseModel):
    format: Literal["csv", "markdown"]
    content: str = Field(..., min_length=1)


class QuestionImportResponse(BaseModel):
    status: str = "ok"
    imported_questions: int
    updated_questions: int
    company_stats_rows: int
    warnings: list[str] = Field(default_factory=list)
    semantics_refreshed: bool
