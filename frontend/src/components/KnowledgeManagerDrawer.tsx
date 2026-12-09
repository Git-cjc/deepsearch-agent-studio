import {
  BookOutlined,
  CheckCircleOutlined,
  ClockCircleOutlined,
  DatabaseOutlined,
  DeleteOutlined,
  EditOutlined,
  FileMarkdownOutlined,
  FileTextOutlined,
  ImportOutlined,
  InboxOutlined,
  MinusCircleOutlined,
  PlusOutlined,
  ReloadOutlined,
  SearchOutlined,
  UploadOutlined
} from "@ant-design/icons";
import {
  Alert,
  App as AntApp,
  AutoComplete,
  Button,
  Drawer,
  Form,
  Input,
  InputNumber,
  Modal,
  Popconfirm,
  Segmented,
  Select,
  Space,
  Table,
  Tabs,
  Tag,
  Tooltip,
  Upload
} from "antd";
import type { ColumnsType } from "antd/es/table";
import type { UploadFile } from "antd/es/upload";
import { useCallback, useEffect, useMemo, useState } from "react";
import {
  createKnowledgeTextDocument,
  createQuestion,
  deleteKnowledgeDocument,
  deleteQuestion,
  importQuestionsFile,
  importQuestionsText,
  listKnowledgeCollections,
  listKnowledgeDocuments,
  listQuestions,
  updateQuestion,
  uploadKnowledgeDocument
} from "../lib/api";
import type {
  KnowledgeCollection,
  KnowledgeDocument,
  QuestionCompanyStat,
  QuestionImportResponse,
  QuestionItem
} from "../types";

interface KnowledgeManagerDrawerProps {
  open: boolean;
  onClose: () => void;
  refreshSignal?: number;
}

interface UploadDocFormValues {
  kb_name: string;
  title?: string;
  sub_category?: string;
  source_type?: string;
  linked_question_codes?: string;
}

interface NewNoteFormValues {
  kb_name: string;
  title: string;
  sub_category?: string;
  filename?: string;
  linked_question_codes?: string;
  content: string;
}

interface QuestionFormValues {
  question_code?: string;
  question_type: string;
  category: string;
  title: string;
  frequency: number;
  has_note_answer: number;
  note_id?: number | null;
  source_period?: string;
  company_stats?: Array<{ company?: string; hit_count?: number }>;
}

const DEFAULT_QUESTION_TYPES = [
  "八股",
  "原理题",
  "场景题",
  "系统设计",
  "项目追问",
  "算法题",
  "概念题"
];

const CSV_IMPORT_PLACEHOLDER = `question_code,question_type,category,title,frequency,source_period,company_stats
Q0501,原理题,RAG,混合检索 BM25 与向量召回如何做 RRF 融合?,12,2026-Q1,字节跳动:5;阿里:4;腾讯:3`;

const MD_IMPORT_PLACEHOLDER = `| 题号 | 题型 | 分类 | 题目 | 频次 | 大厂考频 |
| --- | --- | --- | --- | --- | --- |
| Q0501 | 原理题 | RAG | 混合检索 BM25 与向量召回如何做 RRF 融合？ | 12 | 字节跳动×5, 阿里×4 |`;

export function parseQuestionCodes(raw?: string): string[] {
  if (!raw) {
    return [];
  }
  const seen = new Set<string>();
  const result: string[] = [];
  for (const part of raw.split(/[,，;\s]+/)) {
    const cleaned = part.trim().toUpperCase();
    if (cleaned && !seen.has(cleaned)) {
      seen.add(cleaned);
      result.push(cleaned);
    }
  }
  return result;
}

function formatDateTime(value: string): string {
  if (!value) {
    return "-";
  }
  const normalized = /[zZ]$|[+-]\d{2}:?\d{2}$/.test(value) ? value : `${value}Z`;
  const date = new Date(normalized);
  if (Number.isNaN(date.getTime())) {
    return value;
  }
  const y = date.getFullYear();
  const m = String(date.getMonth() + 1).padStart(2, "0");
  const d = String(date.getDate()).padStart(2, "0");
  const hh = String(date.getHours()).padStart(2, "0");
  const mm = String(date.getMinutes()).padStart(2, "0");
  return `${y}-${m}-${d} ${hh}:${mm}`;
}

function formatRetrievalMode(mode: string): { label: string; tone: "live" | "warn" } {
  const lower = (mode || "").toLowerCase();
  if (lower === "hybrid") {
    return { label: "混合检索 · hybrid", tone: "live" };
  }
  if (lower === "bm25_only") {
    return { label: "关键词检索 · bm25_only", tone: "warn" };
  }
  return { label: mode || "未知模式", tone: "warn" };
}

function stripFileExtension(filename: string): string {
  return filename.replace(/\.[^/.]+$/, "");
}

export function KnowledgeManagerDrawer({
  open,
  onClose,
  refreshSignal = 0
}: KnowledgeManagerDrawerProps) {
  const { message } = AntApp.useApp();
  const [activeTab, setActiveTab] = useState<"documents" | "questions">("documents");

  /* ---------------- Tab 1: Knowledge Base State ---------------- */
  const [retrievalMode, setRetrievalMode] = useState<string>("");
  const [collections, setCollections] = useState<KnowledgeCollection[]>([]);
  const [loadingCollections, setLoadingCollections] = useState(false);

  const [selectedKb, setSelectedKb] = useState<string>("");
  const [docKeywordInput, setDocKeywordInput] = useState<string>("");
  const [docKeyword, setDocKeyword] = useState<string>("");
  const [documents, setDocuments] = useState<KnowledgeDocument[]>([]);
  const [docTotal, setDocTotal] = useState(0);
  const [loadingDocs, setLoadingDocs] = useState(false);

  // Upload document modal
  const [uploadModalOpen, setUploadModalOpen] = useState(false);
  const [uploadFileList, setUploadFileList] = useState<UploadFile[]>([]);
  const [uploadRawFile, setUploadRawFile] = useState<File | null>(null);
  const [uploadingDoc, setUploadingDoc] = useState(false);
  const [uploadForm] = Form.useForm<UploadDocFormValues>();

  // New Markdown note modal
  const [noteModalOpen, setNoteModalOpen] = useState(false);
  const [creatingNote, setCreatingNote] = useState(false);
  const [noteForm] = Form.useForm<NewNoteFormValues>();

  /* ---------------- Tab 2: Question Bank State ---------------- */
  const [questions, setQuestions] = useState<QuestionItem[]>([]);
  const [questionTotal, setQuestionTotal] = useState(0);
  const [categories, setCategories] = useState<string[]>([]);
  const [companies, setCompanies] = useState<string[]>([]);
  const [loadingQuestions, setLoadingQuestions] = useState(false);

  const [qCategory, setQCategory] = useState<string>("");
  const [qCompany, setQCompany] = useState<string>("");
  const [qAnswerFilter, setQAnswerFilter] = useState<"all" | "1" | "0">("all");
  const [qKeywordInput, setQKeywordInput] = useState<string>("");
  const [qKeyword, setQKeyword] = useState<string>("");
  const [qPage, setQPage] = useState(1);
  const [qPageSize, setQPageSize] = useState(20);

  // Create / edit question modal
  const [questionModalOpen, setQuestionModalOpen] = useState(false);
  const [editingQuestion, setEditingQuestion] = useState<QuestionItem | null>(null);
  const [savingQuestion, setSavingQuestion] = useState(false);
  const [questionForm] = Form.useForm<QuestionFormValues>();

  // Batch import modal
  const [importModalOpen, setImportModalOpen] = useState(false);
  const [importMode, setImportMode] = useState<"file" | "text">("file");
  const [importFormat, setImportFormat] = useState<"csv" | "markdown">("csv");
  const [importContent, setImportContent] = useState("");
  const [importFileList, setImportFileList] = useState<UploadFile[]>([]);
  const [importRawFile, setImportRawFile] = useState<File | null>(null);
  const [importingQuestions, setImportingQuestions] = useState(false);
  const [importResult, setImportResult] = useState<QuestionImportResponse | null>(null);

  /* ---------------- Data Loaders ---------------- */
  const fetchCollections = useCallback(async () => {
    setLoadingCollections(true);
    try {
      const res = await listKnowledgeCollections();
      setRetrievalMode(res.retrieval_mode || "");
      setCollections(res.collections || []);
    } catch (error) {
      message.error(error instanceof Error ? error.message : "加载知识库专题失败");
    } finally {
      setLoadingCollections(false);
    }
  }, [message]);

  const fetchDocuments = useCallback(async () => {
    setLoadingDocs(true);
    try {
      const res = await listKnowledgeDocuments({
        kb_name: selectedKb || undefined,
        q: docKeyword || undefined
      });
      setDocuments(res.items || []);
      setDocTotal(res.total ?? (res.items ? res.items.length : 0));
    } catch (error) {
      message.error(error instanceof Error ? error.message : "加载知识库文档失败");
    } finally {
      setLoadingDocs(false);
    }
  }, [docKeyword, message, selectedKb]);

  const fetchQuestions = useCallback(async () => {
    setLoadingQuestions(true);
    try {
      const res = await listQuestions({
        category: qCategory || undefined,
        company: qCompany || undefined,
        has_note_answer:
          qAnswerFilter === "1" ? 1 : qAnswerFilter === "0" ? 0 : undefined,
        q: qKeyword || undefined,
        limit: qPageSize,
        offset: (qPage - 1) * qPageSize
      });
      setQuestions(res.items || []);
      setQuestionTotal(res.total ?? 0);
      setCategories(res.categories || []);
      setCompanies(res.companies || []);
    } catch (error) {
      message.error(error instanceof Error ? error.message : "加载高频题库失败");
    } finally {
      setLoadingQuestions(false);
    }
  }, [message, qAnswerFilter, qCategory, qCompany, qKeyword, qPage, qPageSize]);

  useEffect(() => {
    if (!open) {
      return;
    }
    void fetchCollections();
    void fetchDocuments();
  }, [open, refreshSignal, fetchCollections, fetchDocuments]);

  useEffect(() => {
    if (!open) {
      return;
    }
    if (activeTab === "questions" || refreshSignal > 0) {
      void fetchQuestions();
    }
  }, [open, activeTab, refreshSignal, fetchQuestions]);

  const totalDocsAcrossCollections = useMemo(
    () => collections.reduce((sum, item) => sum + Number(item.doc_count || 0), 0),
    [collections]
  );

  const totalChunksAcrossCollections = useMemo(
    () => collections.reduce((sum, item) => sum + Number(item.chunk_count || 0), 0),
    [collections]
  );

  const kbAutoCompleteOptions = useMemo(
    () =>
      collections.map((c) => ({
        value: c.kb_name,
        label: (
          <div className="kb-autocomplete-option">
            <span>{c.kb_name}</span>
            <span className="kb-autocomplete-meta">
              {c.doc_count} 篇 · {c.chunk_count} 块
            </span>
          </div>
        )
      })),
    [collections]
  );

  /* ---------------- Modal Form Sync Effects ---------------- */
  useEffect(() => {
    if (!uploadModalOpen) {
      return;
    }
    uploadForm.resetFields();
    uploadForm.setFieldsValue({
      kb_name: selectedKb || collections[0]?.kb_name || "",
      source_type: "在线上传"
    });
  }, [uploadModalOpen, selectedKb, collections, uploadForm]);

  useEffect(() => {
    if (!noteModalOpen) {
      return;
    }
    noteForm.resetFields();
    noteForm.setFieldsValue({
      kb_name: selectedKb || collections[0]?.kb_name || "",
      sub_category: "在线笔记"
    });
  }, [noteModalOpen, selectedKb, collections, noteForm]);

  useEffect(() => {
    if (!questionModalOpen) {
      return;
    }
    questionForm.resetFields();
    if (editingQuestion) {
      questionForm.setFieldsValue({
        question_code: editingQuestion.question_code,
        question_type: editingQuestion.question_type,
        category: editingQuestion.category,
        title: editingQuestion.title,
        frequency: editingQuestion.frequency,
        has_note_answer: editingQuestion.has_note_answer ? 1 : 0,
        note_id: editingQuestion.note_id,
        source_period: editingQuestion.source_period,
        company_stats: (editingQuestion.company_stats || []).map((row) => ({
          company: row.company,
          hit_count: row.hit_count
        }))
      });
    } else {
      questionForm.setFieldsValue({
        question_type: "原理题",
        category: qCategory || categories[0] || "",
        frequency: 1,
        has_note_answer: 0,
        company_stats: []
      });
    }
  }, [questionModalOpen, editingQuestion, qCategory, categories, questionForm]);

  /* ---------------- Tab 1 Handlers ---------------- */
  function openUploadModal() {
    setUploadFileList([]);
    setUploadRawFile(null);
    setUploadModalOpen(true);
  }

  async function handleUploadDocSubmit() {
    let values: UploadDocFormValues;
    try {
      values = await uploadForm.validateFields();
    } catch {
      return;
    }

    const picked = uploadRawFile || uploadFileList[0]?.originFileObj;
    if (!picked) {
      message.warning("请先选择需要上传的文档（.md / .txt / .pdf / .docx）");
      return;
    }

    setUploadingDoc(true);
    try {
      const linkedCodes = parseQuestionCodes(values.linked_question_codes);
      const res = await uploadKnowledgeDocument({
        file: picked,
        kb_name: values.kb_name.trim(),
        title: values.title?.trim() || undefined,
        sub_category: values.sub_category?.trim() || undefined,
        source_type: values.source_type?.trim() || undefined,
        linked_question_codes: linkedCodes.length > 0 ? linkedCodes : undefined
      });
      const linkedNotice =
        res.linked_questions_updated?.length > 0
          ? `，并已将 ${res.linked_questions_updated.join("、")} 标记为已整理`
          : "";
      message.success(
        `入库成功：增量新增 ${res.index_update.chunks_added} 个分块（总计 ${res.index_update.total_chunks} 块）${linkedNotice}`
      );
      setUploadModalOpen(false);
      setUploadFileList([]);
      setUploadRawFile(null);
      await Promise.all([fetchCollections(), fetchDocuments()]);
      if (res.linked_questions_updated?.length > 0) {
        void fetchQuestions();
      }
    } catch (error) {
      message.error(error instanceof Error ? error.message : "上传文档入库失败");
    } finally {
      setUploadingDoc(false);
    }
  }

  function openNoteModal() {
    setNoteModalOpen(true);
  }

  async function handleNewNoteSubmit() {
    let values: NewNoteFormValues;
    try {
      values = await noteForm.validateFields();
    } catch {
      return;
    }

    setCreatingNote(true);
    try {
      const linkedCodes = parseQuestionCodes(values.linked_question_codes);
      const res = await createKnowledgeTextDocument({
        kb_name: values.kb_name.trim(),
        title: values.title.trim(),
        content: values.content,
        sub_category: values.sub_category?.trim() || undefined,
        source_type: "在线笔记",
        filename: values.filename?.trim() || undefined,
        linked_question_codes: linkedCodes.length > 0 ? linkedCodes : undefined
      });
      const linkedNotice =
        res.linked_questions_updated?.length > 0
          ? `，并已将 ${res.linked_questions_updated.join("、")} 标记为已整理`
          : "";
      message.success(
        `笔记已入库：增量新增 ${res.index_update.chunks_added} 个分块（总计 ${res.index_update.total_chunks} 块）${linkedNotice}`
      );
      setNoteModalOpen(false);
      await Promise.all([fetchCollections(), fetchDocuments()]);
      if (res.linked_questions_updated?.length > 0) {
        void fetchQuestions();
      }
    } catch (error) {
      message.error(error instanceof Error ? error.message : "新建笔记入库失败");
    } finally {
      setCreatingNote(false);
    }
  }

  async function handleDeleteDoc(doc: KnowledgeDocument) {
    try {
      const res = await deleteKnowledgeDocument(doc.note_id);
      message.success(
        `已删除「${doc.title}」，同步移除 ${res.chunks_removed} 个索引分块（剩余 ${res.remaining_chunks} 块）`
      );
      await Promise.all([fetchCollections(), fetchDocuments()]);
      void fetchQuestions();
    } catch (error) {
      message.error(error instanceof Error ? error.message : "删除文档失败");
    }
  }

  /* ---------------- Tab 2 Handlers ---------------- */
  function openCreateQuestionModal() {
    setEditingQuestion(null);
    setQuestionModalOpen(true);
  }

  function openEditQuestionModal(item: QuestionItem) {
    setEditingQuestion(item);
    setQuestionModalOpen(true);
  }

  async function handleQuestionSubmit() {
    let values: QuestionFormValues;
    try {
      values = await questionForm.validateFields();
    } catch {
      return;
    }

    const cleanedStats: QuestionCompanyStat[] = (values.company_stats || [])
      .map((row) => ({
        company: (row?.company || "").trim(),
        hit_count: Number(row?.hit_count || 0)
      }))
      .filter((row) => row.company.length > 0 && row.hit_count > 0);

    setSavingQuestion(true);
    try {
      if (editingQuestion) {
        const res = await updateQuestion(editingQuestion.question_code, {
          question_type: values.question_type.trim(),
          category: values.category.trim(),
          title: values.title.trim(),
          frequency: Number(values.frequency ?? 0),
          has_note_answer: Number(values.has_note_answer ? 1 : 0),
          note_id:
            values.note_id === undefined || values.note_id === null
              ? null
              : Number(values.note_id),
          source_period: values.source_period?.trim() || "",
          company_stats: cleanedStats
        });
        message.success(
          `题目 ${res.question.question_code} 已更新${
            res.semantics_refreshed ? "（语义元信息已同步）" : ""
          }`
        );
      } else {
        const res = await createQuestion({
          question_code: values.question_code?.trim() || undefined,
          question_type: values.question_type.trim(),
          category: values.category.trim(),
          title: values.title.trim(),
          frequency: Number(values.frequency ?? 0),
          has_note_answer: Number(values.has_note_answer ? 1 : 0),
          note_id:
            values.note_id === undefined || values.note_id === null
              ? null
              : Number(values.note_id),
          source_period: values.source_period?.trim() || undefined,
          company_stats: cleanedStats
        });
        message.success(
          `已新增题目 ${res.question.question_code}${
            res.semantics_refreshed ? "（语义元信息已同步）" : ""
          }`
        );
      }
      setQuestionModalOpen(false);
      await fetchQuestions();
    } catch (error) {
      message.error(error instanceof Error ? error.message : "保存题目失败");
    } finally {
      setSavingQuestion(false);
    }
  }

  async function handleDeleteQuestion(item: QuestionItem) {
    try {
      const res = await deleteQuestion(item.question_code);
      message.success(
        `已删除题目 ${res.question_code}${
          res.semantics_refreshed ? "（语义元信息已同步）" : ""
        }`
      );
      await fetchQuestions();
    } catch (error) {
      message.error(error instanceof Error ? error.message : "删除题目失败");
    }
  }

  function openImportModal() {
    setImportResult(null);
    setImportFileList([]);
    setImportRawFile(null);
    setImportContent("");
    setImportMode("file");
    setImportFormat("csv");
    setImportModalOpen(true);
  }

  async function handleImportSubmit() {
    if (importMode === "file") {
      const picked = importRawFile || importFileList[0]?.originFileObj;
      if (!picked) {
        message.warning("请先选择 .csv 或 .md 题库文件");
        return;
      }
      setImportingQuestions(true);
      try {
        const res = await importQuestionsFile(picked);
        setImportResult(res);
        message.success(
          `导入完成：新增 ${res.imported_questions} 题，更新 ${res.updated_questions} 题，大厂考频 ${res.company_stats_rows} 条`
        );
        setQPage(1);
        await fetchQuestions();
      } catch (error) {
        message.error(error instanceof Error ? error.message : "批量导入失败");
      } finally {
        setImportingQuestions(false);
      }
      return;
    }

    if (!importContent.trim()) {
      message.warning("请粘贴需要导入的 CSV 或 Markdown 内容");
      return;
    }
    setImportingQuestions(true);
    try {
      const res = await importQuestionsText(importFormat, importContent);
      setImportResult(res);
      message.success(
        `导入完成：新增 ${res.imported_questions} 题，更新 ${res.updated_questions} 题，大厂考频 ${res.company_stats_rows} 条`
      );
      setQPage(1);
      await fetchQuestions();
    } catch (error) {
      message.error(error instanceof Error ? error.message : "批量导入失败");
    } finally {
      setImportingQuestions(false);
    }
  }

  /* ---------------- Table Columns ---------------- */
  const documentColumns: ColumnsType<KnowledgeDocument> = [
    {
      title: "文档标题与路径",
      dataIndex: "title",
      key: "title",
      width: 310,
      render: (_value, record) => (
        <div className="kb-doc-title-cell">
          <div className="kb-doc-title-line">
            <strong title={record.title}>{record.title}</strong>
            {record.sub_category ? (
              <span className="kb-subtle-chip">{record.sub_category}</span>
            ) : null}
          </div>
          <code className="kb-doc-path" title={record.file_path}>
            {record.file_path}
          </code>
        </div>
      )
    },
    {
      title: "所属专题",
      dataIndex: "kb_name",
      key: "kb_name",
      width: 140,
      render: (kbName: string) => <span className="kb-topic-pill">{kbName}</span>
    },
    {
      title: "来源",
      dataIndex: "source_type",
      key: "source_type",
      width: 105,
      render: (source: string) => (
        <span className="kb-muted-text">{source || "本地笔记"}</span>
      )
    },
    {
      title: "内容规模 / 索引分块",
      key: "stats",
      width: 190,
      render: (_value, record) => (
        <div className="kb-mono-stats">
          <span>{record.word_count.toLocaleString()} 字</span>
          <span className="kb-stat-sep">·</span>
          <span>{record.line_count} 行</span>
          <span className="kb-stat-sep">·</span>
          <strong className="kb-chunk-highlight">{record.chunk_count} 块</strong>
          {record.question_heading_count > 0 ? (
            <span className="kb-stat-extra">（{record.question_heading_count} 题）</span>
          ) : null}
        </div>
      )
    },
    {
      title: "更新时间",
      dataIndex: "updated_at",
      key: "updated_at",
      width: 135,
      render: (value: string) => (
        <span className="kb-mono-time">{formatDateTime(value)}</span>
      )
    },
    {
      title: "操作",
      key: "actions",
      width: 82,
      align: "right",
      render: (_value, record) => (
        <Popconfirm
          cancelText="取消"
          description="将同步删除磁盘文件、数据库记录与本地 RAG 索引分块。"
          okButtonProps={{ danger: true }}
          okText="确认删除"
          onConfirm={() => void handleDeleteDoc(record)}
          title={`删除「${record.title}」？`}
        >
          <Button
            aria-label={`删除文档 ${record.title}`}
            danger
            icon={<DeleteOutlined />}
            size="small"
            type="text"
          >
            删除
          </Button>
        </Popconfirm>
      )
    }
  ];

  const questionColumns: ColumnsType<QuestionItem> = [
    {
      title: "题号",
      dataIndex: "question_code",
      key: "question_code",
      width: 88,
      render: (code: string) => <code className="kb-code-badge">{code}</code>
    },
    {
      title: "题型 / 分类",
      key: "type_cat",
      width: 145,
      render: (_value, record) => (
        <div className="kb-q-meta-stack">
          <span className="kb-topic-pill">{record.category}</span>
          <span className="kb-subtle-chip">{record.question_type}</span>
        </div>
      )
    },
    {
      title: "题干",
      dataIndex: "title",
      key: "title",
      width: 280,
      render: (title: string, record) => (
        <div className="kb-q-title-cell">
          <span>{title}</span>
          {record.source_period ? (
            <small className="kb-q-period">{record.source_period}</small>
          ) : null}
        </div>
      )
    },
    {
      title: "频次",
      dataIndex: "frequency",
      key: "frequency",
      width: 88,
      align: "right",
      render: (freq: number, record) => (
        <div className="kb-freq-cell">
          <strong>{freq}</strong>
          {record.big_tech_hits > 0 ? (
            <small>大厂 {record.big_tech_hits}</small>
          ) : null}
        </div>
      )
    },
    {
      title: "大厂考频",
      dataIndex: "company_stats",
      key: "company_stats",
      width: 195,
      render: (stats: QuestionCompanyStat[]) =>
        stats && stats.length > 0 ? (
          <div className="kb-company-tags">
            {stats.map((row) => (
              <Tag className="kb-company-tag" key={`${row.company}-${row.hit_count}`}>
                {row.company} ×{row.hit_count}
              </Tag>
            ))}
          </div>
        ) : (
          <span className="kb-muted-text">-</span>
        )
    },
    {
      title: "整理状态",
      dataIndex: "has_note_answer",
      key: "has_note_answer",
      width: 102,
      render: (flag: number, record) =>
        flag ? (
          <Tooltip
            title={
              record.note_id ? `已关联知识库笔记 #${record.note_id}` : "已整理到知识库"
            }
          >
            <span className="kb-answer-badge kb-answer-badge--done">
              <CheckCircleOutlined aria-hidden />
              已整理
            </span>
          </Tooltip>
        ) : (
          <span className="kb-answer-badge kb-answer-badge--todo">
            <ClockCircleOutlined aria-hidden />
            未整理
          </span>
        )
    },
    {
      title: "操作",
      key: "actions",
      width: 112,
      align: "right",
      render: (_value, record) => (
        <Space size={2}>
          <Button
            aria-label={`编辑题目 ${record.question_code}`}
            icon={<EditOutlined />}
            onClick={() => openEditQuestionModal(record)}
            size="small"
            type="text"
          >
            编辑
          </Button>
          <Popconfirm
            cancelText="取消"
            description="删除后将同步移除该题的大厂考频统计。"
            okButtonProps={{ danger: true }}
            okText="删除"
            onConfirm={() => void handleDeleteQuestion(record)}
            title={`删除题目 ${record.question_code}？`}
          >
            <Button
              aria-label={`删除题目 ${record.question_code}`}
              danger
              icon={<DeleteOutlined />}
              size="small"
              type="text"
            />
          </Popconfirm>
        </Space>
      )
    }
  ];

  const retrievalBadge = formatRetrievalMode(retrievalMode);

  const handleGlobalRefresh = () => {
    if (activeTab === "documents") {
      void fetchCollections();
      void fetchDocuments();
    } else {
      void fetchQuestions();
    }
  };

  return (
    <>
      <Drawer
        className="kb-manager-drawer"
        extra={
          <Space size={10}>
            {retrievalMode ? (
              <span
                className={`kb-retrieval-badge kb-retrieval-badge--${retrievalBadge.tone}`}
              >
                <i className="status-dot" aria-hidden="true" />
                {retrievalBadge.label}
              </span>
            ) : null}
            <Tooltip title="刷新当前数据">
              <Button
                aria-label="刷新知识库与题库"
                icon={
                  <ReloadOutlined
                    spin={loadingCollections || loadingDocs || loadingQuestions}
                  />
                }
                onClick={handleGlobalRefresh}
                size="small"
              >
                刷新
              </Button>
            </Tooltip>
          </Space>
        }
        onClose={onClose}
        open={open}
        placement="right"
        title={
          <div className="kb-drawer-title">
            <span className="panel-kicker">KNOWLEDGE & QUESTION BANK</span>
            <div className="kb-drawer-title-main">
              <DatabaseOutlined aria-hidden />
              <span>知识库与题库在线管理</span>
            </div>
          </div>
        }
        width="min(1120px, 95vw)"
      >
        <Tabs
          activeKey={activeTab}
          className="kb-manager-tabs"
          items={[
            {
              key: "documents",
              label: (
                <span className="kb-tab-label">
                  <BookOutlined aria-hidden />
                  知识库文档
                  <em className="kb-tab-count">{totalDocsAcrossCollections}</em>
                </span>
              ),
              children: (
                <div className="kb-tab-panel">
                  {/* Top Collection Cards */}
                  <section className="kb-collections-section" aria-label="知识库专题概览">
                    <div className="kb-collections-grid">
                      <button
                        className={`kb-collection-card ${
                          selectedKb === "" ? "kb-collection-card--active" : ""
                        }`}
                        onClick={() => setSelectedKb("")}
                        type="button"
                      >
                        <div className="kb-collection-card-top">
                          <strong>全部专题</strong>
                          <span className="kb-collection-badge">
                            {collections.length} 库
                          </span>
                        </div>
                        <p>跨专题浏览与检索全部已入库知识笔记与文档。</p>
                        <div className="kb-collection-metrics">
                          <span>
                            <em>{totalDocsAcrossCollections}</em> 篇文档
                          </span>
                          <span>
                            <em>{totalChunksAcrossCollections}</em> 索引分块
                          </span>
                        </div>
                      </button>

                      {collections.map((col) => {
                        const isSelected = selectedKb === col.kb_name;
                        return (
                          <button
                            className={`kb-collection-card ${
                              isSelected ? "kb-collection-card--active" : ""
                            }`}
                            key={col.kb_name}
                            onClick={() =>
                              setSelectedKb(isSelected ? "" : col.kb_name)
                            }
                            type="button"
                          >
                            <div className="kb-collection-card-top">
                              <strong title={col.kb_name}>{col.kb_name}</strong>
                              <span className="kb-collection-badge">
                                {col.chunk_count} 块
                              </span>
                            </div>
                            <p title={col.description}>
                              {col.description || "自定义知识库专题"}
                            </p>
                            <div className="kb-collection-metrics">
                              <span>
                                <em>{col.doc_count}</em> 篇文档
                              </span>
                              <span>
                                <em>{col.chunk_count}</em> 分块
                              </span>
                            </div>
                          </button>
                        );
                      })}
                    </div>
                  </section>

                  {/* Documents Filter & Actions Toolbar */}
                  <div className="kb-toolbar">
                    <div className="kb-toolbar-filters">
                      <Select
                        allowClear
                        className="kb-filter-select"
                        onChange={(value) => setSelectedKb(value || "")}
                        options={collections.map((c) => ({
                          value: c.kb_name,
                          label: `${c.kb_name} (${c.doc_count})`
                        }))}
                        placeholder="按专题筛选"
                        value={selectedKb || undefined}
                      />
                      <Input.Search
                        allowClear
                        className="kb-filter-search"
                        enterButton={<SearchOutlined />}
                        onChange={(e) => {
                          const val = e.target.value;
                          setDocKeywordInput(val);
                          if (!val) {
                            setDocKeyword("");
                          }
                        }}
                        onSearch={(val) => setDocKeyword(val.trim())}
                        placeholder="搜索文档标题、子分类或路径..."
                        value={docKeywordInput}
                      />
                    </div>
                    <div className="kb-toolbar-actions">
                      <Button
                        icon={<FileMarkdownOutlined />}
                        onClick={openNoteModal}
                      >
                        新建 Markdown 笔记
                      </Button>
                      <Button
                        icon={<UploadOutlined />}
                        onClick={openUploadModal}
                        type="primary"
                      >
                        上传文档入库
                      </Button>
                    </div>
                  </div>

                  {/* Documents Table */}
                  <Table<KnowledgeDocument>
                    className="kb-data-table"
                    columns={documentColumns}
                    dataSource={documents}
                    loading={loadingDocs}
                    locale={{
                      emptyText: "暂无匹配的知识库文档，点击右上角上传或新建笔记"
                    }}
                    pagination={{
                      pageSize: 15,
                      showSizeChanger: true,
                      pageSizeOptions: [15, 30, 50],
                      showTotal: () => `共 ${docTotal} 篇文档`
                    }}
                    rowKey="note_id"
                    scroll={{ x: 860 }}
                    size="small"
                  />
                </div>
              )
            },
            {
              key: "questions",
              label: (
                <span className="kb-tab-label">
                  <FileTextOutlined aria-hidden />
                  高频题库表
                  {questionTotal > 0 ? (
                    <em className="kb-tab-count">{questionTotal}</em>
                  ) : null}
                </span>
              ),
              children: (
                <div className="kb-tab-panel">
                  {/* Questions Filter & Actions Toolbar */}
                  <div className="kb-toolbar kb-toolbar--wrap">
                    <div className="kb-toolbar-filters">
                      <Select
                        allowClear
                        className="kb-filter-select kb-filter-select--sm"
                        onChange={(value) => {
                          setQCategory(value || "");
                          setQPage(1);
                        }}
                        options={categories.map((cat) => ({
                          value: cat,
                          label: cat
                        }))}
                        placeholder="全部分类"
                        value={qCategory || undefined}
                      />
                      <Select
                        allowClear
                        className="kb-filter-select kb-filter-select--sm"
                        onChange={(value) => {
                          setQCompany(value || "");
                          setQPage(1);
                        }}
                        options={companies.map((comp) => ({
                          value: comp,
                          label: comp
                        }))}
                        placeholder="全部大厂"
                        value={qCompany || undefined}
                      />
                      <Segmented
                        onChange={(val) => {
                          setQAnswerFilter(val as "all" | "1" | "0");
                          setQPage(1);
                        }}
                        options={[
                          { label: "全部", value: "all" },
                          { label: "已整理", value: "1" },
                          { label: "未整理", value: "0" }
                        ]}
                        value={qAnswerFilter}
                      />
                      <Input.Search
                        allowClear
                        className="kb-filter-search"
                        enterButton={<SearchOutlined />}
                        onChange={(e) => {
                          const val = e.target.value;
                          setQKeywordInput(val);
                          if (!val) {
                            setQKeyword("");
                            setQPage(1);
                          }
                        }}
                        onSearch={(val) => {
                          setQKeyword(val.trim());
                          setQPage(1);
                        }}
                        placeholder="搜索题号或题干关键词..."
                        value={qKeywordInput}
                      />
                    </div>
                    <div className="kb-toolbar-actions">
                      <Button
                        icon={<ImportOutlined />}
                        onClick={openImportModal}
                      >
                        批量导入 CSV/MD
                      </Button>
                      <Button
                        icon={<PlusOutlined />}
                        onClick={openCreateQuestionModal}
                        type="primary"
                      >
                        新增题目
                      </Button>
                    </div>
                  </div>

                  {/* Questions Table */}
                  <Table<QuestionItem>
                    className="kb-data-table"
                    columns={questionColumns}
                    dataSource={questions}
                    loading={loadingQuestions}
                    locale={{
                      emptyText: "暂无匹配的高频题目"
                    }}
                    pagination={{
                      current: qPage,
                      pageSize: qPageSize,
                      total: questionTotal,
                      showSizeChanger: true,
                      pageSizeOptions: [20, 50, 100],
                      showTotal: (total) => `共 ${total} 道题`,
                      onChange: (page, size) => {
                        setQPage(page);
                        setQPageSize(size);
                      }
                    }}
                    rowKey="question_code"
                    scroll={{ x: 960 }}
                    size="small"
                  />
                </div>
              )
            }
          ]}
          onChange={(key) => setActiveTab(key as "documents" | "questions")}
        />
      </Drawer>

      {/* Modal 1: Upload Document into KB */}
      <Modal
        cancelText="取消"
        confirmLoading={uploadingDoc}
        destroyOnHidden
        okText="上传并增量建索引"
        onCancel={() => setUploadModalOpen(false)}
        onOk={() => void handleUploadDocSubmit()}
        open={uploadModalOpen}
        title="上传文档入库（支持 .md / .txt / .pdf / .docx）"
        width={600}
      >
        <Form form={uploadForm} layout="vertical" requiredMark="optional">
          <Form.Item label="选择文档文件" required>
            <Upload.Dragger
              accept=".md,.markdown,.txt,.pdf,.docx"
              beforeUpload={(file) => {
                setUploadRawFile(file);
                const currentTitle = uploadForm.getFieldValue("title");
                if (!currentTitle) {
                  uploadForm.setFieldValue("title", stripFileExtension(file.name));
                }
                return false;
              }}
              fileList={uploadFileList}
              maxCount={1}
              onChange={({ fileList }) => setUploadFileList(fileList.slice(-1))}
              onRemove={() => {
                setUploadRawFile(null);
              }}
            >
              <p className="ant-upload-drag-icon">
                <InboxOutlined />
              </p>
              <p className="ant-upload-text">点击或拖拽文件到此区域</p>
              <p className="ant-upload-hint">
                支持 Markdown、纯文本、PDF 与 Word (.docx)，自动清洗并增量更新本地混合索引
              </p>
            </Upload.Dragger>
          </Form.Item>

          <Form.Item
            extra="可从下拉框选择已有专题，或直接输入新专题名称自动创建"
            label="目标知识库专题"
            name="kb_name"
            rules={[{ required: true, message: "请选择或输入目标知识库专题" }]}
          >
            <AutoComplete
              filterOption={(inputValue, option) =>
                String(option?.value || "")
                  .toLowerCase()
                  .includes(inputValue.toLowerCase())
              }
              options={kbAutoCompleteOptions}
              placeholder="如：AI与Agent、后端与计算机基础，或输入新专题名"
            />
          </Form.Item>

          <div className="kb-form-grid-2">
            <Form.Item label="文档标题（可选）" name="title">
              <Input placeholder="留空将默认使用文件名" />
            </Form.Item>
            <Form.Item label="子分类（可选）" name="sub_category">
              <Input placeholder="如：在线上传 / 系统设计 / 面试复盘" />
            </Form.Item>
          </div>

          <div className="kb-form-grid-2">
            <Form.Item label="来源标识（可选）" name="source_type">
              <Input placeholder="如：在线上传 / 论文原文" />
            </Form.Item>
            <Form.Item
              extra="多个题号用逗号分隔，入库后将自动标记为已整理"
              label="关联题号（可选）"
              name="linked_question_codes"
            >
              <Input placeholder="如：Q0001, Q0123" />
            </Form.Item>
          </div>
        </Form>
      </Modal>

      {/* Modal 2: Create Markdown Note */}
      <Modal
        cancelText="取消"
        confirmLoading={creatingNote}
        destroyOnHidden
        okText="保存并增量建索引"
        onCancel={() => setNoteModalOpen(false)}
        onOk={() => void handleNewNoteSubmit()}
        open={noteModalOpen}
        title="新建 Markdown 笔记"
        width={720}
      >
        <Form form={noteForm} layout="vertical" requiredMark="optional">
          <div className="kb-form-grid-2">
            <Form.Item
              label="目标知识库专题"
              name="kb_name"
              rules={[{ required: true, message: "请选择或输入目标专题" }]}
            >
              <AutoComplete
                filterOption={(inputValue, option) =>
                  String(option?.value || "")
                    .toLowerCase()
                    .includes(inputValue.toLowerCase())
                }
                options={kbAutoCompleteOptions}
                placeholder="选择已有专题或输入新专题名"
              />
            </Form.Item>
            <Form.Item label="子分类（可选）" name="sub_category">
              <Input placeholder="如：在线笔记 / 专题沉淀" />
            </Form.Item>
          </div>

          <div className="kb-form-grid-2">
            <Form.Item
              label="笔记标题"
              name="title"
              rules={[{ required: true, message: "请输入笔记标题" }]}
            >
              <Input placeholder="如：混合检索与 Rerank 实践总结" />
            </Form.Item>
            <Form.Item label="自定义文件名（可选）" name="filename">
              <Input placeholder="留空自动生成，如 rag-rerank.md" />
            </Form.Item>
          </div>

          <Form.Item
            extra="入库成功后将自动把所填题号标记为「已整理」并绑定该笔记"
            label="关联题号（可选）"
            name="linked_question_codes"
          >
            <Input placeholder="如：Q0001, Q0042（多个用逗号分隔）" />
          </Form.Item>

          <Form.Item
            label="Markdown 正文"
            name="content"
            rules={[{ required: true, message: "请输入笔记正文内容" }]}
          >
            <Input.TextArea
              className="kb-mono-textarea"
              placeholder="# 标题&#10;&#10;支持标准 Markdown 语法（标题、代码块、表格与引用）..."
              rows={11}
            />
          </Form.Item>
        </Form>
      </Modal>

      {/* Modal 3: Create / Edit Question */}
      <Modal
        cancelText="取消"
        confirmLoading={savingQuestion}
        destroyOnHidden
        okText={editingQuestion ? "保存修改" : "新增题目"}
        onCancel={() => setQuestionModalOpen(false)}
        onOk={() => void handleQuestionSubmit()}
        open={questionModalOpen}
        title={
          editingQuestion
            ? `编辑题目 · ${editingQuestion.question_code}`
            : "新增高频面试题"
        }
        width={680}
      >
        <Form form={questionForm} layout="vertical" requiredMark="optional">
          <div className="kb-form-grid-3">
            <Form.Item
              extra={editingQuestion ? undefined : "留空自动生成顺位题号"}
              label="题号"
              name="question_code"
            >
              <Input
                disabled={Boolean(editingQuestion)}
                placeholder="如 Q0401（可选）"
              />
            </Form.Item>
            <Form.Item
              label="题型"
              name="question_type"
              rules={[{ required: true, message: "请输入题型" }]}
            >
              <AutoComplete
                options={DEFAULT_QUESTION_TYPES.map((t) => ({ value: t }))}
                placeholder="如：原理题 / 场景题"
              />
            </Form.Item>
            <Form.Item
              label="分类"
              name="category"
              rules={[{ required: true, message: "请输入分类" }]}
            >
              <AutoComplete
                filterOption={(inputValue, option) =>
                  String(option?.value || "")
                    .toLowerCase()
                    .includes(inputValue.toLowerCase())
                }
                options={categories.map((c) => ({ value: c }))}
                placeholder="选择或输入分类"
              />
            </Form.Item>
          </div>

          <Form.Item
            label="题干描述"
            name="title"
            rules={[{ required: true, message: "请输入题干内容" }]}
          >
            <Input.TextArea placeholder="输入完整的高频题干..." rows={2} />
          </Form.Item>

          <div className="kb-form-grid-4">
            <Form.Item
              label="总出现频次"
              name="frequency"
              rules={[{ required: true, message: "请输入频次" }]}
            >
              <InputNumber min={0} style={{ width: "100%" }} />
            </Form.Item>
            <Form.Item label="整理状态" name="has_note_answer">
              <Select
                options={[
                  { value: 0, label: "未整理" },
                  { value: 1, label: "已整理" }
                ]}
              />
            </Form.Item>
            <Form.Item label="关联笔记 ID" name="note_id">
              <InputNumber min={1} placeholder="可选" style={{ width: "100%" }} />
            </Form.Item>
            <Form.Item label="来源周期" name="source_period">
              <Input placeholder="如 2026-Q1" />
            </Form.Item>
          </div>

          <div className="kb-company-editor">
            <div className="kb-company-editor-header">
              <span>大厂考频明细</span>
              <small>
                别名（如“字节跳动”→“字节”、“阿里巴巴”→“阿里”）提交后会自动规范化
              </small>
            </div>
            <Form.List name="company_stats">
              {(fields, { add, remove }) => (
                <div className="kb-company-rows">
                  {fields.map(({ key, name, ...restField }) => (
                    <div className="kb-company-row" key={key}>
                      <Form.Item
                        {...restField}
                        name={[name, "company"]}
                        rules={[{ required: true, message: "请输入大厂名称" }]}
                        style={{ marginBottom: 0, flex: 1 }}
                      >
                        <AutoComplete
                          filterOption={(inputValue, option) =>
                            String(option?.value || "")
                              .toLowerCase()
                              .includes(inputValue.toLowerCase())
                          }
                          options={companies.map((c) => ({ value: c }))}
                          placeholder="大厂名称（如 字节跳动 / 阿里 / 腾讯）"
                        />
                      </Form.Item>
                      <Form.Item
                        {...restField}
                        name={[name, "hit_count"]}
                        rules={[{ required: true, message: "输入考频" }]}
                        style={{ marginBottom: 0, width: 120 }}
                      >
                        <InputNumber
                          addonAfter="次"
                          min={1}
                          placeholder="考频"
                          style={{ width: "100%" }}
                        />
                      </Form.Item>
                      <Button
                        aria-label="移除该大厂考频行"
                        danger
                        icon={<MinusCircleOutlined />}
                        onClick={() => remove(name)}
                        type="text"
                      />
                    </div>
                  ))}
                  <Button
                    block
                    icon={<PlusOutlined />}
                    onClick={() => add({ company: "", hit_count: 1 })}
                    type="dashed"
                  >
                    添加大厂考频行
                  </Button>
                </div>
              )}
            </Form.List>
          </div>
        </Form>
      </Modal>

      {/* Modal 4: Batch Import CSV / Markdown */}
      <Modal
        cancelText="关闭"
        confirmLoading={importingQuestions}
        destroyOnHidden
        okText="开始导入"
        onCancel={() => setImportModalOpen(false)}
        onOk={() => void handleImportSubmit()}
        open={importModalOpen}
        title="批量导入高频题库（CSV / Markdown）"
        width={680}
      >
        <div className="kb-import-stack">
          <div className="kb-import-controls">
            <Segmented
              onChange={(val) => {
                setImportMode(val as "file" | "text");
                setImportResult(null);
              }}
              options={[
                { label: "上传文件 (.csv / .md)", value: "file" },
                { label: "直接粘贴文本", value: "text" }
              ]}
              value={importMode}
            />
            {importMode === "text" ? (
              <Segmented
                onChange={(val) => setImportFormat(val as "csv" | "markdown")}
                options={[
                  { label: "CSV 格式", value: "csv" },
                  { label: "Markdown 表格", value: "markdown" }
                ]}
                value={importFormat}
              />
            ) : null}
          </div>

          {importMode === "file" ? (
            <Upload.Dragger
              accept=".csv,.md,.markdown"
              beforeUpload={(file) => {
                setImportRawFile(file);
                return false;
              }}
              fileList={importFileList}
              maxCount={1}
              onChange={({ fileList }) => setImportFileList(fileList.slice(-1))}
              onRemove={() => {
                setImportRawFile(null);
              }}
            >
              <p className="ant-upload-drag-icon">
                <InboxOutlined />
              </p>
              <p className="ant-upload-text">点击或拖拽 .csv / .md 题库文件到此区域</p>
              <p className="ant-upload-hint">
                支持自动去重 UPSERT 与大厂别名规范化，导入完成后展示统计与异常告警
              </p>
            </Upload.Dragger>
          ) : (
            <Input.TextArea
              className="kb-mono-textarea"
              onChange={(e) => setImportContent(e.target.value)}
              placeholder={
                importFormat === "csv"
                  ? CSV_IMPORT_PLACEHOLDER
                  : MD_IMPORT_PLACEHOLDER
              }
              rows={10}
              value={importContent}
            />
          )}

          {importResult ? (
            <div className="kb-import-result">
              <Alert
                description={
                  <div className="kb-import-stats">
                    <span>
                      新增题目：<strong>{importResult.imported_questions}</strong>
                    </span>
                    <span>
                      更新题目：<strong>{importResult.updated_questions}</strong>
                    </span>
                    <span>
                      大厂考频明细：<strong>{importResult.company_stats_rows}</strong> 行
                    </span>
                    <span>
                      语义元数据：
                      <strong>
                        {importResult.semantics_refreshed ? "已同步刷新" : "未变动"}
                      </strong>
                    </span>
                  </div>
                }
                message="批量导入执行完成"
                showIcon
                type="success"
              />
              {importResult.warnings && importResult.warnings.length > 0 ? (
                <Alert
                  description={
                    <ul className="kb-warning-list">
                      {importResult.warnings.map((warn, idx) => (
                        <li key={`${idx}-${warn}`}>{warn}</li>
                      ))}
                    </ul>
                  }
                  message={`导入告警（${importResult.warnings.length} 条）`}
                  showIcon
                  type="warning"
                />
              ) : null}
            </div>
          ) : null}
        </div>
      </Modal>
    </>
  );
}
