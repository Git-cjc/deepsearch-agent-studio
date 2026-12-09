export type ConnectionState = "connecting" | "connected" | "reconnecting" | "closed";

export type TaskStatus =
  | "pending"
  | "running"
  | "success"
  | "failed"
  | "cancelling"
  | "cancelled"
  | string;

export type MonitorEventName =
  | "task_started"
  | "session_created"
  | "intent_routed"
  | "plan_generated"
  | "tool_start"
  | "assistant_call"
  | "citation_check"
  | "file_generated"
  | "answer_delta"
  | "answer_reset"
  | "task_result"
  | "task_cancelled"
  | "error"
  | string;

export interface IntentCandidateScore {
  route: string;
  score: number;
}

export interface IntentRoutedData {
  intent?: "direct_chat" | "single_db" | "single_kb" | "single_web" | "deep_research" | string;
  intent_label?: string;
  source?: "rule_l0" | "semantic_l1" | "llm_l2" | "fallback" | string;
  source_label?: string;
  confidence?: number;
  reason?: string;
  target_subagent?: string | null;
  latency_ms?: number;
  top_candidates?: IntentCandidateScore[];
  hard_routed?: boolean;
  execution_mode?: "direct_chat" | "single_agent" | "deep_research" | string;
}

export interface CitationCheckData {
  passed?: boolean;
  action?: "passed" | "repair" | "limit_reached" | string;
  attempt?: number;
  ledger_count?: number;
  cited_ids?: string[];
  valid_evidence_id_ratio?: number | null;
  invalid_evidence_ids?: string[];
  grounded_url_ratio?: number | null;
  ungrounded_urls?: string[];
  has_reference_section?: boolean;
  issues?: string[];
}

export interface ResearchPlanStep {
  step_id: number;
  title: string;
  target_agent: string;
  query_focus: string;
  parallel_group?: number;
}

export interface ResearchPlanData {
  goal?: string;
  delivery_format?: "direct_answer" | "markdown_file" | "pdf_file" | string;
  steps?: ResearchPlanStep[];
  parallel_hint?: string;
  latency_ms?: number;
  model?: string;
}

export interface MonitorMessage {
  type: "monitor_event";
  event: MonitorEventName;
  message: string;
  data: Record<string, unknown>;
  timestamp: string;
  task_id?: string | null;
}

export interface PongMessage {
  type: "pong";
  message: string;
}

export type SocketMessage = MonitorMessage | PongMessage;

export interface TaskStartResponse {
  status: TaskStatus;
  thread_id: string;
  task_id: string;
}

export interface ModelMetricBreakdown {
  role?: string;
  calls: number;
  prompt_tokens: number;
  cached_tokens: number;
  completion_tokens: number;
  estimated_cost: number;
  latency_ms?: number;
}

export interface TaskMetric {
  task_id: string;
  llm_calls: number;
  prompt_tokens: number;
  cached_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  cache_hit_rate: number;
  estimated_cost: number;
  latency_ms: number;
  subagent_calls: Record<string, number>;
  tool_calls: Record<string, number>;
  tool_errors: Record<string, number>;
  model_breakdown: Record<string, ModelMetricBreakdown>;
  trace_file?: string | null;
}

export interface TaskDetailResponse {
  task_id: string;
  thread_id: string;
  query: string;
  status: TaskStatus;
  progress: number;
  current_step?: string | null;
  result?: string | null;
  error_message?: string | null;
  output_dir?: string | null;
  celery_task_id?: string | null;
  created_at: string;
  started_at?: string | null;
  finished_at?: string | null;
  updated_at: string;
  metrics?: TaskMetric | null;
}

export interface ThreadSummary {
  thread_id: string;
  title: string;
  turn_count: number;
  latest_task_id: string;
  latest_status: TaskStatus;
  created_at: string;
  updated_at: string;
}

export interface ThreadListResponse {
  threads: ThreadSummary[];
}

export interface ThreadTurnResponse {
  task: TaskDetailResponse;
  events: MonitorMessage[];
}

export interface ThreadDetailResponse {
  thread_id: string;
  turns: ThreadTurnResponse[];
}

export interface CancelTaskResponse {
  status: TaskStatus;
  thread_id: string;
  task_id: string;
  message?: string;
}

export interface UploadResponse {
  status: "uploaded" | string;
  files: string[];
}

export interface OutputFile {
  name: string;
  type: "file" | string;
  path: string;
  size: number;
  mtime: number;
}

export interface FileListResponse {
  files?: OutputFile[];
  error?: string;
}

export interface UploadedItem {
  uid: string;
  name: string;
  size: number;
  raw: File;
}

export interface ChatTurn {
  id: string;
  taskId?: string;
  content: string;
  events: MonitorMessage[];
  files: OutputFile[];
  isRunning: boolean;
  status?: TaskStatus;
  sessionPath?: string;
  result: string;
  errorMessage?: string;
  metrics?: TaskMetric | null;
  timestamp: string;
}

/* ---------------- Knowledge Base & Question Bank ---------------- */

export interface KnowledgeCollection {
  kb_name: string;
  description: string;
  doc_count: number;
  chunk_count: number;
}

export interface KnowledgeCollectionsResponse {
  retrieval_mode: string;
  collections: KnowledgeCollection[];
}

export interface KnowledgeDocument {
  note_id: number;
  title: string;
  kb_name: string;
  sub_category: string;
  source_type: string;
  file_path: string;
  word_count: number;
  line_count: number;
  question_heading_count: number;
  updated_at: string;
  chunk_count: number;
}

export interface KnowledgeDocumentListResponse {
  items: KnowledgeDocument[];
  total: number;
}

export interface KnowledgeIndexUpdate {
  mode: string;
  chunks_added: number;
  total_chunks: number;
  retrieval_mode: string;
}

export interface KnowledgeDocumentCreateResponse {
  status: string;
  document: KnowledgeDocument;
  index_update: KnowledgeIndexUpdate;
  linked_questions_updated: string[];
}

export interface KnowledgeDocumentDeleteResponse {
  status: string;
  note_id: number;
  file_path: string;
  chunks_removed: number;
  remaining_chunks: number;
}

export interface CreateKnowledgeTextPayload {
  kb_name: string;
  title: string;
  content: string;
  sub_category?: string;
  source_type?: string;
  filename?: string;
  linked_question_codes?: string[];
}

export interface UploadKnowledgeDocumentPayload {
  file: File;
  kb_name: string;
  title?: string;
  sub_category?: string;
  source_type?: string;
  linked_question_codes?: string[];
}

export interface QuestionCompanyStat {
  company: string;
  hit_count: number;
}

export interface QuestionItem {
  question_code: string;
  question_type: string;
  category: string;
  title: string;
  frequency: number;
  big_tech_hits: number;
  has_note_answer: number;
  note_id: number | null;
  source_period: string;
  company_stats: QuestionCompanyStat[];
}

export interface QuestionListResponse {
  items: QuestionItem[];
  total: number;
  categories: string[];
  companies: string[];
}

export interface QuestionListQuery {
  category?: string;
  company?: string;
  has_note_answer?: 0 | 1 | "";
  q?: string;
  limit?: number;
  offset?: number;
}

export interface QuestionCreatePayload {
  question_code?: string;
  question_type: string;
  category: string;
  title: string;
  frequency: number;
  has_note_answer?: number;
  note_id?: number | null;
  source_period?: string;
  company_stats: QuestionCompanyStat[];
}

export type QuestionUpdatePayload = Partial<QuestionCreatePayload>;

export interface QuestionMutationResponse {
  status: string;
  question: QuestionItem;
  semantics_refreshed: boolean;
}

export interface QuestionDeleteResponse {
  status: string;
  question_code: string;
  semantics_refreshed: boolean;
}

export interface QuestionImportResponse {
  status: string;
  imported_questions: number;
  updated_questions: number;
  company_stats_rows: number;
  warnings: string[];
  semantics_refreshed: boolean;
}
