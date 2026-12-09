import { API_BASE_URL } from "./config";
import type {
  CancelTaskResponse,
  CreateKnowledgeTextPayload,
  FileListResponse,
  KnowledgeCollectionsResponse,
  KnowledgeDocumentCreateResponse,
  KnowledgeDocumentDeleteResponse,
  KnowledgeDocumentListResponse,
  QuestionCreatePayload,
  QuestionDeleteResponse,
  QuestionImportResponse,
  QuestionListQuery,
  QuestionListResponse,
  QuestionMutationResponse,
  QuestionUpdatePayload,
  TaskStartResponse,
  ThreadDetailResponse,
  ThreadListResponse,
  UploadKnowledgeDocumentPayload,
  UploadResponse
} from "../types";

export class ApiError extends Error {
  status: number;
  detail?: unknown;

  constructor(status: number, message: string, detail?: unknown) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

export function isApiError(error: unknown, status?: number): error is ApiError {
  if (!(error instanceof ApiError)) {
    return false;
  }
  return status === undefined ? true : error.status === status;
}

function apiUrl(path: string): string {
  return `${API_BASE_URL}${path}`;
}

async function requestJson<T>(input: RequestInfo | URL, init?: RequestInit): Promise<T> {
  const response = await fetch(input, init);
  const contentType = response.headers.get("content-type") || "";
  const payload = contentType.includes("application/json")
    ? await response.json()
    : await response.text();

  if (!response.ok) {
    const message =
      typeof payload === "object" && payload && "detail" in payload
        ? String((payload as { detail: unknown }).detail)
        : typeof payload === "string" && payload.trim()
          ? payload.trim()
          : `HTTP ${response.status}`;
    throw new ApiError(response.status, message, payload);
  }

  return payload as T;
}

export async function startTask(query: string, threadId?: string): Promise<TaskStartResponse> {
  const body: { query: string; thread_id?: string } = { query };
  if (threadId) {
    body.thread_id = threadId;
  }

  const response = await requestJson<TaskStartResponse>(apiUrl("/api/tasks"), {
    method: "POST",
    headers: {
      "Content-Type": "application/json"
    },
    body: JSON.stringify(body)
  });

  return {
    ...response,
    thread_id: response.thread_id || threadId || response.task_id
  };
}

export async function cancelTask(taskId: string): Promise<CancelTaskResponse> {
  return requestJson<CancelTaskResponse>(apiUrl(`/api/tasks/${encodeURIComponent(taskId)}/cancel`), {
    method: "POST"
  });
}

export async function listThreads(limit?: number): Promise<ThreadListResponse> {
  const url = new URL(apiUrl("/api/threads"));
  if (typeof limit === "number") {
    url.searchParams.set("limit", String(limit));
  }
  return requestJson<ThreadListResponse>(url);
}

export async function getThreadDetail(threadId: string): Promise<ThreadDetailResponse> {
  return requestJson<ThreadDetailResponse>(apiUrl(`/api/threads/${encodeURIComponent(threadId)}`));
}

export async function uploadSessionFiles(
  files: File[],
  threadId: string
): Promise<UploadResponse> {
  const formData = new FormData();
  formData.append("thread_id", threadId);
  files.forEach((file) => formData.append("files", file));

  return requestJson<UploadResponse>(apiUrl("/api/upload"), {
    method: "POST",
    body: formData
  });
}

export async function listSessionFiles(path: string): Promise<FileListResponse> {
  const url = new URL(apiUrl("/api/files"));
  url.searchParams.set("path", path);
  return requestJson<FileListResponse>(url);
}

export function getDownloadUrl(path: string): string {
  const url = buildApiUrl("/api/download");
  url.searchParams.set("path", path);
  return url.toString();
}

function buildApiUrl(path: string): URL {
  const raw = apiUrl(path);
  if (/^https?:\/\//i.test(raw)) {
    return new URL(raw);
  }
  const origin =
    typeof window !== "undefined" && window.location?.origin
      ? window.location.origin
      : "http://localhost:8000";
  return new URL(raw, origin);
}

/* ---------------- Knowledge Base APIs ---------------- */

export async function listKnowledgeCollections(): Promise<KnowledgeCollectionsResponse> {
  return requestJson<KnowledgeCollectionsResponse>(apiUrl("/api/kb/collections"));
}

export async function listKnowledgeDocuments(params?: {
  kb_name?: string;
  q?: string;
}): Promise<KnowledgeDocumentListResponse> {
  const url = buildApiUrl("/api/kb/documents");
  if (params?.kb_name?.trim()) {
    url.searchParams.set("kb_name", params.kb_name.trim());
  }
  if (params?.q?.trim()) {
    url.searchParams.set("q", params.q.trim());
  }
  return requestJson<KnowledgeDocumentListResponse>(url);
}

export async function uploadKnowledgeDocument(
  payload: UploadKnowledgeDocumentPayload
): Promise<KnowledgeDocumentCreateResponse> {
  const formData = new FormData();
  formData.append("file", payload.file);
  formData.append("kb_name", payload.kb_name.trim());
  if (payload.title?.trim()) {
    formData.append("title", payload.title.trim());
  }
  if (payload.sub_category?.trim()) {
    formData.append("sub_category", payload.sub_category.trim());
  }
  if (payload.source_type?.trim()) {
    formData.append("source_type", payload.source_type.trim());
  }
  if (payload.linked_question_codes && payload.linked_question_codes.length > 0) {
    formData.append("linked_question_codes", payload.linked_question_codes.join(","));
  }

  return requestJson<KnowledgeDocumentCreateResponse>(apiUrl("/api/kb/documents"), {
    method: "POST",
    body: formData
  });
}

export async function createKnowledgeTextDocument(
  payload: CreateKnowledgeTextPayload
): Promise<KnowledgeDocumentCreateResponse> {
  return requestJson<KnowledgeDocumentCreateResponse>(apiUrl("/api/kb/documents/text"), {
    method: "POST",
    headers: {
      "Content-Type": "application/json"
    },
    body: JSON.stringify(payload)
  });
}

export async function deleteKnowledgeDocument(
  noteId: number
): Promise<KnowledgeDocumentDeleteResponse> {
  return requestJson<KnowledgeDocumentDeleteResponse>(
    apiUrl(`/api/kb/documents/${encodeURIComponent(String(noteId))}`),
    {
      method: "DELETE"
    }
  );
}

/* ---------------- Question Bank APIs ---------------- */

export async function listQuestions(
  query?: QuestionListQuery
): Promise<QuestionListResponse> {
  const url = buildApiUrl("/api/questions");
  if (query?.category?.trim()) {
    url.searchParams.set("category", query.category.trim());
  }
  if (query?.company?.trim()) {
    url.searchParams.set("company", query.company.trim());
  }
  if (query?.has_note_answer === 0 || query?.has_note_answer === 1) {
    url.searchParams.set("has_note_answer", String(query.has_note_answer));
  }
  if (query?.q?.trim()) {
    url.searchParams.set("q", query.q.trim());
  }
  if (typeof query?.limit === "number") {
    url.searchParams.set("limit", String(query.limit));
  }
  if (typeof query?.offset === "number") {
    url.searchParams.set("offset", String(query.offset));
  }
  return requestJson<QuestionListResponse>(url);
}

export async function createQuestion(
  payload: QuestionCreatePayload
): Promise<QuestionMutationResponse> {
  return requestJson<QuestionMutationResponse>(apiUrl("/api/questions"), {
    method: "POST",
    headers: {
      "Content-Type": "application/json"
    },
    body: JSON.stringify(payload)
  });
}

export async function updateQuestion(
  questionCode: string,
  payload: QuestionUpdatePayload
): Promise<QuestionMutationResponse> {
  return requestJson<QuestionMutationResponse>(
    apiUrl(`/api/questions/${encodeURIComponent(questionCode)}`),
    {
      method: "PATCH",
      headers: {
        "Content-Type": "application/json"
      },
      body: JSON.stringify(payload)
    }
  );
}

export async function deleteQuestion(
  questionCode: string
): Promise<QuestionDeleteResponse> {
  return requestJson<QuestionDeleteResponse>(
    apiUrl(`/api/questions/${encodeURIComponent(questionCode)}`),
    {
      method: "DELETE"
    }
  );
}

export async function importQuestionsText(
  format: "csv" | "markdown",
  content: string
): Promise<QuestionImportResponse> {
  return requestJson<QuestionImportResponse>(apiUrl("/api/questions/import"), {
    method: "POST",
    headers: {
      "Content-Type": "application/json"
    },
    body: JSON.stringify({ format, content })
  });
}

export async function importQuestionsFile(file: File): Promise<QuestionImportResponse> {
  const formData = new FormData();
  formData.append("file", file);
  return requestJson<QuestionImportResponse>(apiUrl("/api/questions/import"), {
    method: "POST",
    body: formData
  });
}
