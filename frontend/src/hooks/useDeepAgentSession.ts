import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  cancelTask,
  getThreadDetail,
  isApiError,
  listSessionFiles,
  listThreads,
  startTask,
  uploadSessionFiles
} from "../lib/api";
import { WS_BASE_URL } from "../lib/config";
import { createThreadId, getStoredThreadId, storeThreadId } from "../lib/thread";
import type {
  ChatTurn,
  ConnectionState,
  MonitorMessage,
  OutputFile,
  SocketMessage,
  TaskMetric,
  TaskStatus,
  ThreadSummary,
  ThreadTurnResponse,
  UploadedItem
} from "../types";

const MAX_EVENTS = 200;
const ACTIVE_STATUSES = new Set<string>(["pending", "running", "cancelling"]);
const TERMINAL_STATUSES = new Set<string>(["success", "failed", "cancelled"]);

function extractString(data: Record<string, unknown> | undefined, key: string): string | null {
  if (!data) {
    return null;
  }
  const value = data[key];
  return typeof value === "string" && value.length > 0 ? value : null;
}

function isStatusRunning(status?: TaskStatus | null): boolean {
  return Boolean(status && ACTIVE_STATUSES.has(status));
}

function isStatusTerminal(status?: TaskStatus | null): boolean {
  return Boolean(status && TERMINAL_STATUSES.has(status));
}

function createLocalTurnId(): string {
  if (typeof crypto !== "undefined" && crypto.randomUUID) {
    return crypto.randomUUID();
  }
  return `turn-${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

function normalizeTimestampKey(value: string): string {
  if (!value) {
    return "";
  }
  const normalized = /[zZ]$|[+-]\d{2}:?\d{2}$/.test(value) ? value : `${value}Z`;
  const parsed = Date.parse(normalized);
  return Number.isNaN(parsed) ? value : String(parsed);
}

function eventFingerprint(event: MonitorMessage, fallbackTaskId?: string): string {
  let dataKey = "";
  try {
    dataKey = JSON.stringify(event.data ?? {});
  } catch {
    dataKey = "";
  }
  return [
    event.task_id ?? fallbackTaskId ?? "",
    event.event,
    normalizeTimestampKey(event.timestamp),
    event.message,
    dataKey
  ].join("|");
}

function mergeEvents(
  primary: MonitorMessage[],
  secondary: MonitorMessage[],
  fallbackTaskId?: string
): MonitorMessage[] {
  const seen = new Set<string>();
  const merged: MonitorMessage[] = [];

  for (const item of primary) {
    const key = eventFingerprint(item, fallbackTaskId);
    if (!seen.has(key)) {
      seen.add(key);
      merged.push(item);
    }
  }

  for (const item of secondary) {
    const key = eventFingerprint(item, fallbackTaskId);
    if (!seen.has(key)) {
      seen.add(key);
      merged.push(item);
    }
  }

  return merged.slice(-MAX_EVENTS);
}

function extractSessionPathFromEvents(events: MonitorMessage[]): string | undefined {
  for (let index = events.length - 1; index >= 0; index -= 1) {
    const item = events[index];
    if (item.event === "session_created") {
      const path = extractString(item.data, "path");
      if (path) {
        return path;
      }
    }
    if (item.event === "file_generated") {
      const dir =
        extractString(item.data, "output_dir") || extractString(item.data, "session_path");
      if (dir) {
        return dir;
      }
    }
  }
  return undefined;
}

function extractResultFromEvents(events: MonitorMessage[]): string {
  for (let index = events.length - 1; index >= 0; index -= 1) {
    const item = events[index];
    if (item.event === "task_result") {
      return extractString(item.data, "result") || item.message || "";
    }
    if (item.event === "task_cancelled") {
      return item.message || "任务已取消";
    }
  }
  return "";
}

function extractErrorFromEvents(events: MonitorMessage[]): string | undefined {
  for (let index = events.length - 1; index >= 0; index -= 1) {
    const item = events[index];
    if (item.event === "error" && item.message) {
      return item.message;
    }
  }
  return undefined;
}

function findTargetTurnIndex(turns: ChatTurn[], taskId?: string | null): number {
  if (turns.length === 0) {
    return -1;
  }
  if (taskId) {
    const exactIndex = turns.findIndex(
      (turn) => turn.taskId === taskId || turn.id === taskId
    );
    if (exactIndex !== -1) {
      return exactIndex;
    }
    const pendingOptimisticIndex = turns.findIndex(
      (turn) => !turn.taskId && turn.isRunning
    );
    if (pendingOptimisticIndex !== -1) {
      return pendingOptimisticIndex;
    }
  }
  for (let index = turns.length - 1; index >= 0; index -= 1) {
    if (turns[index].isRunning) {
      return index;
    }
  }
  return turns.length - 1;
}

function mapServerTurn(
  item: ThreadTurnResponse,
  existing?: ChatTurn,
  preserveTerminal = false
): ChatTurn {
  const { task, events } = item;
  const normalizedServerEvents: MonitorMessage[] = (events || []).map((event) => ({
    ...event,
    task_id: event.task_id ?? task.task_id
  }));

  const mergedEvents = existing
    ? mergeEvents(normalizedServerEvents, existing.events, task.task_id)
    : mergeEvents(normalizedServerEvents, [], task.task_id);

  // A task_id never transitions from a terminal state back to active; ignore stale polls.
  const keepExistingTerminal =
    preserveTerminal &&
    Boolean(existing && isStatusTerminal(existing.status) && isStatusRunning(task.status));

  const nextStatus: TaskStatus = keepExistingTerminal
    ? existing!.status!
    : task.status;
  const nextIsRunning = isStatusRunning(nextStatus);

  const sessionPath =
    task.output_dir ||
    extractSessionPathFromEvents(mergedEvents) ||
    existing?.sessionPath;

  const result = keepExistingTerminal
    ? existing?.result || task.result || extractResultFromEvents(mergedEvents) || ""
    : task.result ||
      extractResultFromEvents(mergedEvents) ||
      (nextStatus === "cancelled" ? "任务已取消" : "") ||
      existing?.result ||
      "";

  const errorMessage = keepExistingTerminal
    ? existing?.errorMessage || task.error_message || undefined
    : task.error_message ||
      (nextStatus === "failed" ? extractErrorFromEvents(mergedEvents) : undefined) ||
      (nextStatus === "failed" ? existing?.errorMessage : undefined);

  return {
    id: existing?.id ?? task.task_id,
    taskId: task.task_id,
    content: task.query,
    events: mergedEvents,
    files: existing?.files ?? [],
    isRunning: nextIsRunning,
    status: nextStatus,
    sessionPath,
    result,
    errorMessage,
    metrics: task.metrics ?? existing?.metrics ?? null,
    timestamp: task.created_at
  };
}

interface LoadThreadOptions {
  silent?: boolean;
  refreshAllFiles?: boolean;
}

export function useDeepAgentSession() {
  const socketRef = useRef<WebSocket | null>(null);
  const reconnectTimerRef = useRef<number | undefined>(undefined);
  const heartbeatTimerRef = useRef<number | undefined>(undefined);
  const uploadedNameSetRef = useRef<Set<string>>(new Set());
  const sessionPathByTaskRef = useRef<Map<string, string>>(new Map());
  const threadLoadSeqRef = useRef(0);
  const hasConnectedOnceRef = useRef(false);

  const [threadId, setThreadId] = useState(getStoredThreadId);
  const [turns, setTurns] = useState<ChatTurn[]>([]);
  const [threads, setThreads] = useState<ThreadSummary[]>([]);
  const [isLoadingThreads, setIsLoadingThreads] = useState(false);
  const [isLoadingThread, setIsLoadingThread] = useState(false);
  const [connectionState, setConnectionState] = useState<ConnectionState>("connecting");
  const [lastError, setLastError] = useState("");
  const [isCancellingRequest, setIsCancellingRequest] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [uploadedItems, setUploadedItems] = useState<UploadedItem[]>([]);

  const activeThreadIdRef = useRef(threadId);
  activeThreadIdRef.current = threadId;

  const turnsRef = useRef<ChatTurn[]>(turns);
  turnsRef.current = turns;

  const activeTurn = useMemo(() => {
    for (let index = turns.length - 1; index >= 0; index -= 1) {
      const turn = turns[index];
      if (turn.isRunning || isStatusRunning(turn.status)) {
        return turn;
      }
    }
    return null;
  }, [turns]);

  const activeTaskId = activeTurn?.taskId ?? null;
  const isRunning = Boolean(activeTurn);
  const isCancelling = isCancellingRequest || activeTurn?.status === "cancelling";

  const clearError = useCallback(() => {
    setLastError("");
  }, []);

  const refreshThreads = useCallback(async () => {
    setIsLoadingThreads(true);
    try {
      const response = await listThreads();
      setThreads(Array.isArray(response.threads) ? response.threads : []);
    } catch {
      // Keep existing sidebar threads if refresh fails transiently.
    } finally {
      setIsLoadingThreads(false);
    }
  }, []);

  const fetchFilesForTurn = useCallback(
    async (targetThreadId: string, turnKey: string, path: string) => {
      if (!path) {
        return;
      }
      try {
        const response = await listSessionFiles(path);
        if (response.error || activeThreadIdRef.current !== targetThreadId) {
          return;
        }
        const nextFiles: OutputFile[] = response.files || [];
        setTurns((previous) =>
          previous.map((turn) =>
            turn.taskId === turnKey || turn.id === turnKey
              ? { ...turn, files: nextFiles, sessionPath: turn.sessionPath || path }
              : turn
          )
        );
      } catch {
        // Ignore missing/unavailable output directory for individual turns.
      }
    },
    []
  );

  const loadThread = useCallback(
    async (targetThreadId: string, options: LoadThreadOptions = {}) => {
      const { silent = false, refreshAllFiles = !silent } = options;
      const requestSeq = ++threadLoadSeqRef.current;

      if (!silent) {
        setIsLoadingThread(true);
      }

      try {
        const detail = await getThreadDetail(targetThreadId);
        if (
          activeThreadIdRef.current !== targetThreadId ||
          requestSeq !== threadLoadSeqRef.current
        ) {
          return;
        }

        const previousTurns = turnsRef.current;
        const previousByTaskId = new Map<string, ChatTurn>();
        previousTurns.forEach((turn) => {
          if (turn.taskId) {
            previousByTaskId.set(turn.taskId, turn);
          }
          previousByTaskId.set(turn.id, turn);
        });

        let sawTransitionToTerminal = false;

        const mappedTurns = detail.turns.map((serverTurn) => {
          const existing = previousByTaskId.get(serverTurn.task.task_id);
          const mapped = mapServerTurn(serverTurn, existing, silent);

          if (existing?.isRunning && !mapped.isRunning) {
            sawTransitionToTerminal = true;
          }
          if (mapped.sessionPath && mapped.taskId) {
            sessionPathByTaskRef.current.set(mapped.taskId, mapped.sessionPath);
          }
          return mapped;
        });

        // Keep any in-flight optimistic turn not yet persisted in the server snapshot.
        const serverTaskIds = new Set(detail.turns.map((item) => item.task.task_id));
        const optimisticTurns = previousTurns.filter(
          (turn) => !turn.taskId && turn.isRunning && !serverTaskIds.has(turn.id)
        );
        const nextTurns = [...mappedTurns, ...optimisticTurns];

        setTurns(nextTurns);

        const stillCancelling = nextTurns.some((turn) => turn.status === "cancelling");
        if (!stillCancelling) {
          setIsCancellingRequest(false);
        }

        if (sawTransitionToTerminal) {
          void refreshThreads();
        }

        const fileTargets = nextTurns.filter((turn) => {
          if (!turn.sessionPath) {
            return false;
          }
          if (refreshAllFiles) {
            return true;
          }
          const existing = turn.taskId ? previousByTaskId.get(turn.taskId) : undefined;
          const justFinished = Boolean(existing?.isRunning && !turn.isRunning);
          return turn.isRunning || justFinished || turn.files.length === 0;
        });

        if (fileTargets.length > 0) {
          await Promise.allSettled(
            fileTargets.map((turn) =>
              fetchFilesForTurn(
                targetThreadId,
                turn.taskId || turn.id,
                turn.sessionPath!
              )
            )
          );
        }
      } catch (error: unknown) {
        if (
          activeThreadIdRef.current !== targetThreadId ||
          requestSeq !== threadLoadSeqRef.current
        ) {
          return;
        }
        // New local threads not persisted yet return 404: treat as empty conversation silently.
        if (isApiError(error, 404)) {
          if (!silent) {
            setTurns([]);
          }
          return;
        }
        if (!silent) {
          setLastError(error instanceof Error ? error.message : "加载会话历史失败");
        }
      } finally {
        if (!silent && requestSeq === threadLoadSeqRef.current) {
          setIsLoadingThread(false);
        }
      }
    },
    [fetchFilesForTurn, refreshThreads]
  );

  const applyMonitorMessage = useCallback(
    (payload: MonitorMessage) => {
      const currentThreadId = activeThreadIdRef.current;
      const currentTurns = turnsRef.current;
      const incomingTaskId = payload.task_id ?? undefined;

      if (currentTurns.length === 0) {
        // Another client may have started a task on this thread; hydrate from backend.
        void loadThread(currentThreadId, { silent: true, refreshAllFiles: true });
        void refreshThreads();
        return;
      }

      const targetIndex = findTargetTurnIndex(currentTurns, incomingTaskId);
      const targetTurn = targetIndex >= 0 ? currentTurns[targetIndex] : null;
      const targetTurnKey = incomingTaskId || targetTurn?.taskId || targetTurn?.id || "";

      const pathFromEvent =
        payload.event === "session_created"
          ? extractString(payload.data, "path")
          : payload.event === "file_generated"
            ? extractString(payload.data, "output_dir") ||
              extractString(payload.data, "session_path")
            : null;

      if (pathFromEvent && targetTurnKey) {
        sessionPathByTaskRef.current.set(targetTurnKey, pathFromEvent);
      }

      const resolvedSessionPath =
        pathFromEvent ||
        (targetTurnKey ? sessionPathByTaskRef.current.get(targetTurnKey) : undefined) ||
        targetTurn?.sessionPath;

      setTurns((previous) => {
        const index = findTargetTurnIndex(previous, incomingTaskId);
        if (index < 0) {
          return previous;
        }

        const current = previous[index];
        const nextTaskId = current.taskId || incomingTaskId;

        // 纯流式增量分片：直接更新 turn.result，不写入思考过程 events 时间线
        if (payload.event === "answer_delta") {
          const delta = extractString(payload.data, "delta");
          if (!delta) {
            return previous;
          }
          const updatedTurn: ChatTurn = {
            ...current,
            taskId: nextTaskId,
            isRunning: true,
            status: current.status === "cancelling" ? "cancelling" : "running",
            result: `${current.result || ""}${delta}`
          };
          return [
            ...previous.slice(0, index),
            updatedTurn,
            ...previous.slice(index + 1)
          ];
        }

        if (payload.event === "answer_reset") {
          if (!current.result) {
            return previous;
          }
          const updatedTurn: ChatTurn = {
            ...current,
            taskId: nextTaskId,
            result: ""
          };
          return [
            ...previous.slice(0, index),
            updatedTurn,
            ...previous.slice(index + 1)
          ];
        }

        const normalizedEvent: MonitorMessage = {
          ...payload,
          task_id: incomingTaskId ?? current.taskId ?? null
        };
        const nextEvents = mergeEvents(current.events, [normalizedEvent], nextTaskId);

        let nextIsRunning = current.isRunning;
        let nextStatus: TaskStatus | undefined = current.status;
        let nextSessionPath = current.sessionPath;
        let nextResult = current.result;
        let nextErrorMessage = current.errorMessage;
        let nextMetrics = current.metrics ?? null;

        if (payload.event === "task_started") {
          nextIsRunning = true;
          nextStatus = current.status === "cancelling" ? "cancelling" : "running";
          nextErrorMessage = undefined;
        } else if (payload.event === "session_created") {
          if (pathFromEvent) {
            nextSessionPath = pathFromEvent;
          }
          nextIsRunning = true;
          nextStatus = current.status === "cancelling" ? "cancelling" : "running";
        } else if (payload.event === "file_generated") {
          if (pathFromEvent) {
            nextSessionPath = pathFromEvent;
          }
        } else if (
          payload.event === "intent_routed" ||
          payload.event === "plan_generated" ||
          payload.event === "assistant_call" ||
          payload.event === "tool_start" ||
          payload.event === "citation_check"
        ) {
          nextIsRunning = true;
          nextStatus = current.status === "cancelling" ? "cancelling" : "running";
        } else if (payload.event === "task_result") {
          const finalResult = extractString(payload.data, "result");
          nextResult = finalResult || payload.message || current.result;
          if (payload.data && typeof payload.data.metrics === "object" && payload.data.metrics !== null) {
            nextMetrics = payload.data.metrics as TaskMetric;
          }
          nextIsRunning = false;
          nextStatus = "success";
          nextErrorMessage = undefined;
        } else if (payload.event === "task_cancelled") {
          nextResult = current.result || payload.message || "任务已取消";
          if (payload.data && typeof payload.data.metrics === "object" && payload.data.metrics !== null) {
            nextMetrics = payload.data.metrics as TaskMetric;
          }
          nextIsRunning = false;
          nextStatus = "cancelled";
        } else if (payload.event === "error") {
          nextErrorMessage = payload.message || "任务执行失败";
          if (payload.data && typeof payload.data.metrics === "object" && payload.data.metrics !== null) {
            nextMetrics = payload.data.metrics as TaskMetric;
          }
          nextIsRunning = false;
          nextStatus = "failed";
        }

        const updatedTurn: ChatTurn = {
          ...current,
          taskId: nextTaskId,
          events: nextEvents,
          isRunning: nextIsRunning,
          status: nextStatus,
          sessionPath: nextSessionPath,
          result: nextResult,
          errorMessage: nextErrorMessage,
          metrics: nextMetrics
        };

        return [
          ...previous.slice(0, index),
          updatedTurn,
          ...previous.slice(index + 1)
        ];
      });

      if (
        (payload.event === "session_created" ||
          payload.event === "file_generated" ||
          payload.event === "task_result") &&
        resolvedSessionPath &&
        targetTurnKey
      ) {
        void fetchFilesForTurn(currentThreadId, targetTurnKey, resolvedSessionPath);
      }

      if (
        payload.event === "task_result" ||
        payload.event === "task_cancelled" ||
        payload.event === "error"
      ) {
        setIsCancellingRequest(false);
        if (payload.event === "error" && payload.message) {
          setLastError(payload.message);
        }
        void refreshThreads();
      }
    },
    [fetchFilesForTurn, loadThread, refreshThreads]
  );

  const clearSocketTimers = useCallback(() => {
    if (reconnectTimerRef.current) {
      window.clearTimeout(reconnectTimerRef.current);
      reconnectTimerRef.current = undefined;
    }
    if (heartbeatTimerRef.current) {
      window.clearInterval(heartbeatTimerRef.current);
      heartbeatTimerRef.current = undefined;
    }
  }, []);

  const selectThread = useCallback((nextThreadId: string) => {
    if (!nextThreadId || nextThreadId === activeThreadIdRef.current) {
      return;
    }
    storeThreadId(nextThreadId);
    activeThreadIdRef.current = nextThreadId;
    sessionPathByTaskRef.current.clear();
    uploadedNameSetRef.current.clear();
    setThreadId(nextThreadId);
    setTurns([]);
    setLastError("");
    setUploadedItems([]);
    setIsCancellingRequest(false);
  }, []);

  const resetSession = useCallback(() => {
    const nextThreadId = createThreadId();
    storeThreadId(nextThreadId);
    activeThreadIdRef.current = nextThreadId;
    sessionPathByTaskRef.current.clear();
    uploadedNameSetRef.current.clear();
    setThreadId(nextThreadId);
    setTurns([]);
    setLastError("");
    setUploadedItems([]);
    setIsCancellingRequest(false);
    void refreshThreads();
  }, [refreshThreads]);

  // Initial sidebar history load
  useEffect(() => {
    void refreshThreads();
  }, [refreshThreads]);

  // WebSocket lifecycle bound to current threadId
  useEffect(() => {
    let disposed = false;
    hasConnectedOnceRef.current = false;

    function connect() {
      clearSocketTimers();
      const hadSocket = Boolean(socketRef.current);
      socketRef.current?.close();
      setConnectionState(hadSocket ? "reconnecting" : "connecting");

      const socket = new WebSocket(`${WS_BASE_URL}/ws/${encodeURIComponent(threadId)}`);
      socketRef.current = socket;

      socket.onopen = () => {
        if (disposed || socketRef.current !== socket) {
          return;
        }
        const isReconnect = hasConnectedOnceRef.current;
        hasConnectedOnceRef.current = true;
        setConnectionState("connected");
        setLastError((previous) =>
          previous.includes("WebSocket") ? "" : previous
        );

        heartbeatTimerRef.current = window.setInterval(() => {
          if (socket.readyState === WebSocket.OPEN) {
            socket.send("ping");
          }
        }, 25000);

        if (isReconnect) {
          void loadThread(threadId, { silent: true });
          void refreshThreads();
        }
      };

      socket.onmessage = (event) => {
        if (socketRef.current !== socket) {
          return;
        }
        try {
          const payload = JSON.parse(event.data) as SocketMessage;
          if (payload.type === "pong") {
            return;
          }

          if (payload.type !== "monitor_event") {
            return;
          }

          applyMonitorMessage(payload);
        } catch (error) {
          setLastError(error instanceof Error ? error.message : "WebSocket 消息解析失败");
        }
      };

      socket.onerror = () => {
        if (!disposed && socketRef.current === socket) {
          setLastError("WebSocket 连接异常，请确认后端服务已启动");
        }
      };

      socket.onclose = () => {
        if (socketRef.current !== socket) {
          return;
        }
        clearSocketTimers();
        if (disposed) {
          setConnectionState("closed");
          return;
        }
        setConnectionState("reconnecting");
        reconnectTimerRef.current = window.setTimeout(connect, 2000);
      };
    }

    connect();

    return () => {
      disposed = true;
      clearSocketTimers();
      socketRef.current?.close();
    };
  }, [applyMonitorMessage, clearSocketTimers, loadThread, refreshThreads, threadId]);

  // Restore full thread turns & files on page load or thread switch
  useEffect(() => {
    void loadThread(threadId, { silent: false, refreshAllFiles: true });
  }, [loadThread, threadId]);

  // Background polling fallback while running (or disconnected with existing turns)
  useEffect(() => {
    if (!isRunning && (connectionState === "connected" || turns.length === 0)) {
      return;
    }

    const timer = window.setInterval(() => {
      void loadThread(threadId, { silent: true, refreshAllFiles: false });
    }, connectionState === "connected" ? 3000 : 2500);

    return () => window.clearInterval(timer);
  }, [connectionState, isRunning, loadThread, threadId, turns.length]);

  const submitTask = useCallback(
    async (query: string) => {
      const cleanQuery = query.trim();
      if (!cleanQuery) {
        throw new Error("请输入研搜任务");
      }
      if (isRunning) {
        throw new Error("当前会话已有进行中的任务，请等待完成或先取消");
      }

      const currentThreadId = activeThreadIdRef.current;
      const optimisticId = createLocalTurnId();
      const optimisticTurn: ChatTurn = {
        id: optimisticId,
        content: cleanQuery,
        events: [],
        files: [],
        isRunning: true,
        status: "pending",
        result: "",
        timestamp: new Date().toISOString()
      };

      setLastError("");
      setIsCancellingRequest(false);
      setTurns((previous) => [...previous, optimisticTurn]);

      try {
        const response = await startTask(cleanQuery, currentThreadId);
        if (response.thread_id && response.thread_id !== currentThreadId) {
          storeThreadId(response.thread_id);
          activeThreadIdRef.current = response.thread_id;
          setThreadId(response.thread_id);
        }

        setTurns((previous) =>
          previous.map((turn) =>
            turn.id === optimisticId
              ? {
                  ...turn,
                  taskId: response.task_id,
                  status:
                    turn.status && turn.status !== "pending"
                      ? turn.status
                      : response.status || "pending"
                }
              : turn
          )
        );

        void refreshThreads();
        return response;
      } catch (error: unknown) {
        const errorMessage =
          error instanceof Error ? error.message : "任务启动失败";
        setIsCancellingRequest(false);
        setLastError(errorMessage);

        if (isApiError(error, 409)) {
          // Remove rejected optimistic turn and resync with the server's active task.
          setTurns((previous) => previous.filter((turn) => turn.id !== optimisticId));
          void loadThread(currentThreadId, { silent: true });
          void refreshThreads();
        } else {
          setTurns((previous) =>
            previous.map((turn) =>
              turn.id === optimisticId
                ? {
                    ...turn,
                    isRunning: false,
                    status: "failed",
                    errorMessage
                  }
                : turn
            )
          );
        }
        throw error;
      }
    },
    [isRunning, loadThread, refreshThreads]
  );

  const cancelCurrentTask = useCallback(async () => {
    if (!isRunning) {
      throw new Error("当前没有正在执行的任务");
    }
    if (!activeTaskId) {
      throw new Error("任务正在初始化，请稍后再试");
    }

    setIsCancellingRequest(true);
    setLastError("");

    try {
      const response = await cancelTask(activeTaskId);
      const nextStatus = response.status;
      const stillRunning = isStatusRunning(nextStatus);

      setTurns((previous) =>
        previous.map((turn) =>
          turn.taskId === activeTaskId
            ? {
                ...turn,
                status: nextStatus,
                isRunning: stillRunning,
                result:
                  nextStatus === "cancelled"
                    ? turn.result || response.message || "任务已取消"
                    : turn.result
              }
            : turn
        )
      );

      if (!stillRunning) {
        setIsCancellingRequest(false);
      }
      void refreshThreads();
      return response;
    } catch (error: unknown) {
      setIsCancellingRequest(false);
      const message = error instanceof Error ? error.message : "取消任务失败";
      setLastError(message);
      void loadThread(activeThreadIdRef.current, { silent: true });
      throw error;
    }
  }, [activeTaskId, isRunning, loadThread, refreshThreads]);

  const uploadFiles = useCallback(
    async (items: UploadedItem[]) => {
      if (items.length === 0) {
        throw new Error("请选择要上传的文件");
      }

      const nextItems = items.filter((item) => !uploadedNameSetRef.current.has(item.name));

      if (nextItems.length === 0) {
        return {
          status: "uploaded",
          files: Array.from(uploadedNameSetRef.current)
        };
      }

      setIsUploading(true);
      setLastError("");
      try {
        const response = await uploadSessionFiles(
          nextItems.map((item) => item.raw),
          threadId
        );
        setUploadedItems((previous) => {
          const names = new Set(previous.map((item) => item.name));
          const next = [...previous];
          nextItems.forEach((item) => {
            if (!names.has(item.name)) {
              names.add(item.name);
              uploadedNameSetRef.current.add(item.name);
              next.push(item);
            }
          });
          return next;
        });
        return response;
      } finally {
        setIsUploading(false);
      }
    },
    [threadId]
  );

  const stats = useMemo(() => {
    let toolEvents = 0;
    let assistantEvents = 0;
    let errorEvents = 0;

    for (const turn of turns) {
      for (const event of turn.events) {
        if (event.event === "tool_start") {
          toolEvents += 1;
        } else if (event.event === "assistant_call") {
          assistantEvents += 1;
        } else if (event.event === "error") {
          errorEvents += 1;
        }
      }
      if (
        turn.status === "failed" &&
        !turn.events.some((event) => event.event === "error")
      ) {
        errorEvents += 1;
      }
    }

    return {
      toolEvents,
      assistantEvents,
      errorEvents
    };
  }, [turns]);

  return {
    cancelCurrentTask,
    clearError,
    connectionState,
    isCancelling,
    isLoadingThread,
    isLoadingThreads,
    isRunning,
    isUploading,
    lastError,
    refreshThreads,
    resetSession,
    selectThread,
    stats,
    submitTask,
    threadId,
    threads,
    turns,
    uploadFiles,
    uploadedItems
  };
}
