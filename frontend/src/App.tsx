import {
  ApiOutlined,
  BranchesOutlined,
  CloseCircleOutlined,
  CloseOutlined,
  CloudServerOutlined,
  DatabaseOutlined,
  FileSearchOutlined,
  HistoryOutlined,
  MenuFoldOutlined,
  MenuOutlined,
  MenuUnfoldOutlined,
  PlusOutlined,
  ReloadOutlined,
  ToolOutlined,
  UpOutlined
} from "@ant-design/icons";
import { Alert, App as AntApp, Button, Tooltip } from "antd";
import { useEffect, useRef, useState } from "react";
import { ChatComposer } from "./components/ChatComposer";
import { ConversationThread } from "./components/ConversationThread";
import { KnowledgeManagerDrawer } from "./components/KnowledgeManagerDrawer";
import { isApiError } from "./lib/api";
import { API_BASE_URL, WS_BASE_URL } from "./lib/config";
import { useDeepAgentSession } from "./hooks/useDeepAgentSession";
import type { ConnectionState, TaskStatus, UploadedItem } from "./types";

function connectionLabel(state: ConnectionState): string {
  const labels: Record<ConnectionState, string> = {
    connecting: "连接中",
    connected: "已连接",
    reconnecting: "重连中",
    closed: "已关闭"
  };
  return labels[state];
}

function getThreadStatusMeta(status: TaskStatus): { label: string; tone: string } {
  if (status === "running") {
    return { label: "研搜中", tone: "live" };
  }
  if (status === "pending") {
    return { label: "排队中", tone: "live" };
  }
  if (status === "cancelling") {
    return { label: "取消中", tone: "warn" };
  }
  if (status === "cancelled") {
    return { label: "已取消", tone: "warn" };
  }
  if (status === "failed") {
    return { label: "失败", tone: "error" };
  }
  if (status === "success") {
    return { label: "已完成", tone: "success" };
  }
  return { label: status || "未知", tone: "muted" };
}

function formatThreadTime(value: string): string {
  if (!value) {
    return "";
  }
  const normalized = /[zZ]$|[+-]\d{2}:?\d{2}$/.test(value) ? value : `${value}Z`;
  const date = new Date(normalized);
  if (Number.isNaN(date.getTime())) {
    return "";
  }

  const now = new Date();
  const sameDay =
    date.getFullYear() === now.getFullYear() &&
    date.getMonth() === now.getMonth() &&
    date.getDate() === now.getDate();

  if (sameDay) {
    return date.toLocaleTimeString("zh-CN", {
      hour12: false,
      hour: "2-digit",
      minute: "2-digit"
    });
  }

  return `${String(date.getMonth() + 1).padStart(2, "0")}-${String(
    date.getDate()
  ).padStart(2, "0")} ${String(date.getHours()).padStart(2, "0")}:${String(
    date.getMinutes()
  ).padStart(2, "0")}`;
}

export default function App() {
  const { message } = AntApp.useApp();
  const [query, setQuery] = useState("");
  const [stagedItems, setStagedItems] = useState<UploadedItem[]>([]);
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [telemetryOpen, setTelemetryOpen] = useState(false);
  const [kbDrawerOpen, setKbDrawerOpen] = useState(false);
  const [kbRefreshSignal, setKbRefreshSignal] = useState(0);
  const telemetryRef = useRef<HTMLDivElement | null>(null);
  const streamRef = useRef<HTMLElement | null>(null);
  const session = useDeepAgentSession();

  useEffect(() => {
    if (!telemetryOpen) {
      return;
    }
    function handleOutsideClick(event: MouseEvent) {
      if (telemetryRef.current && !telemetryRef.current.contains(event.target as Node)) {
        setTelemetryOpen(false);
      }
    }
    function handleKeyDown(event: KeyboardEvent) {
      if (event.key === "Escape") {
        setTelemetryOpen(false);
      }
    }
    document.addEventListener("mousedown", handleOutsideClick);
    document.addEventListener("keydown", handleKeyDown);
    return () => {
      document.removeEventListener("mousedown", handleOutsideClick);
      document.removeEventListener("keydown", handleKeyDown);
    };
  }, [telemetryOpen]);

  const latestTurn =
    session.turns.length > 0 ? session.turns[session.turns.length - 1] : null;
  const activeThread = session.threads.find(
    (item) => item.thread_id === session.threadId
  );
  const topbarTitle =
    activeThread?.title?.trim() ||
    (session.turns.length > 0 ? session.turns[0].content.slice(0, 36) : "知识研搜对话");

  const scrollTriggerKey = `${session.threadId}:${session.turns.length}:${
    latestTurn?.events.length ?? 0
  }:${latestTurn?.result.length ?? 0}:${latestTurn?.status ?? ""}`;

  useEffect(() => {
    const streamNode = streamRef.current;
    if (!streamNode) {
      return;
    }

    window.requestAnimationFrame(() => {
      streamNode.scrollTo({
        top: streamNode.scrollHeight,
        behavior: "smooth"
      });
    });
  }, [scrollTriggerKey]);

  async function handleSubmit() {
    const cleanQuery = query.trim();
    if (!cleanQuery) {
      message.warning("请输入研搜主题或问题");
      return;
    }

    setQuery("");

    try {
      await session.submitTask(cleanQuery);
      message.success("研搜任务已启动");
    } catch (error) {
      if (isApiError(error, 409)) {
        setQuery(cleanQuery);
        message.warning(
          error.message || "当前会话已有进行中的任务，请等待完成或先取消"
        );
        return;
      }
      message.error(error instanceof Error ? error.message : "任务启动失败");
    }
  }

  async function handleCancel() {
    try {
      const response = await session.cancelCurrentTask();
      message.info(
        response.status === "cancelling"
          ? "取消请求已发送，正在等待当前调用结束"
          : "任务已取消"
      );
    } catch (error) {
      message.error(error instanceof Error ? error.message : "取消任务失败");
    }
  }

  async function handleUpload(items: UploadedItem[]) {
    try {
      const response = await session.uploadFiles(items);
      setStagedItems([]);
      message.success(`已附着 ${response.files.length} 个文档`);
    } catch (error) {
      message.error(error instanceof Error ? error.message : "上传失败");
    }
  }

  function handleNewSession() {
    session.resetSession();
    setQuery("");
    setStagedItems([]);
    setMobileSidebarOpen(false);
  }

  function handleSelectThread(nextThreadId: string) {
    session.selectThread(nextThreadId);
    setStagedItems([]);
    setMobileSidebarOpen(false);
  }

  const online = session.connectionState === "connected";

  const telemetryPopoverContent = (
    <div className="telemetry-popover">
      <div className="telemetry-section">
        <div className="telemetry-row">
          <span className="telemetry-key">THREAD</span>
          <code className="telemetry-thread-id" title={session.threadId}>
            {session.threadId.slice(0, 12)}
          </code>
        </div>
      </div>

      <div className="telemetry-section">
        <span className="telemetry-key">RUNTIME</span>
        <div className="telemetry-grid">
          <div className={`telemetry-cell ${online ? "telemetry-cell--ok" : "telemetry-cell--warn"}`}>
            <ApiOutlined aria-hidden />
            <span>WS</span>
            <strong>{connectionLabel(session.connectionState)}</strong>
          </div>
          <div className="telemetry-cell">
            <BranchesOutlined aria-hidden />
            <span>调度</span>
            <strong>{session.stats.assistantEvents}</strong>
          </div>
          <div className="telemetry-cell">
            <ToolOutlined aria-hidden />
            <span>工具</span>
            <strong>{session.stats.toolEvents}</strong>
          </div>
          <div
            className={`telemetry-cell ${
              session.stats.errorEvents > 0 ? "telemetry-cell--error" : ""
            }`}
          >
            <CloseCircleOutlined aria-hidden />
            <span>异常</span>
            <strong>{session.stats.errorEvents}</strong>
          </div>
        </div>
      </div>

      <div className="telemetry-section">
        <span className="telemetry-key">RESEARCH ENGINES</span>
        <ul className="telemetry-engine-list">
          <li>
            <FileSearchOutlined aria-hidden />
            <span>本地知识库检索</span>
          </li>
          <li>
            <CloudServerOutlined aria-hidden />
            <span>全网前沿搜索</span>
          </li>
          <li>
            <DatabaseOutlined aria-hidden />
            <span>结构化记录查询</span>
          </li>
        </ul>
      </div>

      <div className="telemetry-section telemetry-endpoints">
        <span className="telemetry-key">ENDPOINTS</span>
        <code>{API_BASE_URL}</code>
        <code>{WS_BASE_URL}</code>
      </div>
    </div>
  );

  return (
    <div
      className={`chat-app-shell min-h-dvh ${
        sidebarCollapsed ? "chat-app-shell--collapsed" : ""
      }`}
    >
      {mobileSidebarOpen ? (
        <div
          aria-hidden="true"
          className="sidebar-backdrop"
          onClick={() => setMobileSidebarOpen(false)}
        />
      ) : null}

      <aside
        className={`chat-sidebar ${mobileSidebarOpen ? "chat-sidebar--open" : ""}`}
        aria-label="知识库会话导航"
      >
        <div className="sidebar-header-row">
          <div className="sidebar-brand">
            <span className="panel-kicker">KNOWLEDGE STUDIO</span>
            <h1>知识研搜台</h1>
            <p>个人知识库与多源研搜工作台</p>
          </div>
          <Tooltip title="收起侧边栏">
            <Button
              aria-label="收起侧边栏"
              className="desktop-sidebar-toggle"
              icon={<MenuFoldOutlined />}
              onClick={() => setSidebarCollapsed(true)}
              size="small"
              type="text"
            />
          </Tooltip>
          <Button
            aria-label="关闭侧边栏"
            className="mobile-sidebar-close"
            icon={<CloseOutlined />}
            onClick={() => setMobileSidebarOpen(false)}
            shape="circle"
            size="small"
          />
        </div>

        <div className="sidebar-primary-actions">
          <Button
            className="new-chat-button"
            block
            icon={<PlusOutlined />}
            onClick={handleNewSession}
            type="primary"
          >
            新建研搜
          </Button>
          <Button
            className="kb-entry-button"
            block
            icon={<DatabaseOutlined />}
            onClick={() => {
              setKbDrawerOpen(true);
              setMobileSidebarOpen(false);
            }}
          >
            知识库与题库
          </Button>
        </div>

        <section className="sidebar-history" aria-label="历史研搜">
          <div className="sidebar-history-header">
            <span className="sidebar-label sidebar-label--inline">
              <HistoryOutlined aria-hidden />
              历史研搜
              {session.threads.length > 0 ? (
                <em className="history-count">{session.threads.length}</em>
              ) : null}
            </span>
            <Tooltip title="刷新历史会话">
              <Button
                aria-label="刷新历史会话"
                className="history-refresh-button"
                icon={<ReloadOutlined spin={session.isLoadingThreads} />}
                onClick={() => void session.refreshThreads()}
                size="small"
                type="text"
              />
            </Tooltip>
          </div>

          <div className="history-thread-list" role="list">
            {session.threads.length === 0 ? (
              <div className="history-empty">
                {session.isLoadingThreads ? "加载历史会话..." : "暂无历史研搜"}
              </div>
            ) : (
              session.threads.map((thread) => {
                const isActive = thread.thread_id === session.threadId;
                const statusMeta = getThreadStatusMeta(thread.latest_status);
                const titleText = thread.title?.trim() || "未命名研搜";

                return (
                  <button
                    aria-current={isActive ? "true" : undefined}
                    className={`history-thread-item ${
                      isActive ? "history-thread-item--active" : ""
                    }`}
                    key={thread.thread_id}
                    onClick={() => handleSelectThread(thread.thread_id)}
                    role="listitem"
                    title={titleText}
                    type="button"
                  >
                    <span className="history-thread-title">{titleText}</span>
                    <span className="history-thread-meta">
                      <span className="history-thread-turns">
                        {thread.turn_count} 轮
                      </span>
                      <span
                        className={`status-dot-label status-dot-label--${statusMeta.tone}`}
                      >
                        <i className="status-dot" aria-hidden="true" />
                        {statusMeta.label}
                      </span>
                      <time>{formatThreadTime(thread.updated_at)}</time>
                    </span>
                  </button>
                );
              })
            )}
          </div>
        </section>

        <div className="sidebar-footer" ref={telemetryRef}>
          {telemetryOpen ? (
            <div
              className="telemetry-popover-panel"
              role="dialog"
              aria-label="系统运行详情"
            >
              {telemetryPopoverContent}
            </div>
          ) : null}
          <button
            aria-expanded={telemetryOpen}
            className={`telemetry-dock-trigger ${
              telemetryOpen ? "telemetry-dock-trigger--open" : ""
            }`}
            onClick={() => setTelemetryOpen((prev) => !prev)}
            type="button"
          >
            <span className="telemetry-dock-status">
              <i
                className={`status-dot ${
                  online ? "status-dot--success" : "status-dot--warn"
                }`}
                aria-hidden="true"
              />
              <span>WS {connectionLabel(session.connectionState)}</span>
              <span className="telemetry-dock-sep">·</span>
              <span>3 引擎</span>
            </span>
            <UpOutlined className="telemetry-dock-chevron" aria-hidden />
          </button>
        </div>
      </aside>

      <main className="chat-main">
        <header className="chat-topbar">
          <div className="chat-topbar-inner">
            <div className="chat-topbar-left">
              <Button
                aria-label="打开历史研搜侧边栏"
                className="mobile-menu-button"
                icon={<MenuOutlined />}
                onClick={() => setMobileSidebarOpen(true)}
                type="text"
              />
              {sidebarCollapsed ? (
                <Tooltip title="展开侧边栏">
                  <Button
                    aria-label="展开侧边栏"
                    className="desktop-sidebar-expand"
                    icon={<MenuUnfoldOutlined />}
                    onClick={() => setSidebarCollapsed(false)}
                    type="text"
                  />
                </Tooltip>
              ) : null}
              <h2 className="topbar-title" title={topbarTitle}>
                {topbarTitle}
              </h2>
            </div>

            <div className="chat-topbar-right">
              <Button
                className="topbar-kb-button"
                icon={<DatabaseOutlined />}
                onClick={() => setKbDrawerOpen(true)}
                size="small"
              >
                知识库与题库
              </Button>
              <div
                className={`run-indicator ${
                  session.isCancelling
                    ? "run-indicator--warn"
                    : session.isRunning
                      ? "run-indicator--live"
                      : ""
                }`}
              >
                <i className="status-dot" aria-hidden="true" />
                <span>
                  {session.isCancelling
                    ? "取消中"
                    : session.isRunning
                      ? "研搜中"
                      : "待命"}
                </span>
              </div>
            </div>
          </div>
        </header>

        <section className="chat-stream-panel" ref={streamRef}>
          <div className="chat-stream-inner">
            {session.lastError ? (
              <Alert
                className="chat-alert"
                closable
                message={session.lastError}
                onClose={session.clearError}
                showIcon
                type="error"
              />
            ) : null}

            <ConversationThread
              isLoading={session.isLoadingThread}
              onKnowledgeSaved={() => setKbRefreshSignal((prev) => prev + 1)}
              onUseExample={setQuery}
              turns={session.turns}
            />
          </div>
        </section>

        <div className="chat-composer-dock">
          <ChatComposer
            isCancelling={session.isCancelling}
            isRunning={session.isRunning}
            isUploading={session.isUploading}
            onCancel={handleCancel}
            onNewSession={handleNewSession}
            onQueryChange={setQuery}
            onStagedItemsChange={setStagedItems}
            onSubmit={handleSubmit}
            onUpload={handleUpload}
            query={query}
            stagedItems={stagedItems}
            uploadedItems={session.uploadedItems}
          />
        </div>
      </main>

      <KnowledgeManagerDrawer
        onClose={() => setKbDrawerOpen(false)}
        open={kbDrawerOpen}
        refreshSignal={kbRefreshSignal}
      />
    </div>
  );
}
