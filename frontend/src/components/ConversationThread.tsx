import {
  ArrowRightOutlined,
  BookOutlined,
  BranchesOutlined,
  CheckCircleOutlined,
  ClockCircleOutlined,
  CloseCircleOutlined,
  CloudServerOutlined,
  CodeOutlined,
  CompassOutlined,
  DatabaseOutlined,
  DownOutlined,
  DownloadOutlined,
  FileMarkdownOutlined,
  FilePdfOutlined,
  FileSearchOutlined,
  FileTextOutlined,
  LoadingOutlined,
  OrderedListOutlined,
  SafetyCertificateOutlined,
  StopOutlined,
  ToolOutlined
} from "@ant-design/icons";
import { App as AntApp, AutoComplete, Button, Form, Input, Modal, Tooltip } from "antd";
import { useEffect, useMemo, useRef, useState } from "react";
import {
  createKnowledgeTextDocument,
  getDownloadUrl,
  listKnowledgeCollections
} from "../lib/api";
import { parseQuestionCodes } from "./KnowledgeManagerDrawer";
import { MarkdownRenderer } from "./MarkdownRenderer";
import type {
  ChatTurn,
  CitationCheckData,
  IntentRoutedData,
  KnowledgeCollection,
  MonitorMessage,
  OutputFile,
  ResearchPlanData,
  ResearchPlanStep,
  TaskMetric,
  TaskStatus
} from "../types";

export type { ChatTurn };

interface ConversationThreadProps {
  isLoading?: boolean;
  onKnowledgeSaved?: () => void;
  onUseExample: (prompt: string) => void;
  turns: ChatTurn[];
}

interface ArchiveFormValues {
  title: string;
  kb_name: string;
  sub_category?: string;
  linked_question_codes?: string;
  content: string;
}

interface ArchiveTarget {
  turnId: string;
  suggestedTitle: string;
  content: string;
}

function extractSuggestedTitle(query: string, markdown: string): string {
  const normalizedQuery = query
    .replace(/\s+/g, " ")
    .replace(/^(请帮我|请你|请|帮我|麻烦|请问|能不能|可以)[，,\s]*/, "")
    .replace(/[？?！!。.;；]+$/, "")
    .trim();

  if (normalizedQuery) {
    return normalizedQuery.length > 44
      ? `${normalizedQuery.slice(0, 44).trim()}`
      : normalizedQuery;
  }

  const headingMatch = markdown.match(/^#{1,3}\s+(.+)$/m);
  if (headingMatch?.[1]) {
    return headingMatch[1].replace(/[*`#]/g, "").trim().slice(0, 48);
  }

  return "AI 研搜沉淀笔记";
}

const TASK_EXAMPLES = [
  {
    tool: "专题综述 · Markdown / PDF",
    title: "三源专题研报",
    prompt:
      "结合我的本地知识库笔记、结构化记录以及最新公开资料，围绕指定技术专题生成一份结构化复盘研报（Markdown），并导出为 PDF。",
    featured: true,
    icon: <FileMarkdownOutlined aria-hidden />
  },
  {
    tool: "本地知识库",
    title: "知识脉络梳理",
    prompt:
      "请使用知识库助手，检索我已整理的本地笔记中关于核心原理、架构演进与工程实践的要点，按主题梳理脉络并标注来源文档与章节。",
    featured: false,
    icon: <FileSearchOutlined aria-hidden />
  },
  {
    tool: "附件文档对比",
    title: "新旧资料比对",
    prompt:
      "请读取我上传的新论文、文章或技术文档，与本地知识库已有笔记进行交叉对比，列出新增观点、差异冲突与待补全的知识盲区。",
    featured: false,
    icon: <FileTextOutlined aria-hidden />
  },
  {
    tool: "全网前沿检索",
    title: "外部动态补全",
    prompt:
      "请使用网络搜索工具，检索目标技术主题近期的主流工程实践与公开进展，提炼 5 条关键结论并附上可溯源的参考链接。",
    featured: false,
    icon: <CloudServerOutlined aria-hidden />
  },
  {
    tool: "结构化知识检索",
    title: "专题缺口排查",
    prompt:
      "请查询结构化知识记录，统计高频关注但尚未沉淀完整笔记的核心主题 Top 10，按优先级生成后续学习与整理清单。",
    featured: false,
    icon: <DatabaseOutlined aria-hidden />
  }
];

function normalizeTimestamp(value: string): string {
  if (/[zZ]$|[+-]\d{2}:?\d{2}$/.test(value)) {
    return value;
  }
  return `${value}Z`;
}

function formatTime(value: string): string {
  const date = new Date(normalizeTimestamp(value));
  if (Number.isNaN(date.getTime())) {
    return "--:--";
  }
  return date.toLocaleTimeString("zh-CN", {
    hour12: false,
    hour: "2-digit",
    minute: "2-digit"
  });
}

function formatBytes(value: number): string {
  if (value < 1024) {
    return `${value} B`;
  }
  if (value < 1024 * 1024) {
    return `${(value / 1024).toFixed(1)} KB`;
  }
  return `${(value / 1024 / 1024).toFixed(1)} MB`;
}

function parseTime(value: string): number | null {
  const time = new Date(normalizeTimestamp(value)).getTime();
  return Number.isNaN(time) ? null : time;
}

function formatDuration(value: number): string {
  const totalSeconds = Math.max(0, Math.floor(value / 1000));
  const hours = Math.floor(totalSeconds / 3600);
  const minutes = Math.floor((totalSeconds % 3600) / 60);
  const seconds = totalSeconds % 60;
  const paddedMinutes = String(minutes).padStart(2, "0");
  const paddedSeconds = String(seconds).padStart(2, "0");

  if (hours > 0) {
    return `${hours}:${paddedMinutes}:${paddedSeconds}`;
  }
  return `${paddedMinutes}:${paddedSeconds}`;
}

function getLastEventTime(
  events: MonitorMessage[],
  eventName?: string
): number | null {
  for (let index = events.length - 1; index >= 0; index -= 1) {
    const event = events[index];
    if (!eventName || event.event === eventName) {
      return parseTime(event.timestamp);
    }
  }
  return null;
}

function getThinkingDuration(
  events: MonitorMessage[],
  fallbackStart: string,
  isRunning: boolean,
  now: number
): string {
  const startedAt =
    (events[0] ? parseTime(events[0].timestamp) : null) ??
    parseTime(fallbackStart) ??
    now;
  const finishedAt =
    getLastEventTime(events, "task_result") ??
    getLastEventTime(events, "task_cancelled") ??
    getLastEventTime(events, "error") ??
    (!isRunning ? getLastEventTime(events) : null) ??
    (!isRunning ? startedAt : now);
  return formatDuration(finishedAt - startedAt);
}

function formatEventLabel(event: string): string {
  const map: Record<string, string> = {
    task_started: "启动研搜",
    session_created: "创建工作区",
    intent_routed: "意图路由",
    plan_generated: "研搜规划",
    assistant_call: "调度子引擎",
    tool_start: "调用工具",
    citation_check: "引文核验",
    file_generated: "生成产物",
    task_result: "完成汇总",
    task_cancelled: "任务取消",
    error: "执行异常"
  };
  return map[event] || event;
}

function EventIcon({ event }: { event: string }) {
  if (event === "intent_routed") {
    return <CompassOutlined aria-hidden />;
  }
  if (event === "plan_generated") {
    return <OrderedListOutlined aria-hidden />;
  }
  if (event === "citation_check") {
    return <SafetyCertificateOutlined aria-hidden />;
  }
  if (event === "task_started" || event === "assistant_call") {
    return <BranchesOutlined aria-hidden />;
  }
  if (event === "tool_start") {
    return <ToolOutlined aria-hidden />;
  }
  if (event === "session_created") {
    return <FileSearchOutlined aria-hidden />;
  }
  if (event === "file_generated") {
    return <FileTextOutlined aria-hidden />;
  }
  if (event === "task_result") {
    return <CheckCircleOutlined aria-hidden />;
  }
  if (event === "task_cancelled") {
    return <StopOutlined aria-hidden />;
  }
  if (event === "error") {
    return <CloseCircleOutlined aria-hidden />;
  }
  return <ClockCircleOutlined aria-hidden />;
}

function formatRouteSourceLabel(source?: string, sourceLabel?: string): string {
  if (typeof sourceLabel === "string" && sourceLabel.trim()) {
    return sourceLabel.trim();
  }
  const map: Record<string, string> = {
    rule_l0: "L0 硬规则",
    semantic_l1: "L1 语义路由",
    llm_l2: "L2 轻量模型",
    fallback: "默认降级"
  };
  return (source && map[source]) || source || "";
}

function getRouteSourceTone(
  source?: string
): "rule_l0" | "semantic_l1" | "llm_l2" | "fallback" {
  if (source === "rule_l0" || source === "semantic_l1" || source === "llm_l2") {
    return source;
  }
  return "fallback";
}

function formatIntentLabel(intent?: string, intentLabel?: string): string {
  if (typeof intentLabel === "string" && intentLabel.trim()) {
    return intentLabel.trim();
  }
  const map: Record<string, string> = {
    direct_chat: "直接对话",
    single_db: "数据库单源检索",
    single_kb: "知识库单源检索",
    single_web: "全网单源检索",
    deep_research: "深度多源研搜"
  };
  return (intent && map[intent]) || intent || "";
}

function formatDeliveryFormatLabel(format?: string): string {
  if (!format) {
    return "";
  }
  const map: Record<string, string> = {
    direct_answer: "直接回答",
    markdown_file: "Markdown 报告",
    pdf_file: "PDF 报告"
  };
  return map[format] || format;
}

function formatConfidencePct(confidence?: number): string | null {
  if (typeof confidence !== "number" || !Number.isFinite(confidence)) {
    return null;
  }
  const pct = confidence <= 1 ? Math.round(confidence * 100) : Math.round(confidence);
  return `${Math.max(0, Math.min(100, pct))}%`;
}

function formatRouteLatency(latencyMs?: number): string | null {
  if (typeof latencyMs !== "number" || !Number.isFinite(latencyMs) || latencyMs < 0) {
    return null;
  }
  if (latencyMs < 1000) {
    return `${Math.round(latencyMs)} ms`;
  }
  return `${(latencyMs / 1000).toFixed(2)} s`;
}

function getTargetAgentTone(agent?: string): "db" | "kb" | "web" | "main" {
  if (!agent) {
    return "main";
  }
  if (agent.includes("数据库")) {
    return "db";
  }
  if (agent.includes("知识库")) {
    return "kb";
  }
  if (agent.includes("网络") || agent.includes("搜索")) {
    return "web";
  }
  return "main";
}

function IntentRouteBadgeBar({ data }: { data: IntentRoutedData }) {
  const sourceText = formatRouteSourceLabel(data.source, data.source_label);
  const sourceTone = getRouteSourceTone(data.source);
  const intentText = formatIntentLabel(data.intent, data.intent_label);
  const isHardRouted = data.hard_routed === true;
  const confidenceText = formatConfidencePct(data.confidence);
  const latencyText = formatRouteLatency(data.latency_ms);
  const targetSubagent =
    typeof data.target_subagent === "string" && data.target_subagent.trim()
      ? data.target_subagent.trim()
      : "";
  const reason = typeof data.reason === "string" ? data.reason.trim() : "";

  if (!sourceText && !intentText && !isHardRouted && !confidenceText && !latencyText && !reason) {
    return null;
  }

  return (
    <div className="intent-route-panel">
      <div className="intent-route-badges">
        {sourceText ? (
          <span
            className={`intent-route-pill intent-route-pill--source intent-route-pill--${sourceTone}`}
          >
            {sourceText}
          </span>
        ) : null}
        {intentText ? (
          <span className="intent-route-pill intent-route-pill--intent">{intentText}</span>
        ) : null}
        {isHardRouted ? (
          <Tooltip title="已通过状态图条件边绕开主智能体直达执行">
            <span className="intent-route-pill intent-route-pill--hard">硬分流直达</span>
          </Tooltip>
        ) : null}
        {targetSubagent ? (
          <span className="intent-route-pill intent-route-pill--subagent">
            {targetSubagent}
          </span>
        ) : null}
        {confidenceText ? (
          <span className="intent-route-pill intent-route-pill--metric">
            置信度 {confidenceText}
          </span>
        ) : null}
        {latencyText ? (
          <span className="intent-route-pill intent-route-pill--metric">
            {latencyText}
          </span>
        ) : null}
      </div>
      {reason ? (
        <div className="intent-route-reason">
          <span className="intent-route-reason-label">依据</span>
          <span>{reason}</span>
        </div>
      ) : null}
    </div>
  );
}

function formatRatioPct(ratio?: number | null): string | null {
  if (typeof ratio !== "number" || !Number.isFinite(ratio)) {
    return null;
  }
  const pct = ratio <= 1 ? Math.round(ratio * 100) : Math.round(ratio);
  return `${Math.max(0, Math.min(100, pct))}%`;
}

function isCitationCheckWarning(data: CitationCheckData): boolean {
  return (
    data.action === "repair" ||
    data.action === "limit_reached" ||
    data.passed === false
  );
}

function CitationCheckBadgeBar({ data }: { data: CitationCheckData }) {
  const attempt =
    typeof data.attempt === "number" && Number.isFinite(data.attempt) && data.attempt > 0
      ? Math.round(data.attempt)
      : null;
  const ledgerCount =
    typeof data.ledger_count === "number" && Number.isFinite(data.ledger_count)
      ? Math.max(0, Math.round(data.ledger_count))
      : null;
  const validIdPct = formatRatioPct(data.valid_evidence_id_ratio);
  const groundedUrlPct = formatRatioPct(data.grounded_url_ratio);
  const validIdWarn =
    typeof data.valid_evidence_id_ratio === "number" &&
    Number.isFinite(data.valid_evidence_id_ratio) &&
    data.valid_evidence_id_ratio < 1;
  const groundedUrlWarn =
    typeof data.grounded_url_ratio === "number" &&
    Number.isFinite(data.grounded_url_ratio) &&
    data.grounded_url_ratio < 1;
  const issues = Array.isArray(data.issues)
    ? data.issues
        .filter((item): item is string => typeof item === "string" && item.trim().length > 0)
        .map((item) => item.trim())
    : [];

  let statusTone: "passed" | "repair" | "limit" | null = null;
  let statusText = "";
  if (data.action === "repair") {
    statusTone = "repair";
    statusText = attempt ? `触发自动纠偏（第 ${attempt} 次）` : "触发自动纠偏";
  } else if (data.action === "limit_reached") {
    statusTone = "limit";
    statusText = attempt ? `达纠偏上限（第 ${attempt} 次）` : "达纠偏上限";
  } else if (data.passed === true || data.action === "passed") {
    statusTone = "passed";
    statusText = "核验通过 · 0 幻觉";
  } else if (data.passed === false) {
    statusTone = "repair";
    statusText = attempt ? `核验异常（第 ${attempt} 次）` : "核验异常";
  }

  if (
    !statusText &&
    ledgerCount === null &&
    !validIdPct &&
    !groundedUrlPct &&
    issues.length === 0
  ) {
    return null;
  }

  const isWarn = isCitationCheckWarning(data);

  return (
    <div
      className={`citation-check-panel ${
        isWarn ? "citation-check-panel--warn" : "citation-check-panel--passed"
      }`}
    >
      <div className="citation-check-badges">
        {statusText && statusTone ? (
          <span
            className={`citation-check-pill citation-check-pill--status citation-check-pill--${statusTone}`}
          >
            {statusText}
          </span>
        ) : null}
        {ledgerCount !== null ? (
          <span className="citation-check-pill citation-check-pill--metric">
            账本证据 {ledgerCount} 条
          </span>
        ) : null}
        {validIdPct ? (
          <span
            className={`citation-check-pill citation-check-pill--metric ${
              validIdWarn ? "citation-check-pill--metric-warn" : ""
            }`}
          >
            有效 [E#] {validIdPct}
          </span>
        ) : null}
        {groundedUrlPct ? (
          <span
            className={`citation-check-pill citation-check-pill--metric ${
              groundedUrlWarn ? "citation-check-pill--metric-warn" : ""
            }`}
          >
            URL 溯源 {groundedUrlPct}
          </span>
        ) : null}
      </div>
      {issues.length > 0 ? (
        <div className="citation-check-issues">
          <span className="citation-check-issues-label">异常</span>
          <ul className="citation-check-issue-list">
            {issues.map((issue, index) => (
              <li key={`${issue}-${index}`}>{issue}</li>
            ))}
          </ul>
        </div>
      ) : null}
    </div>
  );
}

function ResearchPlanCard({ data }: { data: ResearchPlanData }) {
  const goal = typeof data.goal === "string" ? data.goal.trim() : "";
  const deliveryText = formatDeliveryFormatLabel(data.delivery_format);
  const steps: ResearchPlanStep[] = Array.isArray(data.steps)
    ? data.steps.filter((item): item is ResearchPlanStep => Boolean(item && typeof item === "object"))
    : [];
  const parallelHint =
    typeof data.parallel_hint === "string" ? data.parallel_hint.trim() : "";
  const latencyText = formatRouteLatency(data.latency_ms);

  if (!goal && !deliveryText && steps.length === 0 && !parallelHint) {
    return null;
  }

  return (
    <div className="research-plan-card">
      {goal || deliveryText || latencyText ? (
        <div className="research-plan-header">
          {goal ? (
            <div className="research-plan-goal">
              <span className="research-plan-goal-label">目标</span>
              <span>{goal}</span>
            </div>
          ) : null}
          <div className="research-plan-header-tags">
            {deliveryText ? (
              <span className="research-plan-format">{deliveryText}</span>
            ) : null}
            {latencyText ? (
              <span className="research-plan-latency">{latencyText}</span>
            ) : null}
          </div>
        </div>
      ) : null}

      {steps.length > 0 ? (
        <ol className="research-plan-steps">
          {steps.map((step, index) => {
            const stepNo = typeof step.step_id === "number" ? step.step_id : index + 1;
            const agentTone = getTargetAgentTone(step.target_agent);
            return (
              <li className="research-plan-step" key={`${stepNo}-${step.title}-${index}`}>
                <span className="research-plan-step-index">{stepNo}</span>
                <div className="research-plan-step-body">
                  <div className="research-plan-step-head">
                    <strong className="research-plan-step-title">
                      {step.title || `步骤 ${stepNo}`}
                    </strong>
                    <div className="research-plan-step-tags">
                      {step.target_agent ? (
                        <span
                          className={`research-plan-agent research-plan-agent--${agentTone}`}
                        >
                          {step.target_agent}
                        </span>
                      ) : null}
                      {typeof step.parallel_group === "number" ? (
                        <span className="research-plan-group">
                          并行组 {step.parallel_group}
                        </span>
                      ) : null}
                    </div>
                  </div>
                  {step.query_focus ? (
                    <div className="research-plan-step-focus">{step.query_focus}</div>
                  ) : null}
                </div>
              </li>
            );
          })}
        </ol>
      ) : null}

      {parallelHint ? <div className="research-plan-hint">{parallelHint}</div> : null}
    </div>
  );
}

function FileIcon({ name }: { name: string }) {
  if (name.endsWith(".pdf")) {
    return <FilePdfOutlined aria-hidden />;
  }
  if (name.endsWith(".md")) {
    return <FileMarkdownOutlined aria-hidden />;
  }
  return <FileTextOutlined aria-hidden />;
}

function AgentMark() {
  return (
    <span className="agent-mark" aria-hidden="true">
      <svg width="14" height="14" viewBox="0 0 16 16" fill="none">
        <path
          d="M8 1.5L14 5V11L8 14.5L2 11V5L8 1.5Z"
          stroke="currentColor"
          strokeWidth="1.4"
          strokeLinejoin="round"
        />
        <circle cx="8" cy="8" r="2" fill="currentColor" />
      </svg>
    </span>
  );
}

function ThinkingEventItem({ event }: { event: MonitorMessage }) {
  const [showRaw, setShowRaw] = useState(false);
  const hasPayload =
    (event.event === "assistant_call" ||
      event.event === "tool_start" ||
      event.event === "intent_routed" ||
      event.event === "plan_generated" ||
      event.event === "citation_check") &&
    event.data &&
    Object.keys(event.data).length > 0;
  const isCitationWarn =
    event.event === "citation_check" &&
    Boolean(event.data && isCitationCheckWarning(event.data as CitationCheckData));

  return (
    <li
      className={`thinking-event thinking-event--${event.event}${
        isCitationWarn ? " thinking-event--citation_warn" : ""
      }`}
    >
      <span className="thinking-event-icon">
        <EventIcon event={event.event} />
      </span>
      <div className="thinking-event-body">
        <div className="thinking-event-meta">
          <span className="thinking-event-label">{formatEventLabel(event.event)}</span>
          <div className="thinking-event-meta-right">
            {hasPayload ? (
              <button
                className="thinking-payload-toggle"
                onClick={() => setShowRaw((prev) => !prev)}
                type="button"
              >
                <CodeOutlined aria-hidden />
                {showRaw ? "收起参数" : "查看参数"}
              </button>
            ) : null}
            <time dateTime={event.timestamp}>{formatTime(event.timestamp)}</time>
          </div>
        </div>
        <p>{event.message}</p>
        {event.event === "intent_routed" && event.data ? (
          <IntentRouteBadgeBar data={event.data as IntentRoutedData} />
        ) : null}
        {event.event === "plan_generated" && event.data ? (
          <ResearchPlanCard data={event.data as ResearchPlanData} />
        ) : null}
        {event.event === "citation_check" && event.data ? (
          <CitationCheckBadgeBar data={event.data as CitationCheckData} />
        ) : null}
        {hasPayload && showRaw ? (
          <pre className="thinking-event-json">
            <code>{JSON.stringify(event.data, null, 2)}</code>
          </pre>
        ) : null}
      </div>
    </li>
  );
}

function ThinkingTimeline({ events }: { events: MonitorMessage[] }) {
  const timelineRef = useRef<HTMLOListElement | null>(null);

  useEffect(() => {
    const timelineNode = timelineRef.current;
    if (!timelineNode) {
      return;
    }

    window.requestAnimationFrame(() => {
      timelineNode.scrollTop = timelineNode.scrollHeight;
    });
  }, [events.length]);

  if (events.length === 0) {
    return (
      <div className="thinking-empty">
        <ClockCircleOutlined aria-hidden />
        等待后端推送研搜步骤...
      </div>
    );
  }

  return (
    <ol className="thinking-timeline" ref={timelineRef}>
      {events.map((event, index) => (
        <ThinkingEventItem event={event} key={`${event.timestamp}-${index}`} />
      ))}
    </ol>
  );
}

function ArtifactShelf({ files }: { files: OutputFile[] }) {
  if (files.length === 0) {
    return null;
  }

  return (
    <section className="artifact-section" aria-label="输出文件">
      <div className="artifact-section-header">
        <span className="artifact-section-title">
          <FileSearchOutlined aria-hidden />
          输出文件
          <em className="artifact-count">{files.length}</em>
        </span>
      </div>
      <div className="artifact-shelf">
        {files.map((file) => (
          <div className="artifact-card" key={file.path}>
            <span className="artifact-icon">
              <FileIcon name={file.name} />
            </span>
            <div className="artifact-copy">
              <strong title={file.name}>{file.name}</strong>
              <span>{formatBytes(file.size)}</span>
            </div>
            <Tooltip title="下载文件">
              <Button
                aria-label={`下载 ${file.name}`}
                className="artifact-download"
                href={getDownloadUrl(file.path)}
                icon={<DownloadOutlined />}
                shape="circle"
                size="small"
                type="text"
              />
            </Tooltip>
          </div>
        ))}
      </div>
    </section>
  );
}

function ThinkingLoader({
  durationLabel,
  isCancelling = false
}: {
  durationLabel: string;
  isCancelling?: boolean;
}) {
  return (
    <div
      className="thinking-loader"
      aria-live="polite"
      aria-label={isCancelling ? "正在取消任务" : "正在检索并汇总知识"}
    >
      <div className="loader-status">
        <i
          className={`status-dot ${
            isCancelling ? "status-dot--warn" : "status-dot--live"
          }`}
          aria-hidden="true"
        />
        <strong>{isCancelling ? "正在取消研搜" : "正在检索与整合知识"}</strong>
        <span className="loader-duration">{durationLabel}</span>
      </div>
      <div className="skeleton-stack" aria-hidden="true">
        <div className="skeleton-line skeleton-line--title" />
        <div className="skeleton-line skeleton-line--full" />
        <div className="skeleton-line skeleton-line--wide" />
        <div className="skeleton-line skeleton-line--mid" />
      </div>
    </div>
  );
}

function getTurnStatusMeta(
  status: TaskStatus | undefined,
  isRunning: boolean,
  isCancelled: boolean,
  isFailed: boolean
): { label: string; tone: string } {
  if (status === "cancelling") {
    return { label: "取消中", tone: "warn" };
  }
  if (status === "pending" && isRunning) {
    return { label: "排队中", tone: "live" };
  }
  if (isRunning) {
    return { label: "研搜中", tone: "live" };
  }
  if (isCancelled) {
    return { label: "已取消", tone: "warn" };
  }
  if (isFailed) {
    return { label: "失败", tone: "error" };
  }
  return { label: "已完成", tone: "success" };
}

function formatLatencyMs(ms: number): string {
  if (ms < 1000) {
    return `${ms} ms`;
  }
  return `${(ms / 1000).toFixed(1)} s`;
}

function formatCompactNumber(value: number): string {
  if (value >= 1000000) {
    return `${(value / 1000000).toFixed(2)}M`;
  }
  if (value >= 1000) {
    return `${(value / 1000).toFixed(1)}k`;
  }
  return String(value);
}

function TaskMetricsStrip({ metrics }: { metrics?: TaskMetric | null }) {
  if (!metrics) {
    return null;
  }
  const totalTools = Object.values(metrics.tool_calls || {}).reduce(
    (sum, n) => sum + Number(n || 0),
    0
  );
  const totalToolErrors = Object.values(metrics.tool_errors || {}).reduce(
    (sum, n) => sum + Number(n || 0),
    0
  );
  const totalSubagents = Object.values(metrics.subagent_calls || {}).reduce(
    (sum, n) => sum + Number(n || 0),
    0
  );
  if (
    metrics.llm_calls === 0 &&
    metrics.total_tokens === 0 &&
    totalTools === 0 &&
    metrics.latency_ms === 0
  ) {
    return null;
  }

  const modelEntries = Object.entries(metrics.model_breakdown || {});
  const modelTooltip = modelEntries.length
    ? modelEntries
        .map(
          ([name, detail]) =>
            `${name}: ${detail.calls}次 / ${formatCompactNumber(
              detail.prompt_tokens + detail.completion_tokens
            )} tok / ¥${Number(detail.estimated_cost || 0).toFixed(4)}`
        )
        .join(" | ")
    : undefined;

  const cachePct = `${((metrics.cache_hit_rate || 0) * 100).toFixed(0)}%`;

  return (
    <div className="task-metrics-strip" aria-label="任务运行指标">
      <Tooltip title={modelTooltip || "LLM 调用次数"}>
        <span className="task-metric-item">
          <span className="task-metric-label">LLM</span>
          <strong>{metrics.llm_calls}次</strong>
        </span>
      </Tooltip>
      <span className="task-metric-sep" aria-hidden="true">·</span>
      <Tooltip
        title={`输入 ${metrics.prompt_tokens} (缓存命中 ${metrics.cached_tokens}) / 输出 ${metrics.completion_tokens}`}
      >
        <span className="task-metric-item">
          <span className="task-metric-label">Tokens</span>
          <strong>{formatCompactNumber(metrics.total_tokens)}</strong>
          <em className="task-metric-sub">Cache {cachePct}</em>
        </span>
      </Tooltip>
      <span className="task-metric-sep" aria-hidden="true">·</span>
      <span className="task-metric-item">
        <span className="task-metric-label">费用</span>
        <strong>¥{Number(metrics.estimated_cost || 0).toFixed(4)}</strong>
      </span>
      <span className="task-metric-sep" aria-hidden="true">·</span>
      <span className="task-metric-item">
        <span className="task-metric-label">耗时</span>
        <strong>{formatLatencyMs(metrics.latency_ms || 0)}</strong>
      </span>
      <span className="task-metric-sep" aria-hidden="true">·</span>
      <span className="task-metric-item">
        <span className="task-metric-label">工具/引擎</span>
        <strong>
          {totalTools} / {totalSubagents}
        </strong>
        {totalToolErrors > 0 ? (
          <em className="task-metric-error">异常 {totalToolErrors}</em>
        ) : null}
      </span>
    </div>
  );
}

function AssistantMessage({
  errorMessage,
  events,
  files,
  isArchived,
  isRunning,
  metrics,
  onArchiveToKb,
  result,
  status,
  timestamp
}: Pick<
  ChatTurn,
  "errorMessage" | "events" | "files" | "isRunning" | "metrics" | "result" | "status" | "timestamp"
> & {
  isArchived?: boolean;
  onArchiveToKb?: () => void;
}) {
  const [now, setNow] = useState(Date.now());
  const [traceExpanded, setTraceExpanded] = useState(isRunning);
  const prevRunningRef = useRef(isRunning);

  useEffect(() => {
    if (prevRunningRef.current && !isRunning) {
      setTraceExpanded(false);
    } else if (!prevRunningRef.current && isRunning) {
      setTraceExpanded(true);
    }
    prevRunningRef.current = isRunning;
  }, [isRunning]);

  useEffect(() => {
    if (!isRunning) {
      return;
    }

    const timer = window.setInterval(() => {
      setNow(Date.now());
    }, 1000);

    return () => window.clearInterval(timer);
  }, [isRunning]);

  const durationLabel = getThinkingDuration(events, timestamp, isRunning, now);
  const isCancelling = status === "cancelling";
  const isCancelled =
    status === "cancelled" || events.some((event) => event.event === "task_cancelled");
  const isFailed =
    status === "failed" ||
    Boolean(errorMessage) ||
    (!isRunning && !isCancelled && events.some((event) => event.event === "error"));

  const statusMeta = getTurnStatusMeta(status, isRunning, isCancelled, isFailed);
  const syncLabel = isCancelling
    ? `取消中 · ${durationLabel}`
    : isRunning
      ? `研搜中 · ${durationLabel}`
      : isCancelled
        ? `已取消 · ${durationLabel}`
        : isFailed
          ? `执行失败 · ${durationLabel}`
          : `用时 ${durationLabel}`;

  const lastIntentEvent = [...events]
    .reverse()
    .find((e) => e.event === "intent_routed");
  const intentData = (lastIntentEvent?.data || {}) as IntentRoutedData;
  const routeSourceSummary = lastIntentEvent
    ? formatRouteSourceLabel(intentData.source, intentData.source_label)
    : "";
  const isHardRouted = Boolean(lastIntentEvent && intentData.hard_routed === true);

  const lastPlanEvent = [...events]
    .reverse()
    .find((e) => e.event === "plan_generated");
  const planData = (lastPlanEvent?.data || {}) as ResearchPlanData;
  const planStepCount = Array.isArray(planData.steps) ? planData.steps.length : 0;

  const hasCitationRepair = events.some(
    (e) =>
      e.event === "citation_check" &&
      ((e.data || {}) as CitationCheckData).action === "repair"
  );

  const assistantCalls = events.filter((e) => e.event === "assistant_call").length;
  const toolCalls = events.filter((e) => e.event === "tool_start").length;
  const traceSummaryParts = [
    isRunning ? "深度研搜中" : "深度研搜过程",
    routeSourceSummary || null,
    isHardRouted ? "硬分流" : null,
    planStepCount > 0 ? `规划 ${planStepCount} 步` : null,
    assistantCalls > 0 ? `调度 ${assistantCalls} 次` : null,
    toolCalls > 0 ? `工具 ${toolCalls} 次` : null,
    hasCitationRepair ? "自纠偏" : null,
    events.length > 0 &&
    !routeSourceSummary &&
    !isHardRouted &&
    planStepCount === 0 &&
    assistantCalls === 0 &&
    toolCalls === 0 &&
    !hasCitationRepair
      ? `${events.length} 条轨迹`
      : null,
    `用时 ${durationLabel}`
  ].filter(Boolean);
  const traceSummaryText = traceSummaryParts.join(" · ");

  return (
    <article className="chat-message chat-message--assistant">
      <div className="assistant-column">
        <div className="message-meta">
          <span className="message-meta-title">
            <AgentMark />
            <span className="assistant-name">知识研搜助手</span>
            <span className={`status-dot-label status-dot-label--${statusMeta.tone}`}>
              <i className="status-dot" aria-hidden="true" />
              {statusMeta.label}
            </span>
          </span>
          <time className="message-meta-time">{syncLabel}</time>
        </div>

        {isRunning || events.length > 0 ? (
          <div className={`thinking-block ${traceExpanded ? "thinking-block--open" : ""}`}>
            <button
              aria-expanded={traceExpanded}
              className="thinking-summary-button"
              onClick={() => setTraceExpanded((prev) => !prev)}
              type="button"
            >
              <span className="thinking-summary-left" title={traceSummaryText}>
                <BranchesOutlined aria-hidden />
                <span className="thinking-summary-text">{traceSummaryText}</span>
              </span>
              <span className="thinking-summary-right">
                <span className="thinking-count">{events.length}</span>
                <DownOutlined className="thinking-chevron" aria-hidden />
              </span>
            </button>
            {traceExpanded ? <ThinkingTimeline events={events} /> : null}
          </div>
        ) : null}

        {result ? (
          <div className="assistant-answer">
            <MarkdownRenderer content={result} />
            {isRunning ? (
              <div className="assistant-streaming-indicator" aria-live="polite">
                <span className="streaming-cursor" aria-hidden="true" />
                <span>
                  {isCancelling ? "正在取消..." : `正在流式生成 · ${durationLabel}`}
                </span>
              </div>
            ) : null}
          </div>
        ) : null}

        {!isRunning && errorMessage ? (
          <div className="assistant-error-box" role="alert">
            <CloseCircleOutlined aria-hidden />
            <div>
              <strong>执行出错</strong>
              <p>{errorMessage}</p>
            </div>
          </div>
        ) : null}

        {!result && (isRunning || !errorMessage) ? (
          <div className="assistant-answer assistant-answer--pending">
            {isRunning ? (
              <ThinkingLoader
                durationLabel={durationLabel}
                isCancelling={isCancelling}
              />
            ) : isCancelled ? (
              <p className="assistant-placeholder">任务已取消。</p>
            ) : (
              <p className="assistant-placeholder">任务完成后会在这里呈现结构化研报。</p>
            )}
          </div>
        ) : null}

        <div className="assistant-footer-row">
          <TaskMetricsStrip metrics={metrics} />
          {!isRunning && Boolean(result) && onArchiveToKb ? (
            <Button
              className={`archive-kb-button ${
                isArchived ? "archive-kb-button--saved" : ""
              }`}
              icon={isArchived ? <CheckCircleOutlined /> : <BookOutlined />}
              onClick={onArchiveToKb}
              size="small"
              type="default"
            >
              {isArchived ? "已沉淀 · 再次入库" : "沉淀到知识库"}
            </Button>
          ) : null}
        </div>

        <ArtifactShelf files={files} />
      </div>
    </article>
  );
}

export function ConversationThread({
  isLoading = false,
  onKnowledgeSaved,
  onUseExample,
  turns
}: ConversationThreadProps) {
  const { message } = AntApp.useApp();
  const [archiveTarget, setArchiveTarget] = useState<ArchiveTarget | null>(null);
  const [archivedTurnIds, setArchivedTurnIds] = useState<Record<string, boolean>>({});
  const [kbCollections, setKbCollections] = useState<KnowledgeCollection[]>([]);
  const [loadingCollections, setLoadingCollections] = useState(false);
  const [savingArchive, setSavingArchive] = useState(false);
  const [archiveForm] = Form.useForm<ArchiveFormValues>();

  const kbOptions = useMemo(
    () =>
      kbCollections.map((c) => ({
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
    [kbCollections]
  );

  useEffect(() => {
    if (!archiveTarget) {
      return;
    }
    archiveForm.resetFields();
    archiveForm.setFieldsValue({
      title: archiveTarget.suggestedTitle,
      kb_name: kbCollections[0]?.kb_name || "",
      sub_category: "研搜沉淀",
      linked_question_codes: "",
      content: archiveTarget.content
    });
  }, [archiveTarget, archiveForm]);

  async function openArchiveModal(turn: ChatTurn) {
    const suggestedTitle = extractSuggestedTitle(turn.content, turn.result);
    setArchiveTarget({
      turnId: turn.id,
      suggestedTitle,
      content: turn.result
    });

    setLoadingCollections(true);
    try {
      const res = await listKnowledgeCollections();
      const nextCols = res.collections || [];
      setKbCollections(nextCols);
      if (!archiveForm.getFieldValue("kb_name") && nextCols[0]?.kb_name) {
        archiveForm.setFieldValue("kb_name", nextCols[0].kb_name);
      }
    } catch {
      // Allow user to type custom collection name even if collection fetch fails
    } finally {
      setLoadingCollections(false);
    }
  }

  async function handleArchiveSubmit() {
    if (!archiveTarget) {
      return;
    }
    let values: ArchiveFormValues;
    try {
      values = await archiveForm.validateFields();
    } catch {
      return;
    }

    setSavingArchive(true);
    try {
      const linkedCodes = parseQuestionCodes(values.linked_question_codes);
      const res = await createKnowledgeTextDocument({
        kb_name: values.kb_name.trim(),
        title: values.title.trim(),
        content: values.content,
        sub_category: values.sub_category?.trim() || "研搜沉淀",
        source_type: "AI研搜沉淀",
        linked_question_codes: linkedCodes.length > 0 ? linkedCodes : undefined
      });
      const linkedNotice =
        res.linked_questions_updated?.length > 0
          ? `；已将题号 ${res.linked_questions_updated.join("、")} 标记为「已整理」`
          : "";
      message.success(
        `已沉淀至「${values.kb_name.trim()}」，增量更新 ${res.index_update.chunks_added} 个分块（总计 ${res.index_update.total_chunks} 块）${linkedNotice}`
      );
      setArchivedTurnIds((prev) => ({ ...prev, [archiveTarget.turnId]: true }));
      setArchiveTarget(null);
      onKnowledgeSaved?.();
    } catch (error) {
      message.error(error instanceof Error ? error.message : "沉淀到知识库失败");
    } finally {
      setSavingArchive(false);
    }
  }

  if (isLoading && turns.length === 0) {
    return (
      <div className="conversation-loading" aria-live="polite">
        <LoadingOutlined aria-hidden />
        <span>正在恢复历史研搜记录...</span>
      </div>
    );
  }

  if (turns.length === 0) {
    return (
      <div className="conversation-empty">
        <div className="empty-examples">
          <header className="empty-examples-header">
            <span className="panel-kicker">KNOWLEDGE WORKSPACE</span>
            <h3>知识研搜工作台</h3>
            <p>
              检索个人知识库笔记、交叉对比新旧文档，整合公开资料沉淀可溯源研报。
            </p>
          </header>

          <div className="example-grid" aria-label="个人知识库研搜示例">
            {TASK_EXAMPLES.map((example, idx) => (
              <button
                className={`example-card ${
                  example.featured ? "example-card--featured" : ""
                }`}
                key={example.title}
                onClick={() => onUseExample(example.prompt)}
                style={{ animationDelay: `${idx * 40}ms` }}
                type="button"
              >
                <div className="example-card-top">
                  <span className="example-tag">{example.tool}</span>
                  <span className="example-top-right">
                    <span className="example-icon">{example.icon}</span>
                    <ArrowRightOutlined className="example-arrow" aria-hidden />
                  </span>
                </div>
                <strong className="example-title">{example.title}</strong>
                <small className="example-desc">{example.prompt}</small>
              </button>
            ))}
          </div>
        </div>
      </div>
    );
  }

  return (
    <>
      <div className="conversation-thread" aria-label="知识研搜对话流">
        {turns.map((turn) => (
          <div className="conversation-turn" key={turn.id}>
            <article className="chat-message chat-message--user">
              <div className="message-bubble message-bubble--user">
                <div className="message-meta message-meta--user">
                  <span>你</span>
                  <time dateTime={turn.timestamp}>{formatTime(turn.timestamp)}</time>
                </div>
                <p>{turn.content}</p>
              </div>
            </article>
            <AssistantMessage
              errorMessage={turn.errorMessage}
              events={turn.events}
              files={turn.files}
              isArchived={Boolean(archivedTurnIds[turn.id])}
              isRunning={turn.isRunning}
              metrics={turn.metrics}
              onArchiveToKb={() => void openArchiveModal(turn)}
              result={turn.result}
              status={turn.status}
              timestamp={turn.timestamp}
            />
          </div>
        ))}
      </div>

      <Modal
        cancelText="取消"
        confirmLoading={savingArchive}
        destroyOnHidden
        okText="确认沉淀并增量建索引"
        onCancel={() => setArchiveTarget(null)}
        onOk={() => void handleArchiveSubmit()}
        open={Boolean(archiveTarget)}
        title="沉淀回答到知识库"
        width={740}
      >
        <Form form={archiveForm} layout="vertical" requiredMark="optional">
          <Form.Item
            label="笔记标题"
            name="title"
            rules={[{ required: true, message: "请输入笔记标题" }]}
          >
            <Input placeholder="建议保留核心主题关键词，便于后续检索" />
          </Form.Item>

          <div className="kb-form-grid-2">
            <Form.Item
              extra={
                loadingCollections
                  ? "正在加载已有专题..."
                  : "可选择已有专题，或直接输入新专题名创建"
              }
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
                options={kbOptions}
                placeholder="如：AI与Agent、后端与计算机基础，或输入新专题"
              />
            </Form.Item>

            <Form.Item label="子分类（可选）" name="sub_category">
              <Input placeholder="如：研搜沉淀 / 架构原理 / 面试复盘" />
            </Form.Item>
          </div>

          <Form.Item
            extra="选填未整理题号（多个用逗号分隔），入库后将自动标记为「已整理」"
            label="关联题库题号（可选）"
            name="linked_question_codes"
          >
            <Input placeholder="如：Q0123, Q0456" />
          </Form.Item>

          <Form.Item
            label="沉淀正文（Markdown，可微调）"
            name="content"
            rules={[{ required: true, message: "正文内容不能为空" }]}
          >
            <Input.TextArea
              className="kb-mono-textarea"
              rows={12}
              placeholder="Markdown 内容..."
            />
          </Form.Item>
        </Form>
      </Modal>
    </>
  );
}
