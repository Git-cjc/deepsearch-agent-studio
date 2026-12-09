import {
  ArrowUpOutlined,
  PaperClipOutlined,
  PlusOutlined,
  StopOutlined
} from "@ant-design/icons";
import { Button, Tooltip, Upload } from "antd";
import type { UploadFile } from "antd";
import type { UploadedItem } from "../types";

interface ChatComposerProps {
  isCancelling: boolean;
  isRunning: boolean;
  isUploading: boolean;
  onNewSession: () => void;
  onCancel: () => void;
  onQueryChange: (value: string) => void;
  onSubmit: () => void;
  onUpload: (items: UploadedItem[]) => Promise<void> | void;
  query: string;
  stagedItems: UploadedItem[];
  uploadedItems: UploadedItem[];
  onStagedItemsChange: (items: UploadedItem[]) => void;
}

function toUploadedItem(file: UploadFile): UploadedItem | null {
  if (!file.originFileObj) {
    return null;
  }

  return {
    uid: file.uid,
    name: file.name,
    size: file.size || 0,
    raw: file.originFileObj
  };
}

function uniqueUploadedItems(items: UploadedItem[]): UploadedItem[] {
  const names = new Set<string>();
  return items.filter((item) => {
    if (names.has(item.name)) {
      return false;
    }
    names.add(item.name);
    return true;
  });
}

export function ChatComposer({
  isCancelling,
  isRunning,
  isUploading,
  onCancel,
  onNewSession,
  onQueryChange,
  onStagedItemsChange,
  onSubmit,
  onUpload,
  query,
  stagedItems,
  uploadedItems
}: ChatComposerProps) {
  const hasStagedFiles = stagedItems.length > 0;
  const canSubmit = query.trim().length > 0;

  function handleAttachmentChange(fileList: UploadFile[]) {
    const nextItems = uniqueUploadedItems(
      fileList
        .map(toUploadedItem)
        .filter((item): item is UploadedItem => Boolean(item))
    );

    if (nextItems.length === 0) {
      return;
    }

    onStagedItemsChange(nextItems);
    void Promise.resolve(onUpload(nextItems)).finally(() => {
      onStagedItemsChange([]);
    });
  }

  return (
    <section className="chat-composer" aria-label="发送知识研搜任务">
      {uploadedItems.length > 0 ? (
        <div className="attachment-strip" aria-label="当前会话文档">
          {uploadedItems.map((item) => (
            <span className="attachment-pill" key={`${item.uid}-${item.name}`}>
              <PaperClipOutlined aria-hidden />
              <span>{item.name}</span>
            </span>
          ))}
        </div>
      ) : null}

      {hasStagedFiles ? (
        <div className="attachment-strip" aria-label="正在附着文档">
          {stagedItems.map((item) => (
            <span className="attachment-pill attachment-pill--pending" key={item.uid}>
              <PaperClipOutlined aria-hidden />
              <span>{item.name}</span>
            </span>
          ))}
          {isUploading ? <span className="attachment-uploading">上传中...</span> : null}
        </div>
      ) : null}

      <div className="composer-shell">
        <textarea
          aria-label="知识研搜任务"
          disabled={isRunning}
          onChange={(event) => onQueryChange(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter" && !event.shiftKey) {
              event.preventDefault();
              onSubmit();
            }
          }}
          placeholder="向你的个人知识库发起研搜、文档对比或专题综述..."
          rows={2}
          value={query}
        />

        <div className="composer-toolbar">
          <div className="composer-left-actions">
            <Tooltip title="新建研搜">
              <Button
                aria-label="新建研搜"
                className="composer-action-button"
                icon={<PlusOutlined />}
                onClick={onNewSession}
                size="small"
                type="text"
              >
                新会话
              </Button>
            </Tooltip>
            <Upload
              beforeUpload={() => false}
              fileList={[]}
              multiple
              onChange={(info) => {
                handleAttachmentChange(info.fileList.length > 0 ? info.fileList : [info.file]);
              }}
              showUploadList={false}
            >
              <Tooltip title="上传本地文档用于比对分析">
                <Button
                  aria-label="添加文档"
                  className="composer-action-button"
                  disabled={isRunning || isUploading}
                  icon={<PaperClipOutlined />}
                  size="small"
                  type="text"
                >
                  添加文档
                </Button>
              </Tooltip>
            </Upload>
          </div>

          <div className="composer-right-actions">
            <span className="composer-hint">Enter 发送 · Shift+Enter 换行</span>
            <Tooltip title={isRunning ? "停止当前研搜" : "开始研搜"}>
              <Button
                aria-label={isRunning ? "停止当前研搜" : "开始研搜"}
                className={isRunning ? "send-button send-button--cancel" : "send-button"}
                disabled={isRunning ? isCancelling : !canSubmit}
                icon={isRunning ? <StopOutlined /> : <ArrowUpOutlined />}
                loading={isCancelling}
                onClick={isRunning ? onCancel : onSubmit}
                shape="circle"
                type="primary"
              />
            </Tooltip>
          </div>
        </div>
      </div>
    </section>
  );
}
