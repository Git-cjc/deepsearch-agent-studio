import { CheckOutlined, CopyOutlined } from "@ant-design/icons";
import { isValidElement, useState } from "react";
import type { ReactNode } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

interface MarkdownRendererProps {
  content: string;
}

function extractCodeMeta(children: ReactNode): { language: string; codeText: string } {
  if (isValidElement(children)) {
    const props = children.props as { className?: string; children?: ReactNode };
    const match = /language-([\w-]+)/.exec(props.className || "");
    const raw =
      typeof props.children === "string"
        ? props.children
        : Array.isArray(props.children)
          ? props.children.join("")
          : "";
    return {
      language: match ? match[1] : "code",
      codeText: raw.replace(/\n$/, "")
    };
  }
  return { language: "code", codeText: "" };
}

function CodeBlock({ children }: { children?: ReactNode }) {
  const [copied, setCopied] = useState(false);
  const { language, codeText } = extractCodeMeta(children);

  async function handleCopy() {
    if (!codeText) {
      return;
    }
    try {
      await navigator.clipboard.writeText(codeText);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      // Ignore clipboard failures in restricted contexts.
    }
  }

  return (
    <div className="md-code-block">
      <div className="md-code-header">
        <span className="md-code-lang">{language}</span>
        <button className="md-code-copy" onClick={() => void handleCopy()} type="button">
          {copied ? <CheckOutlined aria-hidden /> : <CopyOutlined aria-hidden />}
          <span>{copied ? "已复制" : "复制代码"}</span>
        </button>
      </div>
      <pre>{children}</pre>
    </div>
  );
}

export function MarkdownRenderer({ content }: MarkdownRendererProps) {
  return (
    <div className="markdown-body">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        components={{
          a({ children, href, ...props }) {
            return (
              <a href={href} rel="noreferrer" target="_blank" {...props}>
                {children}
              </a>
            );
          },
          pre({ children }) {
            return <CodeBlock>{children}</CodeBlock>;
          }
        }}
      >
        {content}
      </ReactMarkdown>
    </div>
  );
}
