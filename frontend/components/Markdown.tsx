"use client";

import { memo } from "react";
import ReactMarkdown from "react-markdown";
import rehypeKatex from "rehype-katex";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";

function Markdown({ text }: { text: string }) {
  return (
    <div className="prose-k">
      <ReactMarkdown
        remarkPlugins={[remarkGfm, remarkMath]}
        rehypePlugins={[rehypeKatex]}
        components={{
          table: ({ children }) => (<div className="table-wrap"><table>{children}</table></div>),
          a: ({ href, children }) => (<a href={href} target="_blank" rel="noopener noreferrer">{children}</a>),
        }}
      >
        {text}
      </ReactMarkdown>
    </div>
  );
}

export default memo(Markdown);
