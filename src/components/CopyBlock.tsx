"use client";
// 복사 버튼이 붙은 텍스트 블록 (AI 프롬프트 등). 학습 가이드와 /guides/start-research 가 각자의 프롬프트로 쓴다.
import { useState } from "react";

export default function CopyBlock({ text, label = "프롬프트" }: { text: string; label?: string }) {
  const [copied, setCopied] = useState(false);

  async function copy() {
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      // clipboard API 를 못 쓰는 환경 (http, 오래된 브라우저)
      const ta = document.createElement("textarea");
      ta.value = text;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      ta.remove();
    }
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  }

  return (
    <div className="border" style={{ borderColor: "var(--border)", backgroundColor: "var(--bg-secondary)" }}>
      <div className="flex items-center justify-between px-3 py-1.5 border-b" style={{ borderColor: "var(--border)" }}>
        <span className="text-xs font-medium" style={{ color: "var(--text-muted)" }}>{label}</span>
        <button
          type="button"
          onClick={copy}
          className="text-xs font-medium px-2 py-0.5 border transition-colors hover:bg-[var(--bg-card)]"
          style={{ borderColor: "var(--border)", color: "var(--accent)" }}
        >
          {copied ? "복사됨" : "복사"}
        </button>
      </div>
      <pre className="px-3 py-2.5 font-sans text-xs leading-relaxed whitespace-pre-wrap break-words" style={{ color: "var(--text-secondary)" }}>
        {text}
      </pre>
    </div>
  );
}
