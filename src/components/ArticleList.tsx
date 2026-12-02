// 연구 분야 관련 기사 목록 (날짜 최신순으로 표시)
import type { Article } from "@/data/research";

export default function ArticleList({ articles }: { articles: Article[] }) {
  const sorted = [...articles].sort((a, b) => b.date.localeCompare(a.date));
  return (
    <ul className="space-y-2">
      {sorted.map((a) => (
        <li key={a.url} className="flex flex-col sm:flex-row gap-0.5 sm:gap-3 text-sm">
          <span className="sm:w-[6.5rem] shrink-0 text-xs font-mono sm:pt-0.5" style={{ color: "var(--text-muted)" }}>
            {a.date.slice(0, 7).replace("-", ".")}
          </span>
          <span className="flex-1 min-w-0">
            <a href={a.url} target="_blank" rel="noopener noreferrer" className="hover:underline" style={{ color: "var(--text-primary)" }}>
              {a.title}
            </a>
            <span className="text-xs" style={{ color: "var(--text-muted)" }}> &mdash; {a.source}</span>
          </span>
        </li>
      ))}
    </ul>
  );
}
