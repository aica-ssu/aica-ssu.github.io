// 연구 분야·Join 페이지의 간단한 논문 목록 (왼쪽 학회 라벨 + 제목·저자 + 아이콘 링크)
import type { Publication } from "@/data/publications";
import PaperLinks from "@/components/PaperLinks";
import { venueLabel } from "@/lib/cv";

const typeColor: Record<Publication["type"], string> = {
  conference: "#2563eb",
  journal: "#7c3aed",
  domestic: "#64748b",
};

export default function PubList({ pubs, showAuthors = true }: { pubs: Publication[]; showAuthors?: boolean }) {
  return (
    <ul className="space-y-3">
      {pubs.map((p) => (
        <li key={p.bibtexKey} className="flex flex-col sm:flex-row gap-0.5 sm:gap-3 text-sm">
          <span className="sm:w-[6.5rem] shrink-0 text-xs font-semibold sm:pt-0.5" style={{ color: typeColor[p.type] }}>
            {venueLabel(p)}
          </span>
          <span className="flex-1 min-w-0">
            <span className="font-medium" style={{ color: "var(--text-primary)" }}>{p.title}</span>
            {p.award && <strong className="text-xs" style={{ color: "var(--award)" }}> ({p.award})</strong>}
            {showAuthors && (
              <span className="block text-xs mt-0.5" style={{ color: "var(--text-muted)" }}>
                {p.authors}
              </span>
            )}
          </span>
          <span className="shrink-0 sm:self-start mt-1 sm:mt-0">
            <PaperLinks pub={p} iconOnly />
          </span>
        </li>
      ))}
    </ul>
  );
}
