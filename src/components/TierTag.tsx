// 한국정보과학회 등급 표시 (최우수 · 우수). 기준은 src/data/deadlines.ts 의 dlTopTier.
import { tierOf } from "@/data/deadlines";

export default function TierTag({ k }: { k: string }) {
  const top = tierOf(k) === "top";
  const color = top ? "var(--text-primary)" : "var(--text-muted)";
  return (
    <span
      className={`text-[10px] px-1.5 py-0.5 whitespace-nowrap ${top ? "font-semibold" : ""}`}
      // 테두리 대신 안쪽 그림자: 분야 표시와 높이가 같게
      style={{ color, boxShadow: `inset 0 0 0 1px ${top ? color : "var(--border)"}` }}
      title="한국정보과학회 2024 등급 (main track 기준)"
    >
      {top ? "최우수" : "우수"}
    </span>
  );
}
