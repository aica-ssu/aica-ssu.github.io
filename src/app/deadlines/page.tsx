// 연구실 내부용 학회 마감일·개최일 페이지. 메뉴·홈에 링크하지 않고, 검색엔진 수집도 막는다 (public/robots.txt).
// 화면 시각은 모두 KST, '공지'는 학회가 공지한 원래 시각. 학회 목록·등급 기준은 src/data/deadlines.ts 주석.
// 데이터: scripts/fetch-deadlines.ts 가 빌드 때 만드는 src/data/deadlines.generated.json
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import type { Metadata } from "next";
import DeadlinesView from "@/components/DeadlinesView";
import { fmtKst, type DlData } from "@/lib/deadlines";

export const metadata: Metadata = {
  title: "AI/CA Deadlines - AICA Lab",
  robots: { index: false, follow: false, nocache: true, googleBot: { index: false, follow: false } },
};

// 빌드 시각. 화면의 D-day 는 브라우저에서 현재 시각으로 다시 계산한다.
const BUILT_AT = Date.now();

function load(): DlData {
  const file = join(process.cwd(), "src", "data", "deadlines.generated.json");
  if (!existsSync(file)) {
    return { source: "", fetchedAt: null, error: "데이터 파일 없음 — npx tsx scripts/fetch-deadlines.ts", missing: [], series: [] };
  }
  return JSON.parse(readFileSync(file, "utf8")) as DlData;
}

export default function DeadlinesPage() {
  const data = load();
  const builtAt = BUILT_AT;
  return (
    <div className="max-w-4xl mx-auto px-4 pt-8 pb-16">
      {/* 제목 한 줄 뒤 바로 필터 (연구실 내부용이라 안내 문구는 두지 않는다) */}
      <h1 className="text-3xl font-bold mb-6" style={{ color: "var(--text-primary)" }}>
        AI/CA Deadlines
      </h1>
      <DeadlinesView data={data} builtAt={builtAt} />
      {/* 출처 한 줄. CCF-Deadlines 에 없는 학회는 src/data/deadlines.ts 에서 직접 관리 */}
      <p className="text-[11px] mt-10" style={{ color: "var(--text-muted)" }}>
        <a href="https://github.com/ccfddl/ccf-deadlines" target="_blank" rel="noopener noreferrer" className="hover:underline">
          CCF-Deadlines
        </a>
{" "}
        · Natural Earth{data.fetchedAt && ` · ${fmtKst(data.fetchedAt, builtAt)} 갱신`}
      </p>
    </div>
  );
}
