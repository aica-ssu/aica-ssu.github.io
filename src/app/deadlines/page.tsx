// 연구실 내부용 학회 마감일·개최일 페이지. 메뉴·홈에 링크하지 않고, 검색엔진 수집도 막는다 (public/robots.txt).
// 데이터: scripts/fetch-deadlines.ts 가 빌드 때 만드는 src/data/deadlines.generated.json
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import type { Metadata } from "next";
import DeadlinesView from "@/components/DeadlinesView";
import { manualConferences } from "@/data/deadlines";
import { fmtKst, type DlData } from "@/lib/deadlines";

export const metadata: Metadata = {
  title: "Conference Deadlines - AICA Lab",
  robots: { index: false, follow: false, nocache: true, googleBot: { index: false, follow: false } },
};

const manualNames = manualConferences.map((c) => c.title).join(" · ");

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
    <div className="max-w-4xl mx-auto px-4 py-16">
      <h1 className="text-3xl font-bold mb-1" style={{ color: "var(--text-primary)" }}>
        Conference Deadlines
      </h1>
      <p className="text-lg mb-3" style={{ color: "var(--text-secondary)" }}>
        학회 마감일 · 개최일
      </p>
      <p className="text-sm mb-8 leading-relaxed" style={{ color: "var(--text-muted)" }}>
        연구실 내부용 페이지입니다 (메뉴에 없음). 시각은 모두 한국 시간(KST)으로 바꿔 표시했고, &lsquo;공지&rsquo;는 학회가 공지한 원래 시각입니다.
        <br />
        데이터:{" "}
        <a href="https://github.com/ccfddl/ccf-deadlines" target="_blank" rel="noopener noreferrer" className="hover:underline" style={{ color: "var(--accent)" }}>
          CCF-Deadlines
        </a>
        {data.fetchedAt && ` (${fmtKst(data.fetchedAt, builtAt)} KST 갱신, 매일 자동 갱신)`} · CCF-Deadlines 에 없는 학회는 공식 사이트에서 직접 확인해 관리 ({manualNames}). 마감일은 바뀔 수 있으니 제출 전 공식 사이트에서 꼭 확인하세요.
        <br />
        학회 목록과 최우수·우수 등급:{" "}
        <a href="http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf" target="_blank" rel="noopener noreferrer" className="hover:underline" style={{ color: "var(--accent)" }}>
          2024년 한국정보과학회 우수학술대회 목록
        </a>{" "}
        (main track 논문 기준).
      </p>
      <DeadlinesView data={data} builtAt={builtAt} />
    </div>
  );
}
