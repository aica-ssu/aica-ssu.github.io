// Join 페이지 "Before You Apply / 지원하기 전에".
// 연구실이 바라는 자세 + 지원 전에 가볍게 볼 영상·논문·기사.
import { selfDriven, applyVideos, applyPaperKeys } from "@/data/study";
import { researchAreas } from "@/data/research";
import { publications } from "@/data/publications";
import PubList from "@/components/PubList";
import ArticleList from "@/components/ArticleList";

function Step({ n, title, desc, children }: { n: number; title: string; desc: string; children: React.ReactNode }) {
  return (
    <li className="flex gap-4">
      <span
        className="shrink-0 w-7 h-7 rounded-full flex items-center justify-center text-xs font-bold"
        style={{ backgroundColor: "var(--bg-secondary)", color: "var(--accent)" }}
      >
        {n}
      </span>
      <div className="min-w-0 flex-1">
        <p className="text-sm font-semibold" style={{ color: "var(--text-primary)" }}>{title}</p>
        <p className="text-xs mt-1 mb-3 leading-relaxed" style={{ color: "var(--text-secondary)" }}>{desc}</p>
        {children}
      </div>
    </li>
  );
}

export default function BeforeApply() {
  // 읽어볼 논문은 study.ts 의 applyPaperKeys 에서 지정
  const papers = applyPaperKeys.map((k) => publications.find((p) => p.bibtexKey === k)).filter((p) => p !== undefined);
  // 분야별 대표 기사 하나씩
  const articles = researchAreas.map((a) => a.news[0]).filter((a) => a !== undefined);

  return (
    <div>
      {/* 연구실이 바라는 자세 */}
      <div className="p-5 mb-8 border-l-4" style={{ borderColor: "var(--accent)", backgroundColor: "var(--bg-secondary)" }}>
        <p className="text-sm font-semibold mb-2" style={{ color: "var(--text-primary)" }}>{selfDriven.title}</p>
        {selfDriven.body.map((b, i) => (
          <p key={i} className="text-sm leading-relaxed mb-1.5 last:mb-0" style={{ color: "var(--text-secondary)" }}>{b}</p>
        ))}
      </div>

      <p className="text-sm mb-6" style={{ color: "var(--text-secondary)" }}>
        지원하기 전에 아래 내용을 가볍게 살펴보세요. 한두 시간이면 충분합니다. 연구실이 어떤 문제를 다루는지, 나는 어떤 부분이 궁금한지 생각해 보는 것이 목적입니다.
      </p>

      <ol className="space-y-8">
        <Step n={1} title="영상으로 분야 감 잡기" desc="연구실 분야와 맞닿은 10분 안팎의 한국어 영상입니다. 관심 가는 것부터 보세요.">
          <ul className="space-y-2">
            {applyVideos.map((v) => (
              <li key={v.url} className="flex flex-col sm:flex-row gap-0.5 sm:gap-3 text-sm">
                <span className="sm:w-[6.5rem] shrink-0 text-xs font-semibold sm:pt-0.5" style={{ color: "var(--text-muted)" }}>{v.topic}</span>
                <span className="flex-1 min-w-0">
                  <a href={v.url} target="_blank" rel="noopener noreferrer" className="hover:underline" style={{ color: "var(--text-primary)" }}>
                    {v.title}
                  </a>
                  <span className="text-xs" style={{ color: "var(--text-muted)" }}> &mdash; {v.channel} · {v.length}</span>
                </span>
              </li>
            ))}
          </ul>
        </Step>

        <Step
          n={2}
          title="연구실 최근 논문 1~2편 훑어보기"
          desc="처음부터 다 읽을 필요는 없습니다. Abstract, Introduction, 그림 위주로 보고 '무엇이 문제이고 어떻게 풀었는지'를 한두 문장으로 정리해 보세요. 다른 논문은 위의 최근 연구와 각 분야 페이지에 있습니다."
        >
          <PubList pubs={papers} showAuthors={false} />
        </Step>

        <Step n={3} title="최근 기사로 흐름 보기" desc="연구실 분야가 지금 산업에서 왜 중요한지 보여 주는 기사들입니다.">
          <ArticleList articles={articles} />
        </Step>
      </ol>

      <p className="text-sm mt-8" style={{ color: "var(--text-secondary)" }}>
        보고 나서 흥미로웠던 점이나 궁금한 점이 있다면, 지원 메일에 함께 적어 주세요.
      </p>
    </div>
  );
}
