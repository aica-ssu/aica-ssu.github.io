// 공통 사전 학습 가이드. Join 페이지(#prep)와 /intern 이 함께 쓴다.
import Link from "next/link";
import { studyIntro, studyMindset, studySteps } from "@/data/study";
import { researchAreas, type StudyLink } from "@/data/research";
import CopyBlock from "@/components/CopyBlock";

function LinkItem({ link }: { link: StudyLink }) {
  return (
    <li className="text-sm">
      {link.url ? (
        <a href={link.url} target="_blank" rel="noopener noreferrer" className="hover:underline" style={{ color: "var(--accent)" }}>
          {link.title}
        </a>
      ) : (
        <span style={{ color: "var(--text-primary)" }}>{link.title}</span>
      )}
      {link.note && <span style={{ color: "var(--text-muted)" }}> &mdash; {link.note}</span>}
    </li>
  );
}

export default function StudyGuide() {
  return (
    <div>
      <p className="text-sm mb-6" style={{ color: "var(--text-secondary)" }}>{studyIntro}</p>

      {/* Mindset */}
      <h3 className="text-sm font-semibold mb-3" style={{ color: "var(--text-primary)" }}>학습 전에 명심할 것</h3>
      <div className="grid grid-cols-1 md:grid-cols-3 gap-3 mb-8">
        {studyMindset.map((m, i) => (
          <div key={i} className="p-4 border" style={{ borderColor: "var(--border)", backgroundColor: "var(--bg-card)" }}>
            <p className="text-sm font-semibold mb-2" style={{ color: "var(--text-primary)" }}>
              <span style={{ color: "var(--accent)" }}>{i + 1}.</span> {m.title}
            </p>
            {m.body.map((b, j) => (
              <p key={j} className="text-xs leading-relaxed mb-1.5 last:mb-0" style={{ color: "var(--text-secondary)" }}>{b}</p>
            ))}
          </div>
        ))}
      </div>

      {/* Steps, 권장 순서대로 */}
      <h3 className="text-sm font-semibold mb-3" style={{ color: "var(--text-primary)" }}>권장 학습 순서</h3>
      <ol className="space-y-5 mb-8">
        {studySteps.map((s, i) => (
          <li key={i} className="flex gap-4">
            <span
              className="shrink-0 w-7 h-7 rounded-full flex items-center justify-center text-xs font-bold"
              style={{ backgroundColor: "var(--bg-secondary)", color: "var(--accent)" }}
            >
              {i + 1}
            </span>
            <div className="min-w-0 flex-1">
              <p className="text-sm font-semibold" style={{ color: "var(--text-primary)" }}>
                {s.title} <span className="font-normal text-xs" style={{ color: "var(--text-muted)" }}>· {s.when}</span>
              </p>
              {s.note && <p className="text-xs mt-1 leading-relaxed" style={{ color: "var(--text-secondary)" }}>{s.note}</p>}
              {s.links.length > 0 && (
                <ul className="mt-2 space-y-1">
                  {s.links.map((l) => <LinkItem key={l.title} link={l} />)}
                </ul>
              )}
              {s.prompt && (
                <div className="mt-3">
                  <CopyBlock text={s.prompt} />
                </div>
              )}
              {s.groups?.map((g) => (
                <div key={g.label} className="mt-2">
                  <p className="text-xs font-medium" style={{ color: "var(--text-muted)" }}>{g.label}</p>
                  <ul className="mt-1 space-y-1">
                    {g.links.map((l) => <LinkItem key={l.title} link={l} />)}
                  </ul>
                </div>
              ))}
            </div>
          </li>
        ))}
      </ol>

      {/* 분야별 심화 */}
      <div className="p-4 border" style={{ borderColor: "var(--border)", backgroundColor: "var(--bg-secondary)" }}>
        <p className="text-sm font-semibold mb-1" style={{ color: "var(--text-primary)" }}>분야별 심화 학습</p>
        <p className="text-xs mb-3" style={{ color: "var(--text-secondary)" }}>
          관심 있는 분야가 생기면, 각 분야 페이지에서 핵심 개념·추천 강의·꼭 읽을 논문·실습 도구와 연구실 최근 논문을 확인하세요.
        </p>
        <div className="flex flex-wrap gap-2">
          {researchAreas.map((a) => (
            <Link
              key={a.slug}
              href={`/research/${a.slug}`}
              className="text-xs px-2.5 py-1 border transition-colors hover:bg-[var(--bg-card)]"
              style={{ borderColor: "var(--border)", color: "var(--accent)" }}
            >
              {a.titleKo} &rarr;
            </Link>
          ))}
        </div>
      </div>

      <p className="text-xs mt-4" style={{ color: "var(--text-muted)" }}>문의 사항이나 추가 질문은 언제든 메일로 연락해 주세요.</p>
    </div>
  );
}
