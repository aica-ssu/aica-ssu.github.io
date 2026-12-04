import Link from "next/link";
import { Metadata } from "next";

export const metadata: Metadata = {
  title: "Guides - AICA Lab",
};

const guides = [
  {
    title: "How to start my own research?",
    description: "분야·workload·metric으로 범위를 좁히고, RQ를 세워 최신 연구 조사와 preliminary 실험까지 가는 방법",
    href: "/guides/start-research",
    tag: "연구 시작",
  },
  {
    title: "논문 Outline 작성 가이드라인",
    description: "핵심 원칙과 Section별 요약, 클릭하면 펼쳐지는 상세 설명",
    href: "/guides/paper-outline-v2",
    tag: "논문 작성",
  },
];

export default function GuidesPage() {
  return (
    <div className="max-w-4xl mx-auto px-4 py-16">
      <h1 className="text-2xl font-bold mb-1" style={{ color: "var(--text-primary)" }}>
        Guides
      </h1>
      <p className="text-sm mb-10" style={{ color: "var(--text-muted)" }}>
        연구실 학생을 위한 가이드 문서
      </p>

      <div className="space-y-0 divide-y" style={{ borderColor: "var(--border)" }}>
        {guides.map((guide) => (
          <Link key={guide.href} href={guide.href} className="block group">
            <div className="py-5 flex items-start gap-3" style={{ borderColor: "var(--border)" }}>
              <span
                className="text-[11px] font-medium px-2 py-0.5 mt-0.5 shrink-0 rounded"
                style={{ backgroundColor: "var(--bg-secondary)", color: "var(--text-muted)", border: "1px solid var(--border)" }}
              >
                {guide.tag}
              </span>
              <div>
                <h2
                  className="text-base font-semibold group-hover:underline"
                  style={{ color: "var(--accent)" }}
                >
                  {guide.title}
                </h2>
                <p className="text-sm mt-1" style={{ color: "var(--text-secondary)" }}>
                  {guide.description}
                </p>
              </div>
            </div>
          </Link>
        ))}
      </div>
    </div>
  );
}
