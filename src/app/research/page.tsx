import Image from "next/image";
import Link from "next/link";
import { researchAreas } from "@/data/research";
import { areaPapers } from "@/lib/research";

export const metadata = {
  title: "Research - AICA Lab",
};

export default function ResearchPage() {
  return (
    <div className="max-w-6xl mx-auto px-4 py-16">
      <h1 className="text-3xl md:text-4xl font-bold mb-2" style={{ color: "var(--text-primary)" }}>
        Research
      </h1>
      <p className="text-lg mb-3" style={{ color: "var(--text-secondary)" }}>
        연구 분야
      </p>
      <p className="text-sm mb-12" style={{ color: "var(--text-muted)" }}>
        분야를 누르면 연구실의 최근 논문과, 그 분야를 공부하려면 무엇을 보면 좋은지 확인할 수 있습니다.
      </p>

      <div className="space-y-6">
        {researchAreas.map((area) => {
          const papers = areaPapers(area);
          return (
            <Link
              key={area.slug}
              href={`/research/${area.slug}`}
              className="group block border transition-colors hover:border-[var(--accent)]"
              style={{ borderColor: "var(--border)", backgroundColor: "var(--bg-card)" }}
            >
              <div className={`flex flex-col ${area.image ? "md:flex-row" : ""}`}>
                {area.image && (
                  <div className="md:w-1/3 flex-shrink-0 flex items-center justify-center p-4 bg-white">
                    <Image src={area.image} alt={area.title} width={600} height={400} className="w-full h-auto" />
                  </div>
                )}
                <div className="p-6 flex-1 flex flex-col">
                  <h2 className="text-2xl font-bold mb-1" style={{ color: "var(--text-primary)" }}>
                    {area.title}
                  </h2>
                  <p className="text-base font-medium mb-4" style={{ color: "var(--accent)" }}>
                    {area.titleKo}
                  </p>
                  <p className="mb-3 leading-relaxed" style={{ color: "var(--text-secondary)" }}>
                    {area.description}
                  </p>
                  <p className="mb-5 leading-relaxed text-sm" style={{ color: "var(--text-secondary)" }}>
                    {area.descriptionKo}
                  </p>
                  <div className="flex flex-wrap gap-2 mb-5">
                    {area.topics.map((topic) => (
                      <span key={topic} className="text-sm px-3 py-1 rounded-full border" style={{ borderColor: "var(--border)", color: "var(--text-secondary)" }}>
                        {topic}
                      </span>
                    ))}
                  </div>
                  <div className="mt-auto flex flex-wrap items-center justify-between gap-2 text-sm">
                    <span style={{ color: "var(--text-muted)" }}>
                      연구실 논문 {papers.length}편 · 학습 가이드{area.news.length > 0 && " · 관련 기사"}
                    </span>
                    <span className="font-medium group-hover:underline" style={{ color: "var(--accent)" }}>
                      최근 논문 · 공부할 내용 보기 &rarr;
                    </span>
                  </div>
                </div>
              </div>
            </Link>
          );
        })}
      </div>

      <p className="text-sm mt-10" style={{ color: "var(--text-secondary)" }}>
        연구실 지원을 생각하고 있다면, 먼저{" "}
        <Link href="/recruiting#prep" className="font-medium hover:underline" style={{ color: "var(--accent)" }}>
          Join 페이지의 공통 사전 학습 가이드
        </Link>
        부터 보세요.
      </p>
    </div>
  );
}
