import Link from "next/link";
import { researchAreas } from "@/data/research";
import { joinPapers } from "@/lib/research";
import PubList from "@/components/PubList";
import ArticleList from "@/components/ArticleList";
import StudyGuide from "@/components/StudyGuide";
import BeforeApply from "@/components/BeforeApply";

export const metadata = {
  title: "Join - AICA Lab",
};

const JOIN_NEWS = 3; // 분야별로 보여줄 기사 수 (전체는 분야 페이지에)

export default function RecruitingPage() {
  // 최근 AI 논문이 있는 분야만 주요 연구로 보여주고, 나머지는 한 줄 링크로
  const tracks = researchAreas.map((area) => ({ area, papers: joinPapers(area) }));
  const main = tracks.filter((t) => t.papers.length > 0);
  const others = tracks.filter((t) => t.papers.length === 0).map((t) => t.area);

  return (
    <div className="max-w-4xl mx-auto px-4 py-16">
      <h1 className="text-3xl font-bold mb-1" style={{ color: "var(--text-primary)" }}>
        Join Us
      </h1>
      <p className="text-sm mb-4" style={{ color: "var(--text-secondary)" }}>대학원생 및 학부 연구생 모집</p>
      <p className="text-sm leading-relaxed mb-4" style={{ color: "var(--text-secondary)" }}>
        AICA Lab은 LLM을 비롯한 AI 모델이 GPU, 엣지 디바이스, 메모리 시스템 위에서 빠르고 효율적이며 안정적으로 동작하도록 하는
        시스템·아키텍처를 연구합니다. 아래는 연구실이 최근 발표한 AI 관련 논문들입니다.
      </p>
      <nav className="flex flex-wrap gap-x-4 gap-y-1 text-sm mb-10">
        <a href="#research" className="hover:underline" style={{ color: "var(--accent)" }}>최근 연구</a>
        <a href="#before-apply" className="hover:underline" style={{ color: "var(--accent)" }}>지원하기 전에</a>
        <a href="#prep" className="hover:underline" style={{ color: "var(--accent)" }}>사전 학습 가이드</a>
        <a href="#qualifications" className="hover:underline" style={{ color: "var(--accent)" }}>지원 자격</a>
        <a href="#apply" className="hover:underline" style={{ color: "var(--accent)" }}>지원 방법</a>
      </nav>

      {/* Research: 분야별 최근 AI 논문 (publications.ts 에서 자동) */}
      <section id="research" className="mb-14 scroll-mt-20">
        <h2 className="text-lg font-bold mb-6 pb-1 border-b" style={{ color: "var(--text-primary)", borderColor: "var(--border)" }}>
          Recent Research / 최근 연구
        </h2>
        <div className="space-y-10">
          {main.map(({ area, papers }, i) => (
            <div key={area.slug}>
              <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
                <h3 className="font-semibold" style={{ color: "var(--text-primary)" }}>{area.title}</h3>
                <Link href={`/research/${area.slug}`} className="text-xs font-medium hover:underline" style={{ color: "var(--accent)" }}>
                  분야 자세히 · 공부할 내용 &rarr;
                </Link>
              </div>
              <p className="text-xs font-medium" style={{ color: "var(--accent)" }}>{area.titleKo}</p>
              <p className="text-sm mt-2 mb-4" style={{ color: "var(--text-secondary)" }}>{area.descriptionKo}</p>

              <p className="text-xs font-semibold uppercase tracking-wide mb-3" style={{ color: "var(--text-muted)" }}>Recent Publications</p>
              <PubList pubs={papers} showAuthors={false} />

              {area.news.length > 0 && (
                <div className="mt-5">
                  <p className="text-xs font-semibold uppercase tracking-wide mb-2" style={{ color: "var(--text-muted)" }}>Related News</p>
                  <ArticleList articles={area.news.slice(0, JOIN_NEWS)} />
                </div>
              )}

              {i < main.length - 1 && <hr className="mt-8" style={{ borderColor: "var(--border)" }} />}
            </div>
          ))}
        </div>
        {others.length > 0 && (
          <p className="text-sm mt-8" style={{ color: "var(--text-secondary)" }}>
            그 밖의 연구 분야:{" "}
            {others.map((a, i) => (
              <span key={a.slug}>
                {i > 0 && ", "}
                <Link href={`/research/${a.slug}`} className="hover:underline" style={{ color: "var(--accent)" }}>
                  {a.title}
                </Link>
              </span>
            ))}
          </p>
        )}
      </section>

      {/* 지원하기 전에: 연구실이 바라는 자세 + 가볍게 볼 영상·논문·기사 */}
      <section id="before-apply" className="mb-14 scroll-mt-20">
        <h2 className="text-lg font-bold mb-4 pb-1 border-b" style={{ color: "var(--text-primary)", borderColor: "var(--border)" }}>
          Before You Apply / 지원하기 전에
        </h2>
        <BeforeApply />
      </section>

      {/* 사전 학습 (구 인턴 가이드) */}
      <section id="prep" className="mb-14 scroll-mt-20">
        <h2 className="text-lg font-bold mb-4 pb-1 border-b" style={{ color: "var(--text-primary)", borderColor: "var(--border)" }}>
          Before You Join / 사전 학습 가이드
        </h2>
        <StudyGuide />
      </section>

      {/* Qualifications */}
      <section id="qualifications" className="mb-12 scroll-mt-20">
        <h2 className="text-lg font-bold mb-4 pb-1 border-b" style={{ color: "var(--text-primary)", borderColor: "var(--border)" }}>
          Qualifications / 지원 자격
        </h2>
        <ul className="space-y-2 text-sm" style={{ color: "var(--text-secondary)" }}>
          <li className="flex items-start gap-2">
            <span style={{ color: "var(--accent)" }}>&#x2713;</span>
            컴퓨터 아키텍처 및 시스템에 대한 높은 관심 <strong>(매우 중요)</strong>
          </li>
          <li className="flex items-start gap-2">
            <span style={{ color: "var(--accent)" }}>&#x2713;</span>
            컴퓨터 구조에 대한 이해 또는 C/C++, Python 프로그래밍 능력
          </li>
          <li className="flex items-start gap-2">
            <span style={{ color: "var(--accent)" }}>&#x2713;</span>
            <strong>대학원생:</strong> 학사 또는 석사 학위 취득 예정자
          </li>
          <li className="flex items-start gap-2">
            <span style={{ color: "var(--accent)" }}>&#x2713;</span>
            <strong>학부 연구생:</strong> 재학 중, 2학년 1학기 이상
          </li>
        </ul>
      </section>

      {/* Benefits */}
      <section className="mb-12">
        <h2 className="text-lg font-bold mb-4 pb-1 border-b" style={{ color: "var(--text-primary)", borderColor: "var(--border)" }}>
          Benefits / 지원 사항
        </h2>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-8">
          <div>
            <h3 className="font-semibold text-sm mb-3" style={{ color: "var(--text-primary)" }}>Graduate Students / 대학원생</h3>
            <ul className="space-y-1.5 text-sm" style={{ color: "var(--text-secondary)" }}>
              <li>&#x2022; 등록금 및 연구 인센티브 지원</li>
              <li>&#x2022; 개인 PC 및 연구 장비 제공</li>
              <li>&#x2022; 연구 공간 제공</li>
              <li>&#x2022; 학술 논문 및 특허 지도</li>
              <li>&#x2022; 진로 및 진학 상담</li>
            </ul>
          </div>
          <div>
            <h3 className="font-semibold text-sm mb-3" style={{ color: "var(--text-primary)" }}>Undergraduate Interns / 학부 연구생</h3>
            <ul className="space-y-1.5 text-sm" style={{ color: "var(--text-secondary)" }}>
              <li>&#x2022; 개인 PC 사용 가능</li>
              <li>&#x2022; 연구 참여 장학금</li>
              <li>&#x2022; 취업 컨설팅</li>
              <li>&#x2022; 학술 논문 및 특허 지도</li>
              <li>&#x2022; 진로 및 진학 상담</li>
            </ul>
          </div>
        </div>
      </section>

      {/* Contact */}
      <section id="apply" className="scroll-mt-20">
        <h2 className="text-lg font-bold mb-4 pb-1 border-b" style={{ color: "var(--text-primary)", borderColor: "var(--border)" }}>
          How to Apply / 지원 방법
        </h2>
        <p className="text-sm mb-2" style={{ color: "var(--text-primary)" }}>
          공영호 교수에게 이메일로 연락해 주세요.
        </p>
        <p className="text-base font-semibold mb-4" style={{ color: "var(--accent)" }}>
          yhgong@ssu.ac.kr
        </p>
        <p className="text-sm mb-2" style={{ color: "var(--text-secondary)" }}>
          아래 자료를 함께 보내주시면 됩니다:
        </p>
        <ul className="text-sm space-y-1" style={{ color: "var(--text-secondary)" }}>
          <li>&#x2022; 간단한 자기소개 및 연구 관심 분야</li>
          <li>&#x2022; 성적 증명서</li>
        </ul>
        <div className="mt-6 pt-3 border-t text-sm" style={{ borderColor: "var(--border)", color: "var(--text-muted)" }}>
          <p>Lab: 창의관 306호 지능형컴퓨팅구조연구실</p>
        </div>
      </section>
    </div>
  );
}
