import Image from "next/image";
import Link from "next/link";
import { notFound } from "next/navigation";
import { researchAreas, getArea, type StudyLink } from "@/data/research";
import { areaPapers, splitRecent } from "@/lib/research";
import PubList from "@/components/PubList";
import ArticleList from "@/components/ArticleList";

export function generateStaticParams() {
  return researchAreas.map((a) => ({ slug: a.slug }));
}

export async function generateMetadata({ params }: { params: Promise<{ slug: string }> }) {
  const { slug } = await params;
  const area = getArea(slug);
  return { title: area ? `${area.title} - AICA Lab` : "Research - AICA Lab" };
}

function Section({ title, sub, right, children }: { title: string; sub: string; right?: React.ReactNode; children: React.ReactNode }) {
  return (
    <section className="mt-12">
      <div className="flex items-end justify-between gap-3 mb-5 pb-1 border-b" style={{ borderColor: "var(--border)" }}>
        <h2 className="text-lg font-bold" style={{ color: "var(--text-primary)" }}>
          {title} <span className="text-sm font-normal" style={{ color: "var(--text-secondary)" }}>/ {sub}</span>
        </h2>
        {right}
      </div>
      {children}
    </section>
  );
}

function SubHead({ children }: { children: React.ReactNode }) {
  return <h3 className="text-sm font-semibold mt-7 mb-3" style={{ color: "var(--text-primary)" }}>{children}</h3>;
}

function LinkRows({ links }: { links: StudyLink[] }) {
  return (
    <ul className="space-y-2">
      {links.map((l) => (
        <li key={l.title} className="text-sm">
          {l.url ? (
            <a href={l.url} target="_blank" rel="noopener noreferrer" className="font-medium hover:underline" style={{ color: "var(--accent)" }}>
              {l.title}
            </a>
          ) : (
            <span className="font-medium" style={{ color: "var(--text-primary)" }}>{l.title}</span>
          )}
          {l.note && <span style={{ color: "var(--text-secondary)" }}> &mdash; {l.note}</span>}
        </li>
      ))}
    </ul>
  );
}

export default async function ResearchAreaPage({ params }: { params: Promise<{ slug: string }> }) {
  const { slug } = await params;
  const area = getArea(slug);
  if (!area) notFound();

  const papers = areaPapers(area);
  const { recent, earlier } = splitRecent(papers);
  const idx = researchAreas.indexOf(area);
  const prev = researchAreas[(idx - 1 + researchAreas.length) % researchAreas.length];
  const next = researchAreas[(idx + 1) % researchAreas.length];

  return (
    <div className="max-w-4xl mx-auto px-4 py-12">
      <Link href="/research" className="text-sm" style={{ color: "var(--accent)" }}>
        &larr; Research
      </Link>

      {/* Header */}
      <header className="mt-6 flex flex-col md:flex-row gap-6">
        {area.image && (
          <div className="w-full max-w-[16rem] md:w-56 flex-shrink-0">
            <Image src={area.image} alt={area.title} width={600} height={400} className="w-full h-auto rounded-lg" />
          </div>
        )}
        <div>
          <h1 className="text-2xl md:text-3xl font-bold" style={{ color: "var(--text-primary)" }}>{area.title}</h1>
          <p className="text-base font-medium mt-1 mb-4" style={{ color: "var(--accent)" }}>{area.titleKo}</p>
          <p className="text-sm leading-relaxed mb-2" style={{ color: "var(--text-secondary)" }}>{area.descriptionKo}</p>
          <p className="text-sm leading-relaxed mb-4" style={{ color: "var(--text-muted)" }}>{area.description}</p>
          <div className="flex flex-wrap gap-1.5">
            {area.topics.map((t) => (
              <span key={t} className="text-xs px-2.5 py-0.5 rounded-full border" style={{ borderColor: "var(--border)", color: "var(--text-secondary)" }}>
                {t}
              </span>
            ))}
          </div>
        </div>
      </header>

      {/* 연구실 논문 */}
      <Section
        title="Publications"
        sub="연구실 논문"
        right={
          <Link href="/publications" className="text-xs font-medium whitespace-nowrap hover:underline" style={{ color: "var(--accent)" }}>
            All publications &rarr;
          </Link>
        }
      >
        {papers.length === 0 ? (
          <p className="text-sm" style={{ color: "var(--text-muted)" }}>To be added.</p>
        ) : (
          <>
            <PubList pubs={recent} />
            {earlier.length > 0 && (
              <details className="mt-5 group">
                <summary className="text-sm cursor-pointer select-none" style={{ color: "var(--accent)" }}>
                  이전 논문 {earlier.length}편 더 보기
                </summary>
                <div className="mt-4">
                  <PubList pubs={earlier} />
                </div>
              </details>
            )}
          </>
        )}
      </Section>

      {/* 학습 가이드 */}
      <Section title="Study Guide" sub="이 분야를 공부하려면">
        <p className="text-sm p-3 border" style={{ borderColor: "var(--border)", backgroundColor: "var(--bg-secondary)", color: "var(--text-secondary)" }}>
          먼저{" "}
          <Link href="/recruiting#prep" className="font-medium hover:underline" style={{ color: "var(--accent)" }}>
            공통 사전 학습
          </Link>
          (PyTorch, Transformer, GPU 동작 원리, MIT EfficientML)을 마친 뒤 아래 내용으로 넘어가세요.
        </p>

        <SubHead>핵심 개념</SubHead>
        <ul className="space-y-1.5 text-sm list-disc pl-5" style={{ color: "var(--text-secondary)" }}>
          {area.study.concepts.map((c) => <li key={c}>{c}</li>)}
        </ul>

        <SubHead>강의 · 교재</SubHead>
        <LinkRows links={area.study.courses} />

        <SubHead>꼭 읽어볼 논문</SubHead>
        <ul className="space-y-3">
          {area.study.papers.map((p) => (
            <li key={p.title} className="flex flex-col sm:flex-row gap-0.5 sm:gap-3 text-sm">
              <span className="sm:w-[6.5rem] shrink-0 text-xs font-semibold sm:pt-0.5" style={{ color: "var(--text-muted)" }}>{p.venue}</span>
              <span className="flex-1 min-w-0">
                <a href={p.url} target="_blank" rel="noopener noreferrer" className="font-medium hover:underline" style={{ color: "var(--text-primary)" }}>
                  {p.title}
                </a>
                <span className="block text-xs mt-0.5" style={{ color: "var(--text-secondary)" }}>{p.note}</span>
              </span>
            </li>
          ))}
        </ul>

        <SubHead>실습 도구</SubHead>
        <LinkRows links={area.study.tools} />
      </Section>

      {/* 관련 기사 */}
      {area.news.length > 0 && (
        <Section title="Related News" sub="관련 기사">
          <ArticleList articles={area.news} />
        </Section>
      )}

      {/* 이전/다음 분야 */}
      <nav className="mt-14 pt-6 border-t flex justify-between gap-4 text-sm" style={{ borderColor: "var(--border)" }}>
        <Link href={`/research/${prev.slug}`} className="hover:underline" style={{ color: "var(--accent)" }}>
          &larr; {prev.titleKo}
        </Link>
        <Link href={`/research/${next.slug}`} className="text-right hover:underline" style={{ color: "var(--accent)" }}>
          {next.titleKo} &rarr;
        </Link>
      </nav>
    </div>
  );
}
