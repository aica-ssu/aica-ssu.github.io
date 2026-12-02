import type { Publication } from "@/data/publications";

function LinkButton({ href, label, iconOnly, vertical, children }: { href: string; label: string; iconOnly?: boolean; vertical?: boolean; children: React.ReactNode }) {
  return (
    <a
      href={href}
      target="_blank"
      rel="noopener noreferrer"
      title={label}
      aria-label={label}
      className={`inline-flex items-center justify-center gap-1 text-[11px] font-medium border transition-colors hover:bg-[var(--bg-secondary)] ${iconOnly ? "p-1.5" : "px-2 py-1"} ${vertical && !iconOnly ? "sm:w-[4.75rem]" : ""}`}
      style={{ color: "var(--accent)", borderColor: "var(--border)" }}
    >
      {children}
      {!iconOnly && <span className="hidden sm:inline">{label}</span>}
    </a>
  );
}

// 논문 페이지 주소: DOI 가 있으면 doi.org, 없으면 url (국내 학술대회 DBpia 등)
export const paperHref = (pub: Pick<Publication, "doi" | "url">) => (pub.doi ? `https://doi.org/${pub.doi}` : pub.url);

// GitHub (있을 때) → Paper 순서로 아이콘 링크를 그린다
// iconOnly: 글자 없이 아이콘만 (CV 페이지처럼 본문 폭이 좁을 때)
// vertical: 위아래로 쌓고 모든 버튼을 같은 크기로 (Publications 페이지처럼 논문 정보가 여러 줄일 때)
export default function PaperLinks({ pub, iconOnly, vertical }: { pub: Pick<Publication, "doi" | "url" | "github">; iconOnly?: boolean; vertical?: boolean }) {
  const paper = paperHref(pub);
  if (!paper && !pub.github) return null;
  return (
    <div className={`flex shrink-0 ${vertical ? "flex-col items-stretch gap-1" : "items-center gap-1.5"}`}>
      {pub.github && (
        <LinkButton href={pub.github} label="GitHub" iconOnly={iconOnly} vertical={vertical}>
          <svg className="w-3.5 h-3.5" fill="currentColor" viewBox="0 0 24 24" aria-hidden="true">
            <path d="M12 .5C5.65.5.5 5.65.5 12a11.5 11.5 0 0 0 7.86 10.92c.58.1.79-.25.79-.56v-2c-3.2.7-3.88-1.37-3.88-1.37-.52-1.33-1.28-1.69-1.28-1.69-1.05-.72.08-.7.08-.7 1.16.08 1.77 1.19 1.77 1.19 1.03 1.77 2.7 1.26 3.36.96.1-.75.4-1.26.73-1.55-2.55-.29-5.24-1.28-5.24-5.69 0-1.26.45-2.29 1.19-3.1-.12-.29-.52-1.46.11-3.05 0 0 .97-.31 3.17 1.18a11 11 0 0 1 5.77 0c2.2-1.49 3.17-1.18 3.17-1.18.63 1.59.23 2.76.11 3.05.74.81 1.19 1.84 1.19 3.1 0 4.42-2.69 5.4-5.26 5.68.41.36.78 1.06.78 2.14v3.17c0 .31.21.67.8.56A11.5 11.5 0 0 0 23.5 12C23.5 5.65 18.35.5 12 .5Z" />
          </svg>
        </LinkButton>
      )}
      {paper && (
        <LinkButton href={paper} label="Paper" iconOnly={iconOnly} vertical={vertical}>
          <svg className="w-3.5 h-3.5" fill="none" stroke="currentColor" viewBox="0 0 24 24" aria-hidden="true">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 12h6m-6 4h6m2 5H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z" />
          </svg>
        </LinkButton>
      )}
    </div>
  );
}
