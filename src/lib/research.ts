// 연구 분야별 논문 모음. publications.ts 에서 자동으로 고른다 (under review 논문은 제외).
import { publications, type Publication } from "@/data/publications";
import { researchAreas, type ResearchArea } from "@/data/research";

const BUILD_YEAR = new Date().getFullYear();
const RECENT_SINCE = BUILD_YEAR - 4; // 분야 페이지에서 "최근"으로 펼쳐 보일 범위
const MIN_SHOWN = 4; // 최근 논문이 적은 분야도 최소 이만큼은 펼쳐 보인다
const JOIN_SINCE = BUILD_YEAR - 3; // Join 페이지에 내세울 AI 논문 범위
const JOIN_MAX = 5;

// 연도 내림차순 (같은 해는 publications.ts 순서 유지)
const byYear = (list: Publication[]) => [...list].sort((a, b) => b.year - a.year);

export function areaPapers(area: ResearchArea) {
  return byYear(publications.filter(area.match));
}

// 분야 페이지: 최근 논문은 펼치고, 나머지는 접어 둔다
export function splitRecent(papers: Publication[]) {
  let n = papers.filter((p) => p.year >= RECENT_SINCE).length;
  n = Math.max(n, Math.min(MIN_SHOWN, papers.length));
  return { recent: papers.slice(0, n), earlier: papers.slice(n) };
}

// 논문 하나를 대표 분야 하나에 배정 (Join 페이지에서 중복 없이 묶기 위함)
const PRIMARY_ORDER = ["thermal", "robust-memory", "nextgen-memory", "edge-ai"];
export function primaryArea(p: Publication) {
  for (const slug of PRIMARY_ORDER) {
    const area = researchAreas.find((a) => a.slug === slug);
    if (area?.match(p)) return area.slug;
  }
  return undefined;
}

export const isAiPaper = (p: Publication) => p.tags.includes("AI") || p.tags.includes("Quantization");

// Join 페이지: 최근 국제 학회·저널에 낸 AI 관련 논문을 대표 분야별로
export function joinPapers(area: ResearchArea) {
  return byYear(
    publications.filter((p) => p.type !== "domestic" && p.year >= JOIN_SINCE && isAiPaper(p) && primaryArea(p) === area.slug),
  ).slice(0, JOIN_MAX);
}
