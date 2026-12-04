// 학회 마감일·개최일을 CCF-Deadlines 에서 받아 src/data/deadlines.generated.json 으로 저장한다.
//   빌드(npm run build)·개발 서버(npm run dev) 시작 때 자동 실행. 이 파일은 git 에 올리지 않는다.
// - 출처: https://ccfddl.com/conference/allconf.yml (https://github.com/ccfddl/ccf-deadlines, MIT, 무료·키 없음)
// - 보여 줄 학회 목록과 직접 관리하는 학회(ISLPED)는 src/data/deadlines.ts. main track 에 새 논문을 내는 마감만 남긴다 (isNewMainSubmission)
// - 받아오기에 실패해도 빌드는 멈추지 않는다: 이전 파일이 있으면 그대로 두고, 없으면 직접 관리하는 학회만 저장한다.
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import yaml from "js-yaml";
import { dlConferences, manualConferences, manualNotifications, type DlGroup, type RawConference } from "@/data/deadlines";
import { parseConfDate, parseDay, parseDeadline, type DlData, type DlItem, type DlSeries } from "@/lib/deadlines";
import { locate } from "@/lib/geo";

const SOURCE = "https://ccfddl.com/conference/allconf.yml";
const OUT = join(resolve(__dirname, ".."), "src", "data", "deadlines.generated.json");
const KEEP_SINCE = new Date().getUTCFullYear() - 2; // 예상 시기 계산용으로 지난 회차도 조금 남긴다

// main track 에 새 논문을 처음 낼 수 있는 마감만 쓴다. comment 로 아래 둘을 골라 뺀다.
// - 다른 트랙: industry·workshop·poster 등 (예: ISCA Industry Track)
// - 이미 리뷰받은 논문만 내는 마감: ARR commitment, fast track (AAMAS 의 AAAI fast track, AAAI 의 NeurIPS fast track)
//   단 'Direct submissions (extended); ARR commitment deadline: …'(CoNLL)처럼 새 제출 마감에 함께 적힌 경우는 남긴다
const OTHER_TRACK = /industry|workshop|poster|demo|tutorial|doctoral|student research|work[- ]in[- ]progress|\bwip\b|late[- ]breaking|artifact|short paper|position paper/i;
const REVIEWED_ONLY = /commitment|reviewed papers only|fast track|\bAAAI track|resubmissions? only/i;
const NEW_SUBMISSION = /direct submission|initial submission|ARR submission/i;
const isNewMainSubmission = (comment = "") =>
  !OTHER_TRACK.test(comment) && (!REVIEWED_ONLY.test(comment) || NEW_SUBMISSION.test(comment));

// 회차의 마감 목록에서 새 논문 마감만 남긴다. ARR 학회는 결과 발표일이 commitment 마감에만 붙어 있기도 해서
// (NAACL·EACL 2027), 그 날짜를 결과 발표일이 없는 ARR 제출 마감에 옮긴다. commitment 한 논문의 결과가 곧 학회 결과다.
function newSubmissionItems(all: DlItem[]): DlItem[] {
  const items = all.filter((i) => isNewMainSubmission(i.comment));
  const commitDecision = all.find((i) => !items.includes(i) && /commitment/i.test(i.comment ?? "") && i.decision)?.decision;
  if (commitDecision) for (const i of items) if (!i.decision) i.decision = commitDecision;
  return items;
}

const unknownPlaces = new Set<string>(); // 지도 좌표를 못 찾은 개최지 (빌드 로그에 경고)
const shortName = (title: string) => title.replace(/^(IEEE\/ACM|ACM\/IEEE|IEEE|ACM)\s+/, "");

function toSeries(raw: RawConference, group: DlGroup): DlSeries {
  const all = [...raw.confs].sort((a, b) => a.year - b.year);
  const years = [...new Set(all.map((c) => c.year))];
  const gap = years.length >= 2 ? years[years.length - 1] - years[years.length - 2] : 1;
  return {
    key: raw.conference_key,
    name: shortName(String(raw.title)),
    full: raw.description,
    group,
    interval: gap === 2 ? 2 : 1,
    editions: all
      .filter((c) => c.year >= KEEP_SINCE)
      .map((c) => {
        const tz = String(c.timezone ?? "AoE");
        const date = String(c.date ?? "TBD");
        const place = String(c.place ?? "");
        const { geo, unknown } = locate(place);
        for (const u of unknown) unknownPlaces.add(`${u} (${shortName(String(raw.title))} ${c.year})`);
        return {
          year: c.year,
          link: c.link,
          date,
          place,
          ...(geo.length ? { geo } : {}),
          ...parseConfDate(date, c.year),
          tz,
          items: newSubmissionItems(
            (c.timeline ?? []).map((t) => ({
              deadline: parseDeadline(String(t.deadline), tz),
              deadlineRaw: String(t.deadline),
              ...(t.abstract_deadline ? { abstract: parseDeadline(String(t.abstract_deadline), tz), abstractRaw: String(t.abstract_deadline) } : {}),
              ...(t.decision_deadline ? { decision: parseDay(String(t.decision_deadline)) } : {}),
              ...(t.comment ? { comment: String(t.comment) } : {}),
            })),
          ),
        };
      }),
  };
}

function build(fetched: RawConference[]): DlData {
  const byKey = new Map([...fetched, ...manualConferences].map((c) => [c.conference_key, c]));
  const series: DlSeries[] = [];
  const missing: string[] = [];
  for (const [group, keys] of Object.entries(dlConferences) as [DlGroup, string[]][]) {
    for (const key of keys) {
      const raw = byKey.get(key);
      if (raw) series.push(toSeries(raw, group));
      else missing.push(key);
    }
  }
  applyManualNotifications(series);
  if (unknownPlaces.size) console.warn(`! 지도 위치를 모르는 개최지 (src/data/places.ts 에 추가): ${[...unknownPlaces].join(", ")}`);
  return { source: SOURCE, fetchedAt: Date.now(), missing, series };
}

// 직접 확인한 결과 발표일을, CCF-Deadlines 에 결과 발표일이 없는 마감에만 채운다
function applyManualNotifications(series: DlSeries[]) {
  const DAY = 86400_000;
  const unused: string[] = [];
  for (const n of manualNotifications) {
    const ed = series.find((s) => s.key === n.key)?.editions.find((e) => e.year === n.year);
    const items = (ed?.items ?? []).filter((i) => {
      if (!n.deadline) return true;
      const d = parseDay(i.deadlineRaw);
      return d !== null && Math.abs(d - parseDay(n.deadline)!) <= 2 * DAY;
    });
    if (items.length === 0) unused.push(`${n.key} ${n.year}${n.deadline ? ` (${n.deadline})` : ""}`);
    for (const i of items) if (!i.decision) i.decision = parseDay(n.notification);
  }
  if (unused.length) console.warn(`! 직접 적은 결과 발표일 중 맞는 마감을 못 찾음: ${unused.join(", ")}`);
}

async function main() {
  try {
    const res = await fetch(SOURCE, { signal: AbortSignal.timeout(30_000) });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const parsed = yaml.load(await res.text()) as RawConference[];
    if (!Array.isArray(parsed) || parsed.length < 50) throw new Error("예상과 다른 데이터 형식");
    const data = build(parsed);
    writeFileSync(OUT, JSON.stringify(data));
    const items = data.series.reduce((n, s) => n + s.editions.length, 0);
    console.log(`✓ 학회 마감일: ${data.series.length}개 학회 (${items}개 회차)${data.missing.length ? ` · 데이터에 없음: ${data.missing.join(", ")}` : ""}`);
  } catch (e) {
    const msg = e instanceof Error ? e.message : String(e);
    if (existsSync(OUT) && (JSON.parse(readFileSync(OUT, "utf8")) as DlData).fetchedAt) {
      console.warn(`! 학회 마감일을 받아오지 못해 이전 데이터를 씁니다 (${msg})`);
      return;
    }
    const data = { ...build([]), fetchedAt: null, error: msg };
    data.missing = []; // 받아오기 실패라 '없음' 목록은 의미 없다
    writeFileSync(OUT, JSON.stringify(data));
    console.warn(`! 학회 마감일을 받아오지 못했습니다 (${msg}). 직접 관리하는 학회만 표시합니다.`);
  }
}

main();
