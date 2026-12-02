// 학회 마감일·개최일을 CCF-Deadlines 에서 받아 src/data/deadlines.generated.json 으로 저장한다.
//   빌드(npm run build)·개발 서버(npm run dev) 시작 때 자동 실행. 이 파일은 git 에 올리지 않는다.
// - 출처: https://ccfddl.com/conference/allconf.yml (https://github.com/ccfddl/ccf-deadlines, MIT, 무료·키 없음)
// - 보여 줄 학회 목록과 직접 관리하는 학회(ISLPED)는 src/data/deadlines.ts
// - 받아오기에 실패해도 빌드는 멈추지 않는다: 이전 파일이 있으면 그대로 두고, 없으면 직접 관리하는 학회만 저장한다.
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import yaml from "js-yaml";
import { dlConferences, manualConferences, manualNotifications, type DlGroup, type RawConference } from "@/data/deadlines";
import { parseConfDate, parseDay, parseDeadline, type DlData, type DlSeries } from "@/lib/deadlines";
import { locate } from "@/lib/geo";

const SOURCE = "https://ccfddl.com/conference/allconf.yml";
const OUT = join(resolve(__dirname, ".."), "src", "data", "deadlines.generated.json");
const KEEP_SINCE = new Date().getUTCFullYear() - 2; // 예상 시기 계산용으로 지난 회차도 조금 남긴다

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
          items: (c.timeline ?? []).map((t) => ({
            deadline: parseDeadline(String(t.deadline), tz),
            deadlineRaw: String(t.deadline),
            ...(t.abstract_deadline ? { abstract: parseDeadline(String(t.abstract_deadline), tz), abstractRaw: String(t.abstract_deadline) } : {}),
            ...(t.decision_deadline ? { decision: parseDay(String(t.decision_deadline)) } : {}),
            ...(t.comment ? { comment: String(t.comment) } : {}),
          })),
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
