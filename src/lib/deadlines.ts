// 학회 마감일 데이터의 모양과 계산 함수.
// scripts/fetch-deadlines.ts 가 CCF-Deadlines 를 이 모양(DlData)으로 바꿔 저장하고,
// /deadlines 페이지(components/DeadlinesView)가 보는 시점 기준으로 D-day·예상 시기를 계산한다.
import type { DlGroup } from "@/data/deadlines";
import type { Region } from "@/data/places";

export interface DlItem {
  deadline: number | null; // 마감 시각 (UTC ms). 미정(TBD)이면 null
  deadlineRaw: string; // 학회가 공지한 시각 그대로 ("2026-11-16 23:59:59")
  abstract?: number | null;
  abstractRaw?: string;
  decision?: number | null; // 결과 발표일 (notification)
  comment?: string; // 트랙·라운드 설명
}

// 개최지 좌표 (빌드 때 src/lib/geo.ts 로 계산). 한 회차가 여러 곳에서 열리면 여러 개
export interface DlGeo {
  lat: number;
  lon: number;
  city: string; // 원문의 도시 이름 ("Montréal")
  cc: string; // 국가 코드
  country: string; // 한국어 나라 이름
  region: Region;
  approx: boolean; // 도시를 몰라 나라 가운데쯤에 찍은 위치
}

export interface DlEdition {
  year: number;
  link: string;
  date: string; // 개최일 원문 ("June 5-9, 2027")
  place: string;
  geo?: DlGeo[];
  start?: string; // 개최 시작일 (YYYY-MM-DD), 원문을 읽을 수 없으면 없음
  end?: string;
  tz: string;
  items: DlItem[];
}

export interface DlSeries {
  key: string;
  name: string;
  full: string;
  group: DlGroup;
  interval: number; // 개최 주기(년): 격년 학회는 2
  editions: DlEdition[]; // 연도 오름차순
}

export interface DlData {
  source: string;
  fetchedAt: number | null; // 데이터를 받아온 시각 (UTC ms)
  error?: string;
  missing: string[]; // 설정에는 있는데 데이터에 없는 key
  series: DlSeries[];
}

// ── 데이터 변환 (빌드 스크립트) ──────────────────────────────────────────

// 미국 서머타임(3월 둘째 일요일 ~ 11월 첫째 일요일)인지
function isUsDst(y: number, m: number, d: number): boolean {
  const nthSunday = (month: number, n: number) => {
    const first = new Date(Date.UTC(y, month - 1, 1)).getUTCDay();
    return 1 + ((7 - first) % 7) + 7 * (n - 1);
  };
  if (m < 3 || m > 11) return false;
  if (m > 3 && m < 11) return true;
  if (m === 3) return d >= nthSunday(3, 2);
  return d < nthSunday(11, 1);
}

// "2026-11-16 23:59:59" + 시간대("AoE", "UTC-8", "PT" ...) → UTC ms. 읽을 수 없으면 null
export function parseDeadline(raw: string | undefined, tz: string): number | null {
  const m = raw?.trim().match(/^(\d{4})-(\d{2})-(\d{2})[ T](\d{2}):(\d{2})(?::(\d{2}))?$/);
  if (!m) return null;
  const [y, mo, d, h, mi, s] = m.slice(1).map((v) => Number(v ?? 0));
  let offset = -12; // 모르는 시간대는 AoE 로 본다 (가장 늦은 시각이라 안전)
  const t = tz.trim().toUpperCase();
  if (t === "UTC" || t === "GMT") offset = 0;
  else if (t === "PT") offset = isUsDst(y, mo, d) ? -7 : -8;
  else {
    const z = t.match(/^UTC([+-])(\d{1,2})(?::?(\d{2}))?$/);
    if (z) offset = (z[1] === "-" ? -1 : 1) * (Number(z[2]) + Number(z[3] ?? 0) / 60);
  }
  return Date.UTC(y, mo - 1, d, h, mi, s) - offset * 3600_000;
}

// 결과 발표일처럼 '날짜'만 의미 있는 값: 공지된 날짜가 한국 시간으로도 같은 날로 보이도록 KST 정오로 읽는다
export function parseDay(raw: string | undefined): number | null {
  const m = raw?.trim().match(/^(\d{4}-\d{2}-\d{2})/);
  return m ? Date.parse(`${m[1]}T12:00:00+09:00`) : null;
}

const MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"];
const MONTH_RE = /\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s*(\d{1,2})(?!\d)/i;
const pad = (n: number) => String(n).padStart(2, "0");

// 개최일 원문 → 시작일·종료일. "June 29-July 1, 2026", "Dec. 2-7, 2026", "TBD" 등
export function parseConfDate(text: string, year: number): { start?: string; end?: string } {
  const s = MONTH_RE.exec(text);
  if (!s) return {};
  const sm = MONTHS.indexOf(s[1].toLowerCase()) + 1;
  const sd = Number(s[2]);
  const years = text.match(/\b(20\d{2})\b/g);
  const y = years ? Number(years[years.length - 1]) : year;
  const rest = text.slice(s.index + s[0].length);
  const e = rest.match(/^\s*[-–~]\s*(?:(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s*)?(\d{1,2})(?!\d)/i);
  const em = e?.[1] ? MONTHS.indexOf(e[1].toLowerCase()) + 1 : sm;
  const ed = e ? Number(e[2]) : sd;
  return { start: `${y}-${pad(sm)}-${pad(sd)}`, end: `${y}-${pad(em)}-${pad(ed)}` };
}

// ── 보는 시점 기준 계산 (페이지) ─────────────────────────────────────────

const DAY = 86400_000;
const KST_OFFSET = 9 * 3600_000;

// 한국 날짜 기준으로 며칠 남았는지 (오늘 마감이면 0)
export function daysLeft(ts: number, now: number): number {
  return Math.floor((ts + KST_OFFSET) / DAY) - Math.floor((now + KST_OFFSET) / DAY);
}

export const kstToday = (now: number) => new Date(now + KST_OFFSET).toISOString().slice(0, 10);

// 확정된 마감 중 아직 안 지난 것들 (가까운 순)
export function upcomingItems(s: DlSeries, now: number): { ed: DlEdition; item: DlItem }[] {
  return s.editions
    .flatMap((ed) => ed.items.map((item) => ({ ed, item })))
    .filter(({ item }) => item.deadline !== null && item.deadline > now)
    .sort((a, b) => a.item.deadline! - b.item.deadline!);
}

// 다음 마감이 아직 발표되지 않았을 때, 지난 마감일에 개최 주기를 더해 예상 시기를 만든다
// years: 기준 마감일에 더한 햇수 (표시할 때 공지 날짜의 연도에 더한다)
export function estimateNext(s: DlSeries, now: number): { at: number; years: number; base: DlEdition; baseItem: DlItem; next?: DlEdition } | null {
  const known = s.editions.filter((ed) => ed.items.some((i) => i.deadline !== null));
  const base = known[known.length - 1];
  if (!base) return null;
  const baseItem = base.items.filter((i) => i.deadline !== null).sort((a, b) => a.deadline! - b.deadline!)[0];
  const next = s.editions.find((ed) => ed.year > base.year);
  const shift = (years: number) => {
    const d = new Date(baseItem.deadline!);
    d.setUTCFullYear(d.getUTCFullYear() + years);
    return d.getTime();
  };
  let years = next ? next.year - base.year : s.interval;
  while (shift(years) <= now) years += s.interval;
  return { at: shift(years), years, base, baseItem, next };
}

// 공지 날짜 "2026-03-16 ..." 를 years 만큼 옮겨 "2027. 3/16" 으로
export function fmtRawDate(raw: string, years = 0): string {
  const m = raw.match(/^(\d{4})-(\d{2})-(\d{2})/);
  return m ? `${Number(m[1]) + years}. ${Number(m[2])}/${Number(m[3])}` : raw;
}

// 개최 예정(또는 진행 중)인 가장 가까운 회차
export function nextEdition(s: DlSeries, now: number): DlEdition | undefined {
  const today = kstToday(now);
  const thisYear = Number(today.slice(0, 4));
  return s.editions.find((ed) => (ed.end ? ed.end >= today : ed.year >= thisYear));
}

// ── 타임라인용: 한 회차의 마감 → 결과 발표 → 개최 ─────────────────────────

export interface DlCycle {
  id: string; // `${학회 key}:${연도}`
  s: DlSeries;
  year: number;
  link?: string;
  deadline?: { at: number; estimate: boolean; comment?: string };
  notif?: { at: number; estimate: boolean };
  conf?: { from: number; to: number; place: string; estimate: boolean; geo?: DlGeo[] };
}

const kstMidnight = (ymd: string) => Date.parse(`${ymd}T00:00:00+09:00`);
const shiftYears = (ts: number, years: number) => {
  const d = new Date(ts);
  d.setUTCFullYear(d.getUTCFullYear() + years);
  return d.getTime();
};
const confOf = (ed: DlEdition) =>
  ed.start && ed.end
    ? { from: kstMidnight(ed.start), to: kstMidnight(ed.end) + DAY - 1, place: ed.place, estimate: false, geo: ed.geo }
    : undefined;

// year 보다 앞선 회차 중 가장 최근의 '마감 → 결과' 간격 (ms)
function prevGap(s: DlSeries, year: number): number | undefined {
  const prev = [...s.editions].reverse().find((e) => e.year < year && e.items.some((i) => i.decision && i.deadline));
  const pi = prev?.items.find((i) => i.decision && i.deadline);
  return pi ? pi.decision! - pi.deadline! : undefined;
}

// 결과 발표일: 공지된 날이 있으면 그 날, 없으면 지난 회차의 '마감 → 결과' 간격으로 짐작
function notifFor(s: DlSeries, ed: DlEdition, item: DlItem): DlCycle["notif"] {
  if (item.decision) return { at: item.decision, estimate: false };
  if (item.deadline === null) return undefined;
  const gap = prevGap(s, ed.year);
  return gap !== undefined ? { at: item.deadline + gap, estimate: true } : undefined;
}

// 학회 하나의 '지금부터' 회차들: 다음 마감 회차(확정 또는 예상) + 마감은 지났지만 결과·개최가 남은 회차
export function cyclesOf(s: DlSeries, now: number): DlCycle[] {
  const out: DlCycle[] = [];
  const up = upcomingItems(s, now)[0];
  if (up) {
    out.push({
      id: `${s.key}:${up.ed.year}`,
      s,
      year: up.ed.year,
      link: up.ed.link,
      deadline: { at: up.item.deadline!, estimate: false, comment: up.item.comment },
      notif: notifFor(s, up.ed, up.item),
      conf: confOf(up.ed),
    });
  } else {
    const est = estimateNext(s, now);
    if (est) {
      const year = est.base.year + est.years;
      const ed = s.editions.find((e) => e.year === year);
      const baseConf = confOf(est.base);
      out.push({
        id: `${s.key}:${year}`,
        s,
        year,
        link: (ed ?? est.base).link,
        deadline: { at: est.at, estimate: true },
        notif: est.baseItem.decision
          ? { at: shiftYears(est.baseItem.decision, est.years), estimate: true }
          : (() => {
              const gap = prevGap(s, est.base.year + 1);
              return gap !== undefined ? { at: est.at + gap, estimate: true } : undefined;
            })(),
        conf:
          (ed && confOf(ed)) ??
          (baseConf && { from: shiftYears(baseConf.from, est.years), to: shiftYears(baseConf.to, est.years), place: "", estimate: true }),
      });
    }
  }
  for (const ed of s.editions) {
    if (out.some((c) => c.year === ed.year)) continue;
    const conf = confOf(ed);
    // 아직 안 나온 결과가 있으면 그것, 모두 나왔으면 마지막 결과일 (안내 줄에 '결과 발표됨'으로 표시)
    const all = ed.items
      .map((i) => notifFor(s, ed, i))
      .filter((n): n is NonNullable<typeof n> => !!n)
      .sort((a, b) => a.at - b.at);
    const notif = all.find((n) => n.at > now) ?? all[all.length - 1];
    const confLeft = conf && conf.to >= now ? conf : undefined;
    if (confLeft || (notif && notif.at > now)) out.push({ id: `${s.key}:${ed.year}`, s, year: ed.year, link: ed.link, notif, conf: confLeft });
  }
  return out;
}

// ── 표시 형식 ────────────────────────────────────────────────────────────

const kstFmt = new Intl.DateTimeFormat("ko-KR", {
  timeZone: "Asia/Seoul",
  year: "numeric",
  month: "numeric",
  day: "numeric",
  weekday: "short",
  hour: "2-digit",
  minute: "2-digit",
  hourCycle: "h23",
});

function kstParts(ts: number) {
  const p = Object.fromEntries(kstFmt.formatToParts(new Date(ts)).map((x) => [x.type, x.value]));
  return { y: p.year, m: p.month, d: p.day, w: p.weekday, hm: `${p.hour}:${p.minute}` };
}

// "11/17 (화) 20:59" — 올해가 아니면 연도도 붙인다
export function fmtKst(ts: number, now: number, withTime = true): string {
  const p = kstParts(ts);
  const yr = p.y !== kstParts(now).y ? `${p.y}. ` : "";
  return `${yr}${p.m}/${p.d} (${p.w})${withTime ? ` ${p.hm}` : ""}`;
}

// 목록용 짧은 날짜: "12/05(토) 20:59". 올해가 아니면 "2027/03/06(토)". 예상 날짜는 요일 없이
export function fmtSlash(ts: number, now: number, withTime = true, withDay = true): string {
  const p = kstParts(ts);
  const yr = p.y !== kstParts(now).y ? `${p.y}/` : "";
  return `${yr}${p.m.padStart(2, "0")}/${p.d.padStart(2, "0")}${withDay ? `(${p.w})` : ""}${withTime ? ` ${p.hm}` : ""}`;
}

// 학회가 공지한 원래 시각: "11/16 23:59 AoE"
export function fmtRaw(raw: string, tz: string): string {
  const m = raw.match(/^\d{4}-(\d{2})-(\d{2})[ T](\d{2}):(\d{2})/);
  return m ? `${Number(m[1])}/${Number(m[2])} ${m[3]}:${m[4]} ${tz}` : raw;
}

// "2027-06-05" ~ "2027-06-09" → "2027.06.05 – 06.09"
export function fmtRange(start?: string, end?: string): string | null {
  if (!start) return null;
  const s = start.replace(/-/g, ".");
  if (!end || end === start) return s;
  const e = end.slice(0, 4) === start.slice(0, 4) ? end.slice(5).replace("-", ".") : end.replace(/-/g, ".");
  return `${s} – ${e}`;
}
