"use client";
// /deadlines 맨 위의 타임라인: 이번 달부터 12개월.
// 구역: 마감(◆, 축 위) · 결과 발표(●) · 개최 기간(막대). 점선 아이콘은 아직 발표되지 않아 지난 회차로 짐작한 날짜.
// 학회에 마우스를 올리면(모바일은 한 번 탭) 그 회차의 마감·결과·개최만 진하게 보이고, 세로 안내선과 위쪽 안내 줄에 날짜가 나온다.
// 그 회차의 결과가 아직 안 나왔다면, 결과 발표 뒤에 마감인 학회(떨어지면 이어서 낼 수 있는 곳)의 마감도 진하게 보인다.
// 좌표는 % 로 두고, 라벨이 겹치지 않도록 줄(lane)을 나누는 계산만 기준 폭(BASE_W px)으로 한다.
import { useState } from "react";
import TierTag from "@/components/TierTag";
import { dlGroups, type DlGroup } from "@/data/deadlines";
import { cyclesOf, daysLeft, fmtKst, kstToday, type DlCycle, type DlSeries } from "@/lib/deadlines";

const BASE_W = 820; // 차트 부분 기준 폭
const GUTTER = 40; // 왼쪽 구역 이름 칸
const LANE = 20;
const TOP_PAD = 22;
const AXIS_H = 24;
const ZONE_GAP = 6;
const MONTHS = 12;
const charW = 6.4; // 11px 글꼴 기준 대략적인 글자 폭
const DIM = 0.12;

const colorOf = Object.fromEntries(dlGroups.map((g) => [g.id, g.text])) as Record<DlGroup, string>;
const bgOf = Object.fromEntries(dlGroups.map((g) => [g.id, g.bg])) as Record<DlGroup, string>;
const kstMidnight = (ymd: string) => Date.parse(`${ymd}T00:00:00+09:00`);

// 겹치지 않게 줄 번호를 붙인다 (구간 [a, b] px 기준, 왼쪽부터 채움)
function assignLanes<T>(items: T[], span: (t: T) => [number, number]): { item: T; lane: number }[] {
  const ends: number[] = [];
  return items
    .map((item) => ({ item, sp: span(item) }))
    .sort((p, q) => p.sp[0] - q.sp[0])
    .map(({ item, sp }) => {
      let lane = ends.findIndex((e) => e < sp[0]);
      if (lane === -1) lane = ends.length;
      ends[lane] = sp[1];
      return { item, lane };
    });
}

const lanesOf = (xs: { lane: number }[]) => Math.max(1, ...xs.map((x) => x.lane + 1));

function Marker({ shape, color, estimate }: { shape: "diamond" | "circle"; color: string; estimate: boolean }) {
  const base = shape === "diamond" ? "w-2 h-2 rotate-45" : "w-2 h-2 rounded-full";
  return <span className={`${base} shrink-0 inline-block`} style={estimate ? { border: `1px dashed ${color}` } : { backgroundColor: color }} />;
}

function Legend() {
  const c = "var(--text-secondary)";
  return (
    <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs" style={{ color: c }}>
      <span className="inline-flex items-center gap-1"><Marker shape="diamond" color={c} estimate={false} /> 마감</span>
      <span className="inline-flex items-center gap-1"><Marker shape="circle" color={c} estimate={false} /> 결과 발표</span>
      <span className="inline-flex items-center gap-1">
        <span className="w-4 h-2 rounded-sm inline-block" style={{ backgroundColor: c, opacity: 0.55 }} /> 개최
      </span>
      <span className="inline-flex items-center gap-1">
        <Marker shape="diamond" color={c} estimate /> <Marker shape="circle" color={c} estimate /> 예상(미발표)
      </span>
      <span className="inline-flex items-center gap-1">
        <span className="w-px h-3 inline-block" style={{ backgroundColor: "#ef4444" }} /> 오늘
      </span>
    </div>
  );
}

// 마우스를 올린 회차의 일정(첫 줄)과, 결과 발표 뒤에 낼 수 있는 학회 수(둘째 줄)
function CycleInfo({ c, now, nextCount }: { c: DlCycle | undefined; now: number; nextCount: number }) {
  if (!c)
    return (
      <div style={{ color: "var(--text-muted)" }}>
        <div>학회에 마우스를 올리면(모바일은 탭) 그 회차의 마감 → 결과 발표 → 개최 일정만 진하게 보입니다.</div>
        <div>결과 발표 뒤에 마감인 학회(떨어지면 이어서 낼 수 있는 곳)도 함께 진하게 보입니다.</div>
      </div>
    );
  const d = (at: number, est: boolean, time = false) =>
    `${est ? "~" : ""}${fmtKst(at, now, time)}${est ? " (예상)" : ""}`;
  const parts: string[] = [];
  if (c.deadline) parts.push(`마감 ${d(c.deadline.at, c.deadline.estimate, !c.deadline.estimate)}${c.deadline.estimate ? "" : ` · D-${Math.max(daysLeft(c.deadline.at, now), 0)}`}`);
  else parts.push("마감 지남");
  parts.push(
    !c.notif
      ? "결과 발표일 정보 없음"
      : c.notif.at <= now
        ? `결과 발표됨 (${fmtKst(c.notif.at, now, false)})`
        : `결과 ${d(c.notif.at, c.notif.estimate)}`,
  );
  if (c.conf) {
    const s = new Date(c.conf.from + 9 * 3600_000).toISOString().slice(0, 10);
    const e = new Date(c.conf.to + 9 * 3600_000).toISOString().slice(0, 10);
    parts.push(`개최 ${c.conf.estimate ? "~" : ""}${s.replace(/-/g, ".")} – ${e.slice(5).replace("-", ".")}${c.conf.estimate ? " (예상)" : ""}${c.conf.place ? ` · ${c.conf.place}` : ""}`);
  } else parts.push("개최일 정보 없음");

  let next: React.ReactNode = null;
  if (c.notif && c.notif.at > now) {
    const day = fmtKst(c.notif.at, now, false);
    const when = c.notif.estimate ? `~${day.replace(/\)$/, ", 예상)")}` : day;
    next =
      nextCount > 0 ? (
        <>
          결과 발표 {when} 뒤에 마감인 학회 <strong style={{ color: "var(--text-primary)" }}>{nextCount}곳</strong>도 진하게 표시 — 떨어지면 이어서 낼 수 있는 곳
        </>
      ) : (
        <>결과 발표 {when} 뒤로는 타임라인 안에 마감인 학회가 없습니다</>
      );
  } else if (!c.notif) next = "결과 발표일을 몰라 이어서 낼 수 있는 학회는 표시하지 않습니다";

  return (
    <div>
      <div>
        <strong style={{ color: colorOf[c.s.group] }}>
          {c.s.name} {c.year}
        </strong>{" "}
        <TierTag k={c.s.key} />
        <span style={{ color: "var(--text-secondary)" }}> &nbsp;{parts.join("  →  ")}</span>
      </div>
      {next && <div style={{ color: "var(--text-secondary)" }}>↳ {next}</div>}
    </div>
  );
}

export default function DeadlineTimeline({ series, now, switcher }: { series: DlSeries[]; now: number; switcher?: React.ReactNode }) {
  const [hover, setHover] = useState<string | null>(null);

  const today = kstToday(now);
  const [ty, tm] = today.split("-").map(Number);
  const monthStart = (i: number) => {
    const y = ty + Math.floor((tm - 1 + i) / 12);
    const m = ((tm - 1 + i) % 12) + 1;
    return { y, m, ts: kstMidnight(`${y}-${String(m).padStart(2, "0")}-01`) };
  };
  const start = monthStart(0).ts;
  const end = monthStart(MONTHS).ts;
  const px = (ts: number) => ((Math.min(Math.max(ts, start), end) - start) / (end - start)) * BASE_W;
  const pct = (p: number) => `${(p / BASE_W) * 100}%`;

  const cycles = series.flatMap((s) => cyclesOf(s, now));
  const inWin = (at: number) => at > now && at < end;
  const dls = cycles.filter((c) => c.deadline && inWin(c.deadline.at));
  const nts = cycles.filter((c) => c.notif && inWin(c.notif.at));
  const cfs = cycles.filter((c) => c.conf && c.conf.to >= now && c.conf.from < end);

  const label = (c: DlCycle) => c.s.name.length * charW;
  const dlL = assignLanes(dls, (c) => [px(c.deadline!.at) - 6, px(c.deadline!.at) + 12 + label(c)]);
  const ntL = assignLanes(nts, (c) => [px(c.notif!.at) - 6, px(c.notif!.at) + 12 + label(c)]);
  const cfL = assignLanes(cfs, (c) => [px(c.conf!.from), Math.max(px(c.conf!.to), px(c.conf!.from) + 4) + 6 + label(c)]);
  const nDl = lanesOf(dlL);
  const nNt = lanesOf(ntL);
  const nCf = lanesOf(cfL);

  const axisY = TOP_PAD + nDl * LANE + 4;
  const ntY = axisY + AXIS_H + 4; // 결과 구역 시작
  const cfTop = ntY + nNt * LANE + ZONE_GAP; // 개최 구역 경계선
  const cfY = cfTop + 4;
  const height = cfY + nCf * LANE + 6;

  const active = cycles.find((c) => c.id === hover);
  const op = (c: DlCycle) => (active && active.id !== c.id ? DIM : 1);
  // 결과가 아직 안 나온 회차라면, 그 결과 발표 뒤에 마감인 다른 학회 = 떨어지면 이어서 낼 수 있는 곳
  const after = active?.notif && active.notif.at > now ? active.notif.at : undefined;
  const isNext = (c: DlCycle) => after !== undefined && c.id !== active?.id && !!c.deadline && c.deadline.at > after;
  const nextCount = dls.filter(isNext).length;
  const touch = () => typeof window !== "undefined" && window.matchMedia("(hover: none)").matches;
  const handlers = (c: DlCycle) => ({
    onMouseEnter: () => setHover(c.id),
    onMouseLeave: () => setHover(null),
    onFocus: () => setHover(c.id),
    onBlur: () => setHover(null),
    // 터치 화면: 첫 탭은 강조만, 두 번째 탭에 학회 사이트로 이동
    onClick: (e: React.MouseEvent) => {
      if (touch() && hover !== c.id) {
        e.preventDefault();
        setHover(c.id);
      }
    },
  });
  const linkCls = "absolute flex items-center gap-1 whitespace-nowrap text-[11px] leading-none transition-opacity";

  // 마우스를 올린 회차의 세로 안내선
  const guides: { x: number; key: string }[] = [];
  if (active) {
    if (active.deadline && inWin(active.deadline.at)) guides.push({ key: "d", x: px(active.deadline.at) });
    if (active.notif && inWin(active.notif.at)) guides.push({ key: "n", x: px(active.notif.at) });
    if (active.conf && active.conf.to >= now && active.conf.from < end) guides.push({ key: "c", x: px(active.conf.from) });
  }

  return (
    <section className="mb-2">
      <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
        <div className="flex items-center gap-3">
          {switcher ?? (
            <h2 className="text-base font-bold" style={{ color: "var(--text-primary)" }}>
              Timeline
            </h2>
          )}
          <span className="text-xs" style={{ color: "var(--text-muted)" }}>
            앞으로 12개월
          </span>
        </div>
        <Legend />
      </div>
      {/* 높이를 미리 잡아 둔다: 안내 줄 높이가 바뀌어 타임라인이 움직이면 마우스가 항목에서 벗어나 깜빡인다 */}
      <div className="text-xs mb-2 min-h-[3.25em] sm:min-h-[4.875em] leading-relaxed flex flex-col justify-end">
        <CycleInfo c={active} now={now} nextCount={nextCount} />
      </div>

      <div className="overflow-x-auto -mx-4 px-4 pb-1">
        <div className="flex border" style={{ minWidth: BASE_W + GUTTER, height, borderColor: "var(--border)", backgroundColor: "var(--bg-card)" }}>
          {/* 구역 이름 */}
          <div className="relative shrink-0 border-r" style={{ width: GUTTER, borderColor: "var(--border)" }}>
            <div className="absolute left-0 right-0" style={{ top: axisY, height: AXIS_H, backgroundColor: "var(--bg-secondary)" }} />
            {[
              ["마감", (TOP_PAD + axisY) / 2 - 7],
              ["결과", ntY + (nNt * LANE) / 2 - 7],
              ["개최", cfY + (nCf * LANE) / 2 - 7],
            ].map(([t, y]) => (
              <span key={t} className="absolute inset-x-0 text-center text-[11px] font-semibold" style={{ top: y as number, color: "var(--text-secondary)" }}>
                {t}
              </span>
            ))}
          </div>

          <div className="relative flex-1" onMouseLeave={() => setHover(null)}>
            {/* 축 띠 (월 이름보다 먼저 그려야 글자가 가려지지 않는다) */}
            <div className="absolute left-0 right-0" style={{ top: axisY, height: AXIS_H, backgroundColor: "var(--bg-secondary)" }} />
            <div className="absolute left-0 right-0 border-t" style={{ top: axisY, borderColor: "var(--border)" }} />
            <div className="absolute left-0 right-0 border-t" style={{ top: axisY + AXIS_H, borderColor: "var(--border)" }} />
            <div className="absolute left-0 right-0 border-t border-dashed" style={{ top: cfTop, borderColor: "var(--border)" }} />

            {/* 월 구분선 · 월 이름 */}
            {Array.from({ length: MONTHS }, (_, i) => {
              const m = monthStart(i);
              const x = px(m.ts);
              return (
                <div key={i}>
                  {i > 0 && <div className="absolute top-0 bottom-0 border-l" style={{ left: pct(x), borderColor: "var(--border)" }} />}
                  <div
                    className="absolute text-[11px] font-medium whitespace-nowrap"
                    style={{ left: pct((x + px(monthStart(i + 1).ts)) / 2), top: axisY + 5, transform: "translateX(-50%)", color: "var(--text-muted)" }}
                  >
                    {i === 0 || m.m === 1 ? `${m.y}.${m.m}` : `${m.m}월`}
                  </div>
                </div>
              );
            })}

            {/* 오늘 */}
            <div className="absolute top-0 bottom-0" style={{ left: pct(px(now)), borderLeft: "1.5px solid #ef4444" }} />
            <span className="absolute text-[10px] font-semibold whitespace-nowrap" style={{ left: `calc(${pct(px(now))} + 4px)`, top: 4, color: "#ef4444" }}>
              오늘 {Number(today.slice(5, 7))}/{Number(today.slice(8))}
            </span>

            {/* 마우스를 올린 회차의 안내선 */}
            {active &&
              guides.map((g) => (
                <div key={g.key} className="absolute top-0 bottom-0 border-l border-dashed pointer-events-none" style={{ left: pct(g.x), borderColor: colorOf[active.s.group] }} />
              ))}

            {/* 결과 발표 뒤 구간: 이 구간의 마감은 떨어진 뒤에도 낼 수 있다 */}
            {active && after !== undefined && inWin(after) && (
              <>
                <div className="absolute right-0 top-0 pointer-events-none" style={{ left: pct(px(after)), height: axisY, backgroundColor: bgOf[active.s.group], opacity: 0.55 }} />
                {px(after) < BASE_W - 100 && (
                  <span
                    className="absolute text-[10px] font-semibold whitespace-nowrap pointer-events-none"
                    // '오늘' 글자와 겹치지 않게 오른쪽으로 비킨다
                    style={{ left: `calc(${pct(Math.max(px(after), px(now) + 56))} + 4px)`, top: 4, color: colorOf[active.s.group] }}
                  >
                    결과 발표 뒤 마감 →
                  </span>
                )}
              </>
            )}

            {/* 마감 */}
            {dlL.map(({ item: c, lane }) => {
              const x = px(c.deadline!.at);
              const y = TOP_PAD + (nDl - 1 - lane) * LANE;
              const col = colorOf[c.s.group];
              return (
                <div key={`d-${c.id}`} className="transition-opacity" style={{ opacity: isNext(c) ? 1 : op(c) }}>
                  <div className="absolute border-l" style={{ left: pct(x), top: y + 10, height: axisY - y - 10, borderColor: col, opacity: 0.35 }} />
                  <a
                    href={c.link}
                    target="_blank"
                    rel="noopener noreferrer"
                    {...handlers(c)}
                    className={linkCls}
                    style={{ left: `calc(${pct(x)} - 4px)`, top: y + 2, color: c.deadline!.estimate ? "var(--text-muted)" : "var(--text-primary)" }}
                  >
                    <Marker shape="diamond" color={col} estimate={c.deadline!.estimate} />
                    <span className={c.deadline!.estimate && hover !== c.id ? "" : "font-medium"}>{c.s.name}</span>
                  </a>
                </div>
              );
            })}

            {/* 결과 발표 */}
            {ntL.map(({ item: c, lane }) => {
              const x = px(c.notif!.at);
              const y = ntY + lane * LANE;
              const col = colorOf[c.s.group];
              return (
                <a
                  key={`n-${c.id}`}
                  href={c.link}
                  target="_blank"
                  rel="noopener noreferrer"
                  {...handlers(c)}
                  className={linkCls}
                  style={{ left: `calc(${pct(x)} - 4px)`, top: y + 2, opacity: op(c), color: c.notif!.estimate ? "var(--text-muted)" : "var(--text-secondary)" }}
                >
                  <Marker shape="circle" color={col} estimate={c.notif!.estimate} />
                  <span className={hover === c.id ? "font-medium" : ""}>{c.s.name}</span>
                </a>
              );
            })}

            {/* 개최 */}
            {cfL.map(({ item: c, lane }) => {
              const x1 = px(c.conf!.from);
              const w = Math.max(px(c.conf!.to) - x1, 4);
              const y = cfY + lane * LANE;
              const col = colorOf[c.s.group];
              return (
                <a
                  key={`c-${c.id}`}
                  href={c.link}
                  target="_blank"
                  rel="noopener noreferrer"
                  {...handlers(c)}
                  className={linkCls}
                  style={{ left: pct(x1), top: y + 2, opacity: op(c), color: c.conf!.estimate ? "var(--text-muted)" : "var(--text-secondary)" }}
                >
                  <span
                    className="h-2 rounded-sm shrink-0"
                    style={{ width: w, ...(c.conf!.estimate ? { border: `1px dashed ${col}` } : { backgroundColor: col, opacity: 0.6 }) }}
                  />
                  <span className={hover === c.id ? "font-medium" : ""}>{c.s.name}</span>
                </a>
              );
            })}
          </div>
        </div>
      </div>
      <p className="text-[11px] mt-1" style={{ color: "var(--text-muted)" }}>
        항목을 누르면 학회 사이트로 이동합니다. 마감은 학회마다 다음 마감 하나만, 결과 발표일이 공지되지 않은 학회는 지난 회차 간격으로 짐작해 점선으로 표시합니다.
        &lsquo;결과 발표 뒤 마감&rsquo;은 위에서 고른 분야·등급 안에서만 찾습니다.
      </p>
    </section>
  );
}
