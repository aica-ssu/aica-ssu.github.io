"use client";
// /deadlines 페이지의 목록. D-day 와 '아직 발표 안 된 마감'의 예상 시기는 보는 시점 기준으로 브라우저에서 계산한다.
import { useEffect, useState } from "react";
import dynamic from "next/dynamic";
import DeadlineTimeline from "@/components/DeadlineTimeline";
import TierTag from "@/components/TierTag";
import { dlGroups, dlTiers, tierOf, type DlGroup, type DlTier } from "@/data/deadlines";
import {
  daysLeft,
  estimateNext,
  fmtKst,
  fmtRange,
  fmtRaw,
  fmtSlash,
  kstToday,
  nextEdition,
  upcomingItems,
  type DlData,
  type DlEdition,
  type DlItem,
  type DlSeries,
} from "@/lib/deadlines";

type Tab = "deadline" | "conference";
type View = "timeline" | "map";

// 지도는 Map 을 눌렀을 때만 불러온다 (d3-geo · 세계지도 데이터)
const DeadlineMap = dynamic(() => import("@/components/DeadlineMap"), {
  ssr: false,
  loading: () => <div className="h-[420px] flex items-center justify-center text-sm" style={{ color: "var(--text-muted)" }}>지도를 불러오는 중…</div>,
});
const groupOf = Object.fromEntries(dlGroups.map((g) => [g.id, g])) as Record<DlGroup, (typeof dlGroups)[number]>;

function GroupTag({ g }: { g: DlGroup }) {
  const c = groupOf[g];
  return (
    <span className="text-[10px] font-medium px-1.5 py-0.5 whitespace-nowrap" style={{ backgroundColor: c.bg, color: c.text }}>
      {c.label}
    </span>
  );
}

function DayBadge({ days, approx, label }: { days: number; approx?: boolean; label?: string }) {
  const color = approx ? "var(--text-muted)" : days <= 7 ? "#ef4444" : days <= 30 ? "#f59e0b" : "var(--text-secondary)";
  return (
    <span className="font-mono text-sm font-bold whitespace-nowrap" style={{ color }}>
      {label ?? `${approx ? "~" : ""}${days <= 0 ? "D-day" : `D-${days}`}`}
    </span>
  );
}

function Row({ badge, children }: { badge: React.ReactNode; children: React.ReactNode }) {
  return (
    <li className="flex gap-4 py-2 border-b" style={{ borderColor: "var(--border)" }}>
      <div className="hidden sm:block w-20 shrink-0 pt-0.5">{badge}</div>
      <div className="flex-1 min-w-0 text-sm">
        {/* 모바일: D-day 를 오른쪽 위에 띄워 날짜 줄이 폭을 다 쓰게 */}
        <div className="sm:hidden float-right ml-2">{badge}</div>
        {children}
      </div>
    </li>
  );
}

function Title({ s, ed, year, note }: { s: DlSeries; ed?: DlEdition; year: number; note?: string }) {
  // 개최일·개최지는 학회 이름에 마우스를 올리면 보인다 (마감일 순 목록을 짧게)
  const venue = ed && [fmtRange(ed.start, ed.end) ?? ed.date, ed.place].filter(Boolean).join(" · ");
  return (
    <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
      <a href={ed?.link} target="_blank" rel="noopener noreferrer" title={venue ? `${s.full}\n${venue}` : s.full} className="font-semibold hover:underline" style={{ color: "var(--text-primary)" }}>
        {s.name} {year}
      </a>
      <GroupTag g={s.group} />
      <TierTag k={s.key} />
      {note && (
        <span className="text-xs truncate max-w-full sm:max-w-[26rem]" title={note} style={{ color: "var(--text-muted)" }}>
          {note}
        </span>
      )}
    </div>
  );
}

const Muted = ({ children }: { children: React.ReactNode }) => <div className="text-xs mt-0.5" style={{ color: "var(--text-muted)" }}>{children}</div>;

// 마감 한 줄: "Abstract: 11/28(토) 20:59 · Paper: 12/05(토) 20:59 · Accept. Noti.: 2027/03/06(토)" (시각은 KST)
function Dates({ children }: { children: React.ReactNode }) {
  return <div className="mt-0.5 flex flex-wrap gap-x-3 gap-y-0.5 text-xs sm:text-sm">{children}</div>;
}

function DateItem({ label, children, muted, title }: { label: string; children: React.ReactNode; muted?: boolean; title?: string }) {
  return (
    <span className="whitespace-nowrap" title={title} style={{ color: muted ? "var(--text-muted)" : "var(--text-secondary)" }}>
      <span style={{ color: "var(--text-muted)" }}>{label}:</span> {children}
    </span>
  );
}

function DeadlineLine({ item, ed, now, later }: { item: DlItem; ed: DlEdition; now: number; later: { item: DlItem; ed: DlEdition }[] }) {
  return (
    <Dates>
      {item.abstract && (
        // 초록 마감이 지났으면 흐리게 지운다
        <DateItem label="Abstract" muted={item.abstract <= now} title={item.abstractRaw && fmtRaw(item.abstractRaw, ed.tz)}>
          <span className={item.abstract <= now ? "line-through" : ""}>{fmtSlash(item.abstract, now)}</span>
        </DateItem>
      )}
      <DateItem label="Paper" title={fmtRaw(item.deadlineRaw, ed.tz)}>
        <strong style={{ color: "var(--text-primary)" }}>{fmtSlash(item.deadline!, now)}</strong>
      </DateItem>
      {item.decision && <DateItem label="Accept. Noti.">{fmtSlash(item.decision, now, false)}</DateItem>}
      {later.length > 0 && (
        <DateItem label="Next" muted title={later.map((l) => l.item.comment ?? `${l.ed.year}`).join(", ")}>
          {later.map((l) => fmtSlash(l.item.deadline!, now, false)).join(", ")}
        </DateItem>
      )}
    </Dates>
  );
}

const Empty = ({ children }: { children: React.ReactNode }) => (
  <p className="text-sm py-4" style={{ color: "var(--text-muted)" }}>{children}</p>
);

function SectionHead({ title }: { title: string }) {
  return (
    <h2 className="text-base font-bold mt-10 mb-1 pb-1 border-b" style={{ color: "var(--text-primary)", borderColor: "var(--border)" }}>
      {title}
    </h2>
  );
}

function DeadlineTab({ series, now }: { series: DlSeries[]; now: number }) {
  const confirmed = series
    .map((s) => ({ s, up: upcomingItems(s, now) }))
    .filter((r) => r.up.length > 0)
    .sort((a, b) => a.up[0].item.deadline! - b.up[0].item.deadline!);
  const done = new Set(confirmed.map((r) => r.s.key));
  const estimated = series
    .filter((s) => !done.has(s.key))
    .map((s) => ({ s, est: estimateNext(s, now) }))
    .sort((a, b) => (a.est?.at ?? Infinity) - (b.est?.at ?? Infinity));

  return (
    <>
      <SectionHead title="다가오는 마감" />
      {confirmed.length === 0 && <Empty>발표된 마감일이 없습니다.</Empty>}
      <ul>
        {confirmed.map(({ s, up }) => {
          const { ed, item } = up[0];
          const later = up.slice(1);
          return (
            <Row key={s.key} badge={<DayBadge days={daysLeft(item.deadline!, now)} />}>
              <Title s={s} ed={ed} year={ed.year} note={item.comment} />
              <DeadlineLine item={item} ed={ed} now={now} later={later} />
            </Row>
          );
        })}
      </ul>

      <SectionHead title="아직 발표 안 됨" />
      <ul>
        {estimated.map(({ s, est }) => {
          if (!est) {
            const ed = s.editions[s.editions.length - 1];
            return (
              <Row key={s.key} badge={<DayBadge days={0} approx label="미정" />}>
                <Title s={s} ed={ed} year={ed?.year ?? 0} />
              </Row>
            );
          }
          const year = est.next?.year ?? est.base.year + s.interval;
          return (
            <Row key={s.key} badge={<DayBadge days={daysLeft(est.at, now)} approx />}>
              <Title s={s} ed={est.next ?? est.base} year={year} />
              <Dates>
                <DateItem label="Paper" title={`${s.name} ${est.base.year} 마감으로 짐작한 시기`}>
                  ~{fmtSlash(est.at, now, false, false)} <span style={{ color: "var(--text-muted)" }}>(est. from {est.base.year})</span>
                </DateItem>
              </Dates>
            </Row>
          );
        })}
      </ul>
    </>
  );
}

function ConferenceTab({ series, now }: { series: DlSeries[]; now: number }) {
  const today = kstToday(now);
  const rows = series
    .map((s) => ({ s, ed: nextEdition(s, now) }))
    .filter((r): r is { s: DlSeries; ed: DlEdition } => !!r.ed)
    .sort((a, b) => (a.ed.start ?? `${a.ed.year}-12-31`).localeCompare(b.ed.start ?? `${b.ed.year}-12-31`));

  return (
    <>
      <div className="mt-6" />
      {rows.length === 0 && <Empty>예정된 학회가 없습니다.</Empty>}
      <ul>
        {rows.map(({ s, ed }) => {
          const ongoing = !!ed.start && ed.start <= today;
          const startTs = ed.start ? Date.parse(`${ed.start}T00:00:00+09:00`) : null;
          const dls = ed.items.filter((i) => i.deadline !== null).map((i) => i.deadline!);
          const nextDl = dls.filter((d) => d > now).sort((a, b) => a - b)[0];
          return (
            <Row
              key={s.key}
              badge={ongoing ? <DayBadge days={0} label="진행 중" /> : startTs ? <DayBadge days={daysLeft(startTs, now)} /> : <DayBadge days={0} approx label="미정" />}
            >
              <Title s={s} ed={ed} year={ed.year} />
              <div className="mt-1" style={{ color: "var(--text-secondary)" }}>
                {[fmtRange(ed.start, ed.end) ?? ed.date, ed.place].filter(Boolean).join(" · ")}
              </div>
              <Muted>
                {nextDl
                  ? `마감 ${fmtKst(nextDl, now)} KST (D-${Math.max(daysLeft(nextDl, now), 0)})`
                  : dls.length
                    ? `마감 지남 · ${fmtKst(Math.max(...dls), now, false)}`
                    : "마감일 미정"}
              </Muted>
            </Row>
          );
        })}
      </ul>
    </>
  );
}

export default function DeadlinesView({ data, builtAt }: { data: DlData; builtAt: number }) {
  const [now, setNow] = useState(builtAt);
  const [tab, setTab] = useState<Tab>("deadline");
  const [groups, setGroups] = useState<DlGroup[]>([]); // 고른 분야 (비어 있으면 전체)
  const [tier, setTier] = useState<DlTier | null>(null); // 정보과학회 등급 (null 이면 전체)
  const [view, setView] = useState<View>("timeline");

  // 주소 끝 #conference 로 '개최일 순' 탭을 바로 열 수 있다
  const selectTab = (t: Tab) => {
    setTab(t);
    history.replaceState(null, "", t === "conference" ? "#conference" : location.pathname + location.search);
  };

  useEffect(() => {
    const first = setTimeout(() => {
      setNow(Date.now());
      if (location.hash === "#conference") setTab("conference");
    }, 0);
    const tick = setInterval(() => setNow(Date.now()), 60_000);
    return () => {
      clearTimeout(first);
      clearInterval(tick);
    };
  }, []);

  // 분야는 여러 개를 함께 고를 수 있다: 누를 때마다 켜고 끄며, All 은 전체 보기
  const toggleGroup = (g: DlGroup) => setGroups((prev) => (prev.includes(g) ? prev.filter((x) => x !== g) : [...prev, g]));
  const inGroups = groups.length === 0 ? data.series : data.series.filter((s) => groups.includes(s.group));
  // 등급은 분야와 함께 건다 (고른 분야 안에서 최우수만 등)
  const series = tier ? inGroups.filter((s) => tierOf(s.key) === tier) : inGroups;
  const tierCount = (t: DlTier) => inGroups.filter((s) => tierOf(s.key) === t).length;
  // Timeline ↔ Map 전환 버튼 (각 보기의 제목 자리에 들어간다)
  const switcher = (
    <div role="tablist" aria-label="보기 전환" className="inline-flex border" style={{ borderColor: "var(--text-primary)" }}>
      {(
        [
          ["timeline", "Timeline"],
          ["map", "Map"],
        ] as [View, string][]
      ).map(([id, label]) => (
        <button
          key={id}
          role="tab"
          aria-selected={view === id}
          onClick={() => setView(id)}
          className="text-sm font-semibold px-3 py-1 transition-colors"
          style={view === id ? { backgroundColor: "var(--text-primary)", color: "var(--bg-card)" } : { color: "var(--text-secondary)" }}
        >
          {label}
        </button>
      ))}
    </div>
  );
  const chip = (active: boolean) =>
    `text-sm px-3 py-1 border transition-colors ${active ? "font-semibold" : "hover:bg-[var(--bg-secondary)]"}`;

  return (
    <div>
      {data.error && (
        <p className="text-sm p-3 mb-6 border" style={{ borderColor: "#ef4444", color: "#ef4444" }}>
          학회 데이터를 받아오지 못했습니다 ({data.error}). 직접 관리하는 학회만 표시합니다.
        </p>
      )}

      {/* 분야 필터: 타임라인과 아래 목록에 함께 적용. 여러 개를 고르면 합쳐서 보인다 */}
      <div className="flex flex-wrap items-center gap-2 mb-5">
        <button
          onClick={() => setGroups([])}
          aria-pressed={groups.length === 0}
          className={chip(groups.length === 0)}
          style={groups.length === 0 ? { backgroundColor: "var(--text-primary)", color: "var(--bg-card)", borderColor: "var(--text-primary)" } : { borderColor: "var(--border)", color: "var(--text-secondary)" }}
        >
          All
        </button>
        {dlGroups.map((g) => {
          const on = groups.includes(g.id);
          return (
            <button
              key={g.id}
              onClick={() => toggleGroup(g.id)}
              aria-pressed={on}
              className={chip(on)}
              style={on ? { backgroundColor: g.bg, color: g.text, borderColor: g.text } : { borderColor: "var(--border)", color: g.text }}
            >
              {g.label}
            </button>
          );
        })}
        {/* 정보과학회 등급: 하나만 켜지고, 다시 누르면 전체. 숫자는 고른 분야 안의 학회 수 */}
        <div className="flex items-center gap-2">
          <span className="hidden sm:block w-px h-5 mx-1" style={{ backgroundColor: "var(--border)" }} aria-hidden />
          {dlTiers.map((t) => {
            const on = tier === t.id;
            return (
              <button
                key={t.id}
                onClick={() => setTier(on ? null : t.id)}
                aria-pressed={on}
                title="한국정보과학회 2024 등급 (main track 기준)"
                className={chip(on)}
                style={on ? { backgroundColor: "var(--text-primary)", color: "var(--bg-card)", borderColor: "var(--text-primary)" } : { borderColor: "var(--border)", color: "var(--text-secondary)" }}
              >
                {t.label} <span className="text-xs font-normal opacity-70">{tierCount(t.id)}</span>
              </button>
            );
          })}
        </div>
      </div>

      {view === "timeline" ? <DeadlineTimeline series={series} now={now} switcher={switcher} /> : <DeadlineMap series={series} now={now} switcher={switcher} />}

      <div className="flex flex-wrap gap-2 mt-10">
        {(
          [
            ["deadline", "마감일 순"],
            ["conference", "개최일 순"],
          ] as [Tab, string][]
        ).map(([id, label]) => (
          <button
            key={id}
            onClick={() => selectTab(id)}
            className={chip(tab === id)}
            style={tab === id ? { backgroundColor: "var(--text-primary)", color: "var(--bg-card)", borderColor: "var(--text-primary)" } : { borderColor: "var(--border)", color: "var(--text-secondary)" }}
          >
            {label}
          </button>
        ))}
      </div>

      {tab === "deadline" ? <DeadlineTab series={series} now={now} /> : <ConferenceTab series={series} now={now} />}

      {data.missing.length > 0 && (
        <p className="text-xs mt-8" style={{ color: "var(--text-muted)" }}>
          데이터에서 찾지 못한 학회: {data.missing.join(", ")} (src/data/deadlines.ts 확인)
        </p>
      )}
    </div>
  );
}
