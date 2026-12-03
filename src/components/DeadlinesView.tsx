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
  fmtRawDate,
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
    <li className="flex gap-3 sm:gap-4 py-3 border-b" style={{ borderColor: "var(--border)" }}>
      <div className="w-16 sm:w-20 shrink-0 pt-0.5">{badge}</div>
      <div className="flex-1 min-w-0 text-sm">{children}</div>
    </li>
  );
}

function Title({ s, ed, year, note }: { s: DlSeries; ed?: DlEdition; year: number; note?: string }) {
  return (
    <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
      <a href={ed?.link} target="_blank" rel="noopener noreferrer" title={s.full} className="font-semibold hover:underline" style={{ color: "var(--text-primary)" }}>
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

function Venue({ ed }: { ed: DlEdition }) {
  const when = fmtRange(ed.start, ed.end) ?? ed.date;
  return <Muted>{[when, ed.place].filter(Boolean).join(" · ")}</Muted>;
}

function DeadlineLine({ item, ed, now }: { item: DlItem; ed: DlEdition; now: number }) {
  return (
    <>
      <div className="mt-1" style={{ color: "var(--text-secondary)" }}>
        마감 <strong style={{ color: "var(--text-primary)" }}>{fmtKst(item.deadline!, now)}</strong> KST
        <span className="text-xs whitespace-nowrap" style={{ color: "var(--text-muted)" }}> · 공지 {fmtRaw(item.deadlineRaw, ed.tz)}</span>
      </div>
      {item.abstract && item.abstractRaw && (
        <div className="text-xs mt-0.5" style={{ color: item.abstract > now ? "var(--text-secondary)" : "var(--text-muted)" }}>
          초록 등록 {fmtKst(item.abstract, now)} KST{item.abstract <= now && " (지남)"}
        </div>
      )}
      {item.decision && (
        <div className="text-xs mt-0.5" style={{ color: "var(--text-secondary)" }}>
          결과 발표 {fmtKst(item.decision, now, false)}
        </div>
      )}
    </>
  );
}

const Empty = ({ children }: { children: React.ReactNode }) => (
  <p className="text-sm py-4" style={{ color: "var(--text-muted)" }}>{children}</p>
);

function SectionHead({ title, sub }: { title: string; sub: string }) {
  return (
    <h2 className="text-base font-bold mt-10 mb-1 pb-1 border-b" style={{ color: "var(--text-primary)", borderColor: "var(--border)" }}>
      {title} <span className="text-xs font-normal" style={{ color: "var(--text-muted)" }}>{sub}</span>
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
      <SectionHead title="다가오는 마감" sub="발표된 마감일, 가까운 순" />
      {confirmed.length === 0 && <Empty>발표된 마감일이 없습니다.</Empty>}
      <ul>
        {confirmed.map(({ s, up }) => {
          const { ed, item } = up[0];
          const later = up.slice(1);
          return (
            <Row key={s.key} badge={<DayBadge days={daysLeft(item.deadline!, now)} />}>
              <Title s={s} ed={ed} year={ed.year} note={item.comment} />
              <DeadlineLine item={item} ed={ed} now={now} />
              <Venue ed={ed} />
              {later.length > 0 && (
                <Muted>
                  이후 마감:{" "}
                  {later.map((l) => `${fmtKst(l.item.deadline!, now, false)}${l.item.comment ? ` (${l.item.comment})` : l.ed !== ed ? ` (${l.ed.year})` : ""}`).join(", ")}
                </Muted>
              )}
            </Row>
          );
        })}
      </ul>

      <SectionHead title="아직 발표 안 됨" sub="지난 회차 마감일로 짐작한 시기 — 공식 발표를 꼭 확인하세요" />
      <ul>
        {estimated.map(({ s, est }) => {
          if (!est) {
            const ed = s.editions[s.editions.length - 1];
            return (
              <Row key={s.key} badge={<DayBadge days={0} approx label="미정" />}>
                <Title s={s} ed={ed} year={ed?.year ?? 0} note="마감일 미정" />
                {ed && <Venue ed={ed} />}
              </Row>
            );
          }
          const year = est.next?.year ?? est.base.year + s.interval;
          return (
            <Row key={s.key} badge={<DayBadge days={daysLeft(est.at, now)} approx />}>
              <Title s={s} ed={est.next ?? est.base} year={year} note={est.next ? "마감일 미정" : "미발표"} />
              <div className="mt-1" style={{ color: "var(--text-secondary)" }}>
                예상 {fmtRawDate(est.baseItem.deadlineRaw, est.years)} 무렵
                <span className="text-xs" style={{ color: "var(--text-muted)" }}>
                  {" "}· {s.name} {est.base.year} 마감({fmtRawDate(est.baseItem.deadlineRaw)}) 기준
                </span>
              </div>
              {est.next ? <Venue ed={est.next} /> : <Muted>지난 회차: {[fmtRange(est.base.start, est.base.end) ?? est.base.date, est.base.place].filter(Boolean).join(" · ")}</Muted>}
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
      <SectionHead title="개최 일정" sub="다가오는 학회, 개최일 순" />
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
      <div className="flex flex-wrap items-center gap-2 mb-2">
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
        <span className="text-xs" style={{ color: "var(--text-muted)" }}>
          여러 분야를 함께 고를 수 있습니다
        </span>
      </div>

      {/* 정보과학회 등급 필터: 하나만 고른다. 숫자는 위에서 고른 분야 안의 학회 수 */}
      <div className="flex flex-wrap items-center gap-2 mb-5">
        <span className="text-xs font-semibold mr-1" style={{ color: "var(--text-secondary)" }}>
          정보과학회
        </span>
        {(
          [
            [null, "전체", inGroups.length],
            ...dlTiers.map((t) => [t.id, t.label, tierCount(t.id)]),
          ] as [DlTier | null, string, number][]
        ).map(([id, label, n]) => {
          const on = tier === id;
          return (
            <button
              key={label}
              onClick={() => setTier(id)}
              aria-pressed={on}
              className={chip(on)}
              style={on ? { backgroundColor: "var(--text-primary)", color: "var(--bg-card)", borderColor: "var(--text-primary)" } : { borderColor: "var(--border)", color: "var(--text-secondary)" }}
            >
              {label} <span className="text-xs font-normal opacity-70">{n}</span>
            </button>
          );
        })}
        <span className="text-xs" style={{ color: "var(--text-muted)" }}>
          2024 등급, main track 기준 (ACL·EMNLP·NAACL 은 Findings 만 우수)
        </span>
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
