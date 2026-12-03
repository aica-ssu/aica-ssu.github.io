"use client";
// /deadlines 의 지도 보기: 개최지가 발표된 다가오는 학회를 세계지도에 점으로 찍는다.
// - 세계지도: world-atlas(Natural Earth 1:110m, 공개 데이터)를 d3-geo 로 그린다. 외부 API·지도 타일 없음.
// - 좌표: 빌드 때 개최지 문자열을 src/data/places.ts 표로 바꿔 둔 값 (DlEdition.geo).
// - 가까운 점은 하나로 묶고(숫자 표시), 점에 마우스를 올리면 그곳 학회 목록이, 누르면 그 목록이 고정된다(링크 클릭 가능).
// - 채운 점: 아직 낼 수 있는 학회(마감 전·예상 마감 포함), 빈 점: 마감이 지나 참석만 가능한 학회.
import { useEffect, useMemo, useRef, useState } from "react";
import { geoNaturalEarth1, geoPath } from "d3-geo";
import type { FeatureCollection, MultiLineString } from "geojson";
import type { GeometryCollection, Topology } from "topojson-specification";
import TierTag from "@/components/TierTag";
import { dlGroups, type DlGroup } from "@/data/deadlines";
import { cyclesOf, daysLeft, fmtKst, type DlCycle, type DlGeo, type DlSeries } from "@/lib/deadlines";

const colorOf = Object.fromEntries(dlGroups.map((g) => [g.id, g.text])) as Record<DlGroup, string>;

// 보기 범위 [서, 남, 동, 북] (경도·위도)
const VIEWS: { id: string; label: string; box: [number, number, number, number] }[] = [
  { id: "world", label: "전체", box: [-179.9, -56, 179.9, 78] },
  { id: "na", label: "북미", box: [-127, 17, -62, 53] },
  { id: "eu", label: "유럽", box: [-11, 33, 35, 62] },
  { id: "asia", label: "동아시아", box: [98, 2, 146, 46] },
];
const inBox = (g: DlGeo, [w, s, e, n]: [number, number, number, number]) => g.lon >= w && g.lon <= e && g.lat >= s && g.lat <= n;
const boxPoints = ([w, s, e, n]: [number, number, number, number]) => {
  const pts: [number, number][] = [];
  for (let i = 0; i <= 8; i++) {
    const lon = w + ((e - w) * i) / 8;
    const lat = s + ((n - s) * i) / 8;
    pts.push([lon, s], [lon, n], [w, lat], [e, lat]);
  }
  return pts;
};

type World = { land: FeatureCollection; borders: MultiLineString };
let worldPromise: Promise<World> | null = null;
function loadWorld(): Promise<World> {
  worldPromise ??= Promise.all([import("world-atlas/countries-110m.json"), import("topojson-client")]).then(([json, topo]) => {
    const t = ((json as { default?: unknown }).default ?? json) as Topology<{ countries: GeometryCollection }>;
    const land = topo.feature(t, t.objects.countries) as FeatureCollection;
    land.features = land.features.filter((f) => f.id !== "010"); // 남극은 뺀다
    return { land, borders: topo.mesh(t, t.objects.countries, (a, b) => a !== b) };
  });
  return worldPromise;
}

type Pin = { key: string; c: DlCycle; g: DlGeo; x: number; y: number };
type Cluster = { id: string; x: number; y: number; pins: Pin[] };

const isOpen = (c: DlCycle, now: number) => !!c.deadline && c.deadline.at > now;
const md = (ts: number) => {
  const d = new Date(ts + 9 * 3600_000);
  return `${d.getUTCMonth() + 1}/${d.getUTCDate()}`;
};
const confRange = (c: DlCycle) => `${md(c.conf!.from)}–${md(c.conf!.to)}`;
const yearOf = (ts: number) => new Date(ts + 9 * 3600_000).getUTCFullYear();

function Status({ c, now }: { c: DlCycle; now: number }) {
  if (!isOpen(c, now)) return <span style={{ color: "var(--text-muted)" }}>마감 지남</span>;
  const d = c.deadline!;
  return d.estimate ? (
    <span style={{ color: "var(--text-muted)" }}>마감 ~{fmtKst(d.at, now, false)} (예상)</span>
  ) : (
    <span style={{ color: "var(--text-secondary)" }}>
      마감 {fmtKst(d.at, now, false)} · <strong>D-{Math.max(daysLeft(d.at, now), 0)}</strong>
    </span>
  );
}

function Legend() {
  const c = "var(--text-secondary)";
  return (
    <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs" style={{ color: c }}>
      <span className="inline-flex items-center gap-1">
        <span className="w-2.5 h-2.5 rounded-full inline-block" style={{ backgroundColor: c }} /> 아직 낼 수 있음
      </span>
      <span className="inline-flex items-center gap-1">
        <span className="w-2.5 h-2.5 rounded-full inline-block border" style={{ borderColor: c }} /> 마감 지남
      </span>
      <span className="inline-flex items-center gap-1">
        <span className="w-4 h-4 rounded-full inline-flex items-center justify-center text-[9px] font-bold" style={{ backgroundColor: c, color: "var(--bg-card)" }}>
          3
        </span>
        같은 곳 여러 학회
      </span>
    </div>
  );
}

export default function DeadlineMap({ series, now, switcher }: { series: DlSeries[]; now: number; switcher?: React.ReactNode }) {
  const boxRef = useRef<HTMLDivElement>(null);
  const [W, setW] = useState(0);
  const [world, setWorld] = useState<World | null>(null);
  const [view, setView] = useState("world");
  const [hover, setHover] = useState<string | null>(null); // 점(묶음)·목록에서 마우스를 올린 pin key
  const [pinned, setPinned] = useState<string | null>(null); // 눌러서 고정한 pin key

  useEffect(() => {
    let alive = true;
    loadWorld().then((w) => alive && setWorld(w));
    const el = boxRef.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) => setW(Math.round(e.contentRect.width)));
    ro.observe(el);
    return () => {
      alive = false;
      ro.disconnect();
    };
  }, []);

  const H = Math.max(Math.round(W * 0.5), 240);
  const box = VIEWS.find((v) => v.id === view)!.box;

  const projection = useMemo(() => {
    if (!W) return null;
    return geoNaturalEarth1().fitExtent(
      [
        [10, 10],
        [W - 10, H - 10],
      ],
      { type: "MultiPoint", coordinates: boxPoints(box) },
    );
  }, [W, H, box]);

  const paths = useMemo(() => {
    if (!world || !projection) return null;
    const gp = geoPath(projection);
    return {
      land: world.land.features.map((f) => gp(f) ?? "").join(""),
      borders: gp(world.borders) ?? "",
      sphere: view === "world" ? (gp({ type: "Sphere" }) ?? "") : "",
    };
  }, [world, projection, view]);

  // 개최일·개최지가 발표된 다가오는 회차
  const cycles = series.flatMap((s) => cyclesOf(s, now)).filter((c) => c.conf && !c.conf.estimate && c.conf.to >= now);
  const placed = cycles.filter((c) => c.conf!.geo?.length);
  const unplaced = cycles.filter((c) => !c.conf!.geo?.length);
  const noVenue = series.filter((s) => !placed.some((c) => c.s === s) && !unplaced.some((c) => c.s === s));
  const allPins = placed
    .flatMap((c) => c.conf!.geo!.map((g, i) => ({ key: `${c.id}#${i}`, c, g })))
    .sort((a, b) => a.c.conf!.from - b.c.conf!.from);

  // 화면 좌표로 바꾸고, 가까운 점은 하나로 묶는다
  const clusters: Cluster[] = [];
  if (projection) {
    for (const p of allPins) {
      const xy = projection([p.g.lon, p.g.lat]);
      if (!xy || xy[0] < 0 || xy[0] > W || xy[1] < 0 || xy[1] > H) continue;
      const pin = { ...p, x: xy[0], y: xy[1] };
      const near = clusters.find((cl) => Math.hypot(cl.x - pin.x, cl.y - pin.y) < 12);
      if (near) near.pins.push(pin);
      else clusters.push({ id: pin.key, x: pin.x, y: pin.y, pins: [pin] });
    }
    for (const cl of clusters) {
      cl.x = cl.pins.reduce((s, p) => s + p.x, 0) / cl.pins.length;
      cl.y = cl.pins.reduce((s, p) => s + p.y, 0) / cl.pins.length;
    }
  }
  const radius = (cl: Cluster) => (cl.pins.length > 1 ? 8 : 5);
  const focus = hover ?? pinned;
  const active = clusters.find((cl) => cl.pins.some((p) => p.key === focus));

  // 라벨: 많이 모인 곳부터, 다른 라벨·점과 겹치지 않는 자리(오른쪽 → 왼쪽 → 위 → 아래)에만 붙인다
  const labels: { cl: Cluster; x: number; y: number; text: string; anchor: "start" | "end" | "middle" }[] = [];
  {
    const taken: [number, number, number, number][] = clusters.map((cl) => {
      const r = radius(cl) + 1;
      return [cl.x - r, cl.y - r, cl.x + r, cl.y + r];
    });
    const hit = (b: [number, number, number, number], self: number) =>
      b[0] < 0 || b[2] > W || b[1] < 0 || b[3] > H || taken.some((t, i) => i !== self && b[0] < t[2] && b[2] > t[0] && b[1] < t[3] && b[3] > t[1]);
    const order = clusters.map((cl, i) => ({ cl, i })).sort((a, b) => b.cl.pins.length - a.cl.pins.length);
    for (const { cl, i } of order) {
      const names = [...new Set(cl.pins.map((p) => p.c.s.name))];
      const text = names.length <= 2 ? names.join(" · ") : `${names.slice(0, 2).join(" · ")} 외 ${names.length - 2}`;
      const w = text.length * 6.2 + 4;
      const r = radius(cl);
      const cands: [[number, number, number, number], number, number, "start" | "end" | "middle"][] = [
        [[cl.x + r + 3, cl.y - 7, cl.x + r + 3 + w, cl.y + 7], cl.x + r + 4, cl.y + 4, "start"],
        [[cl.x - r - 3 - w, cl.y - 7, cl.x - r - 3, cl.y + 7], cl.x - r - 4, cl.y + 4, "end"],
        [[cl.x - w / 2, cl.y - r - 16, cl.x + w / 2, cl.y - r - 2], cl.x, cl.y - r - 5, "middle"],
        [[cl.x - w / 2, cl.y + r + 2, cl.x + w / 2, cl.y + r + 16], cl.x, cl.y + r + 13, "middle"],
      ];
      const ok = cands.find(([b]) => !hit(b, i));
      if (ok) {
        taken.push(ok[0]);
        labels.push({ cl, x: ok[1], y: ok[2], text, anchor: ok[3] });
      }
    }
  }

  const selectView = (id: string) => {
    setView(id);
    setHover(null);
    setPinned(null);
  };

  // 안내 상자 위치: 점 오른쪽 아래, 공간이 없으면 왼쪽·위로
  const TIP_W = Math.min(280, W - 16);
  const tipStyle = (cl: Cluster): React.CSSProperties => {
    const left = cl.x + 14 + TIP_W <= W ? cl.x + 14 : Math.max(8, cl.x - 14 - TIP_W);
    return cl.y > H * 0.55 ? { left, bottom: H - cl.y + 10, width: TIP_W } : { left, top: cl.y + 10, width: TIP_W };
  };

  // 아래 목록: 나라 → 도시 → 학회
  const REGION_ORDER = ["na", "eu", "asia", "oc", "sa", "me", "af"];
  const byCountry = new Map<string, { region: string; cities: Map<string, { geo: DlGeo; pins: typeof allPins }> }>();
  for (const p of allPins) {
    const k = p.g.country;
    if (!byCountry.has(k)) byCountry.set(k, { region: p.g.region, cities: new Map() });
    const cities = byCountry.get(k)!.cities;
    const ck = p.g.approx ? `${p.g.city} (도시 미확인)` : p.g.city;
    if (!cities.has(ck)) cities.set(ck, { geo: p.g, pins: [] });
    cities.get(ck)!.pins.push(p);
  }
  const countries = [...byCountry.entries()].sort(
    ([, a], [, b]) =>
      REGION_ORDER.indexOf(a.region) - REGION_ORDER.indexOf(b.region) ||
      [...b.cities.values()].reduce((n, c) => n + c.pins.length, 0) - [...a.cities.values()].reduce((n, c) => n + c.pins.length, 0),
  );

  return (
    <section className="mb-2">
      <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
        <div className="flex items-center gap-3">
          {switcher}
          <span className="text-xs" style={{ color: "var(--text-muted)" }}>
            개최지가 발표된 학회 {placed.length}곳
          </span>
        </div>
        <Legend />
      </div>

      <div className="flex flex-wrap items-center gap-1.5 mb-2">
        {VIEWS.map((v) => {
          const n = new Set(allPins.filter((p) => inBox(p.g, v.box)).map((p) => p.c.id)).size;
          const on = view === v.id;
          return (
            <button
              key={v.id}
              onClick={() => selectView(v.id)}
              aria-pressed={on}
              className="text-xs px-2.5 py-1 border transition-colors"
              style={on ? { backgroundColor: "var(--text-primary)", color: "var(--bg-card)", borderColor: "var(--text-primary)" } : { borderColor: "var(--border)", color: "var(--text-secondary)" }}
            >
              {v.label} <span style={{ opacity: 0.7 }}>{n}</span>
            </button>
          );
        })}
        <span className="text-xs ml-1" style={{ color: "var(--text-muted)" }}>
          점에 마우스를 올리면 그곳 학회가 나오고, 누르면 고정됩니다.
        </span>
      </div>

      <div ref={boxRef} className="relative border overflow-hidden select-none" style={{ height: H, borderColor: "var(--border)", backgroundColor: "var(--bg-card)" }}>
        {W > 0 && (
          <svg width={W} height={H} className="block" onClick={() => setPinned(null)} role="img" aria-label="학회 개최지 지도">
            {paths ? (
              <>
                {paths.sphere && <path d={paths.sphere} fill="none" stroke="var(--border)" />}
                <path d={paths.land} fill="color-mix(in srgb, var(--text-muted) 22%, var(--bg-card))" />
                <path d={paths.borders} fill="none" stroke="var(--bg-card)" strokeWidth={0.7} />
              </>
            ) : (
              <text x={W / 2} y={H / 2} textAnchor="middle" fontSize={12} fill="var(--text-muted)">
                지도를 불러오는 중…
              </text>
            )}

            {clusters.map((cl) => {
              const groups = [...new Set(cl.pins.map((p) => p.c.s.group))];
              const col = groups.length === 1 ? colorOf[groups[0]] : "var(--text-primary)";
              const open = cl.pins.some((p) => isOpen(p.c, now));
              const approx = cl.pins.every((p) => p.g.approx);
              const isActive = active === cl;
              const r = radius(cl) + (isActive ? 2 : 0);
              const names = cl.pins.map((p) => `${p.c.s.name} ${p.c.year}`).join(", ");
              return (
                <g
                  key={cl.id}
                  role="button"
                  tabIndex={0}
                  aria-label={`${cl.pins[0].g.city}: ${names}`}
                  className="cursor-pointer outline-none transition-opacity"
                  style={{ opacity: active && !isActive ? 0.35 : 1 }}
                  onMouseEnter={() => setHover(cl.id)}
                  onMouseLeave={() => setHover(null)}
                  onFocus={() => setHover(cl.id)}
                  onBlur={() => setHover(null)}
                  onClick={(e) => {
                    e.stopPropagation();
                    setPinned(pinned && cl.pins.some((p) => p.key === pinned) ? null : cl.id);
                  }}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      setPinned(cl.id);
                    }
                  }}
                >
                  <circle cx={cl.x} cy={cl.y} r={r + 6} fill="transparent" />
                  {isActive && <circle cx={cl.x} cy={cl.y} r={r + 4} fill={col} opacity={0.18} />}
                  <circle
                    cx={cl.x}
                    cy={cl.y}
                    r={r}
                    fill={open ? col : "var(--bg-card)"}
                    stroke={col}
                    strokeWidth={open ? 1 : 1.6}
                    strokeDasharray={approx ? "2 2" : undefined}
                  />
                  {cl.pins.length > 1 && (
                    <text x={cl.x} y={cl.y + 3.2} textAnchor="middle" fontSize={9} fontWeight={700} fill={open ? "var(--bg-card)" : col}>
                      {cl.pins.length}
                    </text>
                  )}
                </g>
              );
            })}

            {labels.map((l) => (
              <text
                key={`l-${l.cl.id}`}
                x={l.x}
                y={l.y}
                textAnchor={l.anchor}
                fontSize={11}
                fontWeight={active === l.cl ? 700 : 500}
                fill="var(--text-primary)"
                stroke="var(--bg-card)"
                strokeWidth={3}
                paintOrder="stroke"
                className="pointer-events-none transition-opacity"
                style={{ opacity: active && active !== l.cl ? 0.3 : 1 }}
              >
                {l.text}
              </text>
            ))}
          </svg>
        )}

        {active && (
          <div
            className="absolute z-10 border shadow-lg p-3 text-xs leading-relaxed"
            style={{ ...tipStyle(active), backgroundColor: "var(--bg-card)", borderColor: "var(--border)", pointerEvents: pinned && !hover ? "auto" : "none" }}
            onClick={(e) => e.stopPropagation()}
          >
            <div className="font-semibold mb-1" style={{ color: "var(--text-primary)" }}>
              {[...new Set(active.pins.map((p) => p.g.city))].join(" · ")}{" "}
              <span className="font-normal" style={{ color: "var(--text-muted)" }}>
                {[...new Set(active.pins.map((p) => p.g.country))].join(" · ")}
                {active.pins.some((p) => p.g.approx) && " (도시를 몰라 나라 위치에 표시)"}
              </span>
            </div>
            <ul className="space-y-1">
              {active.pins.map((p) => (
                <li key={p.key}>
                  <a href={p.c.link} target="_blank" rel="noopener noreferrer" className="font-semibold hover:underline" style={{ color: colorOf[p.c.s.group] }}>
                    {p.c.s.name} {p.c.year}
                  </a>{" "}
                  <TierTag k={p.c.s.key} />{" "}
                  <span style={{ color: "var(--text-secondary)" }}>
                    {yearOf(p.c.conf!.from) !== yearOf(now) && `${yearOf(p.c.conf!.from)}. `}
                    {confRange(p.c)}
                  </span>
                  {p.g.city !== active.pins[0].g.city && <span style={{ color: "var(--text-muted)" }}> · {p.g.city}</span>}
                  <div>
                    <Status c={p.c} now={now} />
                  </div>
                </li>
              ))}
            </ul>
            {!pinned && <div className="mt-1.5 text-[10px]" style={{ color: "var(--text-muted)" }}>누르면 고정 · 학회 이름을 누르면 사이트로 이동</div>}
          </div>
        )}
      </div>

      {/* 나라별 목록 */}
      <div className="mt-4 columns-1 sm:columns-2 gap-8 text-sm">
        {countries.map(([country, { cities }]) => (
          <div key={country} className="break-inside-avoid mb-3">
            <div className="font-semibold text-xs mb-1" style={{ color: "var(--text-primary)" }}>
              {country} <span style={{ color: "var(--text-muted)" }}>{[...cities.values()].reduce((n, c) => n + c.pins.length, 0)}</span>
            </div>
            <ul className="space-y-0.5">
              {[...cities.entries()].map(([city, { pins }]) => (
                <li key={city} className="flex gap-2 text-xs">
                  <span className="shrink-0 w-28 truncate" title={city} style={{ color: "var(--text-secondary)" }}>
                    {city}
                  </span>
                  <span className="flex flex-wrap gap-x-2 gap-y-0.5">
                    {pins.map((p) => (
                      <a
                        key={p.key}
                        href={p.c.link}
                        target="_blank"
                        rel="noopener noreferrer"
                        onMouseEnter={() => setHover(p.key)}
                        onMouseLeave={() => setHover(null)}
                        className="inline-flex items-center gap-1 hover:underline whitespace-nowrap"
                        style={{ color: "var(--text-primary)" }}
                        title={`${p.c.s.full} · ${confRange(p.c)}`}
                      >
                        <span
                          className="w-2 h-2 rounded-full inline-block shrink-0"
                          style={isOpen(p.c, now) ? { backgroundColor: colorOf[p.c.s.group] } : { border: `1.5px solid ${colorOf[p.c.s.group]}` }}
                        />
                        {p.c.s.name} {String(p.c.year).slice(2)}
                        <span style={{ color: "var(--text-muted)" }}>{md(p.c.conf!.from)}</span>
                      </a>
                    ))}
                  </span>
                </li>
              ))}
            </ul>
          </div>
        ))}
      </div>
      <p className="text-[11px] mt-2" style={{ color: "var(--text-muted)" }}>
        {unplaced.length > 0 && <>개최지 미정·온라인: {unplaced.map((c) => `${c.s.name} ${c.year}`).join(", ")}. </>}
        {noVenue.length > 0 && <>다음 회차 개최지가 아직 발표되지 않아 지도에 없는 학회 {noVenue.length}곳. </>}
        지도: Natural Earth (world-atlas). 개최지 좌표는 도시 단위의 대략 위치입니다.
      </p>
    </section>
  );
}
