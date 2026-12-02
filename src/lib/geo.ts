// 개최지 문자열 → 지도 좌표. 빌드 때(scripts/fetch-deadlines.ts) 한 번 돌리고 결과를 데이터에 넣는다.
//   "Atlanta, Georgia, USA" → Atlanta (미국)
//   "Sydney, Australia; Atlanta, USA; Paris, France" → 세 곳
//   "Macau SAR, China / Online" → Macau (온라인 부분은 뺀다)
// 도시를 모르면 나라 가운데쯤에 '대략' 위치로, 나라도 모르면 unknown 으로 돌려준다.
import { CITIES, COUNTRIES, STATES } from "@/data/places";
import type { DlGeo } from "@/lib/deadlines";

export const norm = (s: string) =>
  s
    .normalize("NFD")
    .replace(/[̀-ͯ]/g, "")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, " ")
    .trim();

const COUNTRY_BY_NAME: Record<string, string> = Object.fromEntries(
  Object.entries(COUNTRIES).flatMap(([cc, c]) => c.names.map((n) => [n, cc])),
);
const SKIP = /^(online|virtual|tbd|tba|hybrid|n a|none|)$/;

function geoOf(cc: string, lat: number, lon: number, city: string, approx: boolean): DlGeo {
  const c = COUNTRIES[cc];
  return { lat, lon, city, cc, country: c?.ko ?? cc, region: c?.region ?? "asia", approx };
}

// 한 곳: 좌표, 온라인·미정이면 "skip", 모르면 "unknown"
function locateOne(loc: string): DlGeo | "skip" | "unknown" {
  const raw = loc.split(",").map((p) => p.trim()).filter(Boolean);
  const parts = raw.map(norm);
  if (parts.length === 0 || parts.every((p) => SKIP.test(p))) return "skip";

  // 나라: 뒤에서부터 나라 이름 → 주 이름 순으로 찾는다
  let cc: string | undefined;
  for (let i = parts.length - 1; i >= 0 && !cc; i--) cc = COUNTRY_BY_NAME[parts[i]];
  for (let i = parts.length - 1; i >= 1 && !cc; i--) cc = STATES[parts[i]];

  // 도시: 앞에서부터. 둘째 칸부터는 나라·주 이름이 나오면 멈춘다 ('Spokane, Washington' 의 Washington 을 도시로 읽지 않게)
  for (let i = 0; i < parts.length; i++) {
    const p = parts[i];
    if (i > 0 && (COUNTRY_BY_NAME[p] || STATES[p])) break;
    // 'Singapore EXPO', 'Vancouver BC Canada' 처럼 뒤에 말이 붙은 경우: 앞 단어부터 짧게 줄여 가며 찾는다
    const words = p.split(" ");
    for (let n = words.length; n >= 1; n--) {
      const name = words.slice(0, n).join(" ");
      const hit = (cc && CITIES[`${name}|${cc}`]) || CITIES[name];
      if (hit) return geoOf(hit[2], hit[0], hit[1], n === words.length ? raw[i] : raw[i].split(/\s+/).slice(0, n).join(" "), false);
    }
  }
  if (cc && COUNTRIES[cc]) return geoOf(cc, COUNTRIES[cc].at[0], COUNTRIES[cc].at[1], raw[0], true);
  return "unknown";
}

export function locate(place: string): { geo: DlGeo[]; unknown: string[] } {
  const geo: DlGeo[] = [];
  const unknown: string[] = [];
  const locs = place
    .replace(/\([^)]*\)/g, " ") // (Hybrid), (in-person) 등
    .split(/;|\s\/\s|\s&\s/);
  for (const loc of locs) {
    const g = locateOne(loc);
    if (g === "unknown") unknown.push(loc.trim());
    else if (g !== "skip") geo.push(g);
  }
  return { geo, unknown };
}
