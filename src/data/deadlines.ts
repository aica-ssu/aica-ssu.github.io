// 학회 마감일 페이지(/deadlines, 연구실 내부용 · 메뉴에 없음)에 보여 줄 학회 목록.
// 마감일·개최일은 빌드할 때 CCF-Deadlines (https://github.com/ccfddl/ccf-deadlines, MIT) 에서 받아온다
// → scripts/fetch-deadlines.ts. 배포 워크플로가 매일 한 번 다시 빌드한다.
// key 는 그 저장소의 conference/<분류>/<이름>.yml 경로(= allconf.yml 의 conference_key).
// 학회를 더하거나 빼려면 dlConferences 만 고친다.

export type DlGroup = "ai" | "vision" | "arch" | "system" | "circuit" | "robotics";

export const dlGroups: { id: DlGroup; label: string; bg: string; text: string }[] = [
  { id: "ai", label: "AI", bg: "rgba(59,130,246,0.15)", text: "#3b82f6" },
  { id: "vision", label: "Vision", bg: "rgba(236,72,153,0.15)", text: "#ec4899" },
  { id: "arch", label: "Architecture", bg: "rgba(139,92,246,0.15)", text: "#8b5cf6" },
  { id: "system", label: "System / OS", bg: "rgba(16,185,129,0.15)", text: "#10b981" },
  { id: "circuit", label: "Circuit / EDA", bg: "rgba(245,158,11,0.15)", text: "#d97706" },
  { id: "robotics", label: "Robotics", bg: "rgba(6,182,212,0.15)", text: "#06b6d4" },
];

export const dlConferences: Record<DlGroup, string[]> = {
  ai: ["AI/nips", "AI/icml", "AI/iclr", "AI/aaai", "AI/ijcai", "AI/acl", "AI/emnlp", "AI/naacl", "AI/colm", "AI/aistats"],
  vision: ["AI/cvpr", "AI/iccv", "AI/eccv", "AI/wacv", "AI/bmvc", "AI/accv"],
  arch: ["DS/isca", "DS/micro", "DS/hpca", "DS/asplos", "DS/pact", "DS/ics", "DS/cgo", "DS/iiswc", "SE/ispass", "DS/hotchips", "DS/iccd"],
  system: [
    "SE/osdi", "SE/sosp", "DS/eurosys", "DS/atc", "DS/fast", "NW/nsdi", "MX/mlsys", "SE/hotos",
    "DS/ppopp", "DS/sc", "DS/socc", "DS/hpdc", "NW/mobisys", "NW/mobicom", "NW/sensys",
  ],
  circuit: ["DS/dac", "DS/date", "DS/iccad", "DS/aspdac", "manual/islped", "DS/iscas", "DS/glsvlsi", "DS/codesisss", "DS/fpga", "DS/fccm"],
  robotics: ["AI/icra", "AI/iros", "AI/corl", "AI/rss"],
};

// CCF-Deadlines 의 YAML 한 학회 항목과 같은 모양
export interface RawConference {
  title: string;
  description: string;
  conference_key: string;
  confs: {
    year: number;
    link: string;
    timeline: { deadline: string; abstract_deadline?: string; decision_deadline?: string; comment?: string }[];
    timezone: string;
    date: string;
    place: string;
  }[];
}

// CCF-Deadlines 에 없는 학회는 같은 형식으로 직접 적는다.
// 새 회차가 발표되면 공식 사이트에서 확인해 confs 에 추가한다 (그 전까지는 페이지가 지난 마감일로 시기를 예상해 보여 준다).
export const manualConferences: RawConference[] = [
  {
    title: "ISLPED",
    description: "ACM/IEEE International Symposium on Low Power Electronics and Design",
    conference_key: "manual/islped",
    confs: [
      {
        // 출처: ISLPED 2026 Call for Papers (V9) — Abstract March 9, Full paper March 16, 2026, 11:59 PST,
        //       Notification of Acceptance May 18, 2026
        year: 2026,
        link: "https://www.islped.org/2026/",
        timeline: [{ abstract_deadline: "2026-03-09 23:59:59", deadline: "2026-03-16 23:59:59", decision_deadline: "2026-05-18 23:59:59" }],
        timezone: "UTC-8",
        date: "August 5-7, 2026",
        place: "Evanston, Illinois, USA",
      },
    ],
  },
];
