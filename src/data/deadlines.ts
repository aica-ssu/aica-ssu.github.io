// 학회 마감일 페이지(/deadlines, 연구실 내부용 · 메뉴에 없음)에 보여 줄 학회 목록.
// 마감일·개최일은 빌드할 때 CCF-Deadlines (https://github.com/ccfddl/ccf-deadlines, MIT) 에서 받아온다
// → scripts/fetch-deadlines.ts. 배포 워크플로가 매일 한 번 다시 빌드한다.
// key 는 그 저장소의 conference/<분류>/<이름>.yml 경로(= allconf.yml 의 conference_key).
// 학회를 더하거나 빼려면 dlConferences 만 고친다.
// 목록 기준: 한국정보과학회 2024 우수학술대회(최우수·우수)에 있는 학회 중 여섯 분야에 드는 학회만
//   (https://gist.github.com/Pusnow/6eb933355b5cb8d31ef1abcb3c3e1206 정리본 기준, 2026-12-03. 등급은 아래 dlTopTier).
//   목록에 없는 학회(COLM, Hot Chips, HotOS, ASP-DAC, ISCAS, GLSVLSI 등)는 넣지 않는다.
//   네트워크·보안·SE/PL·이론·DB/데이터마이닝·HCI·그래픽스·바이오는 분야 밖이라 넣지 않았다.
//   IPSN 은 2025년부터 SenSys 로 합쳐져(이미 목록에 있음) 따로 넣지 않았다.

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
  ai: [
    "AI/nips", "AI/icml", "AI/iclr", "AI/aaai", "AI/ijcai", "AI/acl", "AI/emnlp", "AI/naacl", "AI/aistats",
    "AI/uai", "AI/colt", "AI/aamas", "AI/eacl", "AI/coling", "AI/ijcnlp", "AI/conll",
  ],
  vision: ["AI/cvpr", "AI/iccv", "AI/eccv", "AI/wacv", "AI/bmvc", "AI/accv"],
  arch: ["DS/isca", "DS/micro", "DS/hpca", "DS/asplos", "DS/pact", "DS/ics", "DS/cgo", "DS/iiswc", "SE/ispass", "DS/iccd", "manual/cases"],
  system: [
    "SE/osdi", "SE/sosp", "DS/eurosys", "DS/atc", "DS/fast", "NW/nsdi", "MX/mlsys",
    "DS/ppopp", "DS/sc", "DS/socc", "DS/hpdc", "NW/mobisys", "NW/mobicom", "NW/sensys",
    "DS/sigmetrics", "SC/dsn", "SE/middleware", "DS/icdcs", "DS/ipdps", "DS/icpp", "DS/europar", "DS/cluster", "DS/ccgrid", "MX/cloud",
    "DS/msst", "DS/systor", "SC/srds", "DS/rtas", "MX/rtss", "manual/ecrts", "MX/emsoft", "SE/lctes", "manual/mascots",
  ],
  circuit: ["DS/dac", "DS/date", "DS/iccad", "manual/islped", "DS/codesisss", "DS/fpga", "DS/fccm", "manual/fpl"],
  robotics: ["AI/icra", "AI/iros", "AI/corl", "AI/rss"],
};

// 한국정보과학회 2024 등급 (main track 논문 기준). 아래 학회가 최우수, 목록의 나머지는 모두 우수.
//   출처: 2024년 한국정보과학회 우수학술대회 (개편)목록 — 최우수 73개 · 우수 143개
//   (http://www.kiise.or.kr/TopConferences/data/SW분야우수학술대회목록_2024.pdf, 2026-12-03 확인)
//   ACL · EMNLP · NAACL 은 Findings 만 우수(2024-A-003 · A-044 · A-105)라 main track 기준으로 최우수.
//   CVPR · ICCV · ECCV 는 발표 형태(oral · spotlight · poster) 구분 없이 최우수.
export type DlTier = "top" | "good";
export const dlTiers: { id: DlTier; label: string }[] = [
  { id: "top", label: "최우수" },
  { id: "good", label: "우수" },
];
export const dlTopTier = new Set([
  "AI/nips", "AI/icml", "AI/iclr", "AI/aaai", "AI/acl", "AI/emnlp", "AI/naacl",
  "AI/cvpr", "AI/iccv", "AI/eccv",
  "DS/isca", "DS/micro", "DS/hpca", "DS/asplos", "DS/pact",
  "SE/osdi", "SE/sosp", "DS/eurosys", "DS/atc", "DS/fast", "NW/nsdi", "DS/ppopp", "DS/sc",
  "NW/mobisys", "NW/mobicom", "DS/sigmetrics", "DS/rtas", "MX/rtss",
  "DS/dac",
]);
export const tierOf = (key: string): DlTier => (dlTopTier.has(key) ? "top" : "good");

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
  {
    title: "CASES",
    description: "International Conference on Compilers, Architecture, and Synthesis for Embedded Systems (ESWEEK)",
    conference_key: "manual/cases",
    confs: [
      {
        // 출처: https://esweek.org/cases_cfp/ — Journal Track: Abstract March 23, Full Paper March 30, 2026 (AoE),
        //       First round notification May 22, Notification July 17, 2026. ESWEEK 2026 은 Barcelona, October 4-9
        year: 2026,
        link: "https://esweek.org/cases_cfp/",
        timeline: [{ abstract_deadline: "2026-03-23 23:59:59", deadline: "2026-03-30 23:59:59", decision_deadline: "2026-07-17 23:59:59", comment: "Journal Track (ESWEEK)" }],
        timezone: "AoE",
        date: "October 4-9, 2026",
        place: "Barcelona, Spain",
      },
    ],
  },
  {
    title: "ECRTS",
    description: "Euromicro Conference on Real-Time Systems",
    conference_key: "manual/ecrts",
    confs: [
      {
        // 출처: https://web.archive.org/web/20260515043814/https://www.ecrts.org/ — Submission deadline: February 26, 2026,
        //       Notification: April 20, 2026, Conference: July 7 - 10, 2026, Lund, Sweden
        year: 2026,
        link: "https://www.ecrts.org/",
        timeline: [{ deadline: "2026-02-26 23:59:59", decision_deadline: "2026-04-20 23:59:59" }],
        timezone: "AoE",
        date: "July 7-10, 2026",
        place: "Lund, Sweden",
      },
      {
        // 출처: https://www.ecrts.org/ — Submission deadline: February 26th, 2027, Notification: tba,
        //       Conference: July 13 - 16, 2027, Prague, Czech Republic
        year: 2027,
        link: "https://www.ecrts.org/",
        timeline: [{ deadline: "2027-02-26 23:59:59" }],
        timezone: "AoE",
        date: "July 13-16, 2027",
        place: "Prague, Czech Republic",
      },
    ],
  },
  {
    title: "MASCOTS",
    description: "International Symposium on Modeling, Analysis, and Simulation of Computer and Telecommunication Systems",
    conference_key: "manual/mascots",
    confs: [
      {
        // 출처: https://mascots25.iitis.pl/dates/ — Paper submission deadline: June 1st, 2025 AoE (Extended), Notifications: August 8th, 2025
        year: 2025,
        link: "https://mascots25.iitis.pl/",
        timeline: [{ deadline: "2025-06-01 23:59:59", decision_deadline: "2025-08-08 23:59:59" }],
        timezone: "AoE",
        date: "October 21-23, 2025",
        place: "Paris, France",
      },
      {
        // 출처: https://mascots26.iitis.pl/dates/ — Paper submission deadline: June 5th 2026 AoE (extended), Notifications: August 7th, 2026
        year: 2026,
        link: "https://mascots26.iitis.pl/",
        timeline: [{ deadline: "2026-06-05 23:59:59", decision_deadline: "2026-08-07 23:59:59" }],
        timezone: "AoE",
        date: "October 20-22, 2026",
        place: "Genova, Italy",
      },
    ],
  },
  {
    title: "FPL",
    description: "International Conference on Field-Programmable Logic and Applications",
    conference_key: "manual/fpl",
    confs: [
      {
        // 출처: https://2025.fpl.org/calls/call-for-papers/ — Abstract March 21, Full Paper March 30, 2025 (AoE, 연장),
        //       Notification of acceptance: May 27, 2025
        year: 2025,
        link: "https://2025.fpl.org/",
        timeline: [{ abstract_deadline: "2025-03-21 23:59:59", deadline: "2025-03-30 23:59:59", decision_deadline: "2025-05-27 23:59:59" }],
        timezone: "AoE",
        date: "September 1-5, 2025",
        place: "Leiden, Netherlands",
      },
      {
        // 출처: https://2026.fpl.org/calls/call-for-papers/ (내용은 https://evan.ugent.be/api/v1/events/fpl2026/contents/) —
        //       Abstract March 27, Full paper April 3, 2026 (최종 연장, AoE), Notification of acceptance: June 1, 2026
        year: 2026,
        link: "https://2026.fpl.org/",
        timeline: [{ abstract_deadline: "2026-03-27 23:59:59", deadline: "2026-04-03 23:59:59", decision_deadline: "2026-06-01 23:59:59" }],
        timezone: "AoE",
        date: "September 7-11, 2026",
        place: "Ghent, Belgium",
      },
    ],
  },
];

// CCF-Deadlines 에 결과 발표일(notification)이 없는 학회는 공식 사이트에서 확인해 여기 적는다.
// CCF-Deadlines 에 값이 생기면 그쪽을 쓴다. deadline 은 이 결과가 어느 마감의 것인지 (마감이 여럿인 회차 구분용, ±2일 허용).
export interface ManualNotification {
  key: string;
  year: number;
  deadline?: string; // YYYY-MM-DD
  notification: string; // YYYY-MM-DD
  source: string;
}

export const manualNotifications: ManualNotification[] = [
  // 2026-12-02 확인. source 는 날짜를 읽은 공식 페이지
  { key: "AI/acl", year: 2026, deadline: "2026-01-05", notification: "2026-04-04", source: "https://2026.aclweb.org/" }, // ACL 2027 은 아직 TBA — ARR 1월 사이클 기준
  { key: "AI/emnlp", year: 2026, deadline: "2026-05-25", notification: "2026-08-20", source: "https://2026.emnlp.org/calls/main_conference_papers/" },
  { key: "AI/iccv", year: 2025, deadline: "2025-03-07", notification: "2025-06-26", source: "https://iccv.thecvf.com/Conferences/2025/CallForPapers" }, // ICCV 2027 은 아직 미발표
  { key: "AI/eccv", year: 2026, deadline: "2026-03-05", notification: "2026-06-17", source: "https://eccv.ecva.net/Conferences/2026/Dates" },
  { key: "AI/iros", year: 2026, deadline: "2026-03-02", notification: "2026-06-16", source: "https://2026.ieee-iros.org/contribute/call-for-papers/" }, // IROS 2027 은 아직 미발표
  { key: "DS/micro", year: 2026, deadline: "2026-04-07", notification: "2026-07-07", source: "https://microarch.org/micro59/" },
  { key: "DS/asplos", year: 2027, deadline: "2026-04-15", notification: "2026-07-27", source: "https://www.asplos-conference.org/asplos2027/cfp/" }, // April cycle
  { key: "DS/asplos", year: 2027, deadline: "2026-09-09", notification: "2026-12-21", source: "https://www.asplos-conference.org/asplos2027/cfp/" }, // September cycle
  { key: "DS/pact", year: 2026, deadline: "2026-04-30", notification: "2026-08-05", source: "https://pact2026.github.io/" },
  { key: "DS/cgo", year: 2027, deadline: "2026-06-11", notification: "2026-08-03", source: "https://2027.cgo.org/track/cgo-2027-papers" }, // 1차
  { key: "DS/cgo", year: 2027, deadline: "2026-09-10", notification: "2026-11-09", source: "https://2027.cgo.org/track/cgo-2027-papers" }, // 2차
  { key: "DS/iiswc", year: 2026, deadline: "2026-05-21", notification: "2026-07-27", source: "https://iiswc.org/iiswc2026/" },
  { key: "DS/iccd", year: 2026, deadline: "2026-06-10", notification: "2026-08-20", source: "https://www.iccd-conf.com/2026/home.html" },
  { key: "SE/osdi", year: 2027, deadline: "2026-12-08", notification: "2027-03-16", source: "https://www.usenix.org/conference/osdi27/call-for-papers" },
  { key: "SE/sosp", year: 2026, deadline: "2026-04-01", notification: "2026-07-03", source: "https://sigops.org/s/conferences/sosp/2026/cfp.html" },
  { key: "DS/eurosys", year: 2027, deadline: "2026-05-14", notification: "2026-08-21", source: "https://2027.eurosys.org/cfp.html" }, // Spring
  { key: "DS/eurosys", year: 2027, deadline: "2026-09-24", notification: "2027-01-29", source: "https://2027.eurosys.org/cfp.html" }, // Fall
  { key: "NW/nsdi", year: 2027, deadline: "2026-04-23", notification: "2026-07-23", source: "https://www.usenix.org/conference/nsdi27/call-for-papers" }, // Spring
  { key: "NW/nsdi", year: 2027, deadline: "2026-09-17", notification: "2026-12-08", source: "https://www.usenix.org/conference/nsdi27/call-for-papers" }, // Fall
  { key: "DS/sc", year: 2026, deadline: "2026-04-08", notification: "2026-07-01", source: "https://sc26.supercomputing.org/program/papers/" },
  { key: "DS/socc", year: 2026, deadline: "2026-02-13", notification: "2026-04-29", source: "https://acmsocc.org/2026/papers.html" }, // 1차
  { key: "DS/socc", year: 2026, deadline: "2026-07-14", notification: "2026-09-26", source: "https://acmsocc.org/2026/papers.html" }, // 2차 공지 일정 (실제 발송은 10/13 이라고 홈페이지에 공지)
  { key: "DS/iccad", year: 2026, deadline: "2026-04-14", notification: "2026-07-11", source: "https://iccad.com/2026/authors/call-for-papers" },
  { key: "DS/codesisss", year: 2026, deadline: "2026-03-30", notification: "2026-07-17", source: "https://esweek.org/codes_isss_cfp/" }, // Journal Track 최종 결과 (1차 리뷰 결과는 5/22)
  // 2026-12-03 확인 (한국정보과학회 목록에서 더한 학회)
  { key: "AI/uai", year: 2026, deadline: "2026-02-25", notification: "2026-06-01", source: "https://www.auai.org/uai2026/call_for_papers" },
  { key: "AI/conll", year: 2026, deadline: "2026-02-19", notification: "2026-04-21", source: "https://web.archive.org/web/20260411012237/https://conll.org/" },
  { key: "AI/coling", year: 2027, deadline: "2026-12-23", notification: "2027-02-10", source: "https://2027.coling-iccl.org/calls/main_conference_papers/" }, // ARR commitment 마감, 결과는 10월 마감과 같은 날
  { key: "AI/ijcnlp", year: 2026, deadline: "2026-05-25", notification: "2026-09-07", source: "https://2026.aaclnet.org/calls/main_conference_papers/" }, // ARR 5월 사이클, 결과는 모든 마감 공통
  { key: "DS/sigmetrics", year: 2027, deadline: "2026-07-10", notification: "2026-09-09", source: "https://www.sigmetrics.org/sigmetrics2027/pages/cfp.html" }, // Summer
  { key: "DS/sigmetrics", year: 2027, deadline: "2026-10-09", notification: "2026-12-09", source: "https://www.sigmetrics.org/sigmetrics2027/pages/cfp.html" }, // Fall
  { key: "DS/sigmetrics", year: 2027, deadline: "2027-01-11", notification: "2027-03-10", source: "https://www.sigmetrics.org/sigmetrics2027/pages/cfp.html" }, // Winter
  { key: "SE/middleware", year: 2027, deadline: "2026-12-04", notification: "2027-03-29", source: "https://middleware-conf.github.io/2027/call-for-papers/" }, // Winter
  { key: "SE/middleware", year: 2027, deadline: "2027-06-04", notification: "2027-09-13", source: "https://middleware-conf.github.io/2027/call-for-papers/" }, // Summer
  { key: "SC/srds", year: 2025, deadline: "2025-05-09", notification: "2025-07-02", source: "https://web.archive.org/web/20250803113018/https://srds-conference.org/index.php/call-for-papers/" }, // 6/27 에서 7/2 로 미뤄짐
  { key: "DS/cluster", year: 2026, deadline: "2026-05-07", notification: "2026-07-05", source: "https://clustercomp.org/2026/papers/" },
  { key: "DS/icpp", year: 2026, deadline: "2026-05-01", notification: "2026-06-30", source: "https://icpp2026.github.io/call-for-papers" },
  { key: "DS/europar", year: 2026, deadline: "2026-03-13", notification: "2026-04-30", source: "https://2026.euro-par.org/calls/papers" },
  { key: "DS/msst", year: 2026, deadline: "2026-04-14", notification: "2026-05-01", source: "https://www.msstconference.org/2026/research-cfp.html" },
  { key: "DS/systor", year: 2026, deadline: "2026-05-25", notification: "2026-07-13", source: "https://www.systor.org/2026/cfp/" },
  { key: "MX/cloud", year: 2026, deadline: "2026-03-22", notification: "2026-05-10", source: "https://services.conferences.computer.org/2026/cloud/cloud-call-for-papers/" },
  { key: "MX/rtss", year: 2026, deadline: "2026-05-26", notification: "2026-07-25", source: "https://2026.rtss.org/submissions/dates/" },
  { key: "SE/lctes", year: 2026, deadline: "2026-03-20", notification: "2026-05-01", source: "https://pldi26.sigplan.org/home/LCTES-2026" },
  { key: "MX/emsoft", year: 2026, deadline: "2026-03-30", notification: "2026-07-17", source: "https://esweek.org/emsoft_cfp/" }, // ESWEEK Journal Track 최종 결과
];
