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
  { key: "AI/colm", year: 2026, deadline: "2026-03-31", notification: "2026-07-08", source: "https://colm.cc/Conferences/2026/CallForPapers" },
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
  { key: "DS/hotchips", year: 2025, deadline: "2025-04-16", notification: "2025-05-09", source: "https://web.archive.org/web/20250826221445/https://hotchips.org/call_for_contrib/" }, // 2026 은 'Early May' 로만 공지되어 2025 날짜를 기준으로 둔다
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
  { key: "DS/iscas", year: 2027, deadline: "2026-10-26", notification: "2027-01-20", source: "https://2027.ieee-iscas.org/submission" },
  { key: "DS/glsvlsi", year: 2026, deadline: "2026-03-23", notification: "2026-04-30", source: "https://www.glsvlsi.org/" },
  { key: "DS/codesisss", year: 2026, deadline: "2026-03-30", notification: "2026-07-17", source: "https://esweek.org/codes_isss_cfp/" }, // Journal Track 최종 결과 (1차 리뷰 결과는 5/22)
];
