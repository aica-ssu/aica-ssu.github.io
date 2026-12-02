// 공통 사전 학습 가이드 (구 intern-guide.md). Join 페이지와 /intern 페이지가 함께 쓴다.
// 분야별 심화 학습은 src/data/research.ts 의 study 항목에 있다.
import type { StudyLink } from "@/data/research";

export const studyIntro =
  "연구실에서 주로 다루는 주제는 AI System / Architecture Optimization입니다. 아래 자료들은 인턴 시작 전(또는 지원 전) 단계적으로 학습하면 좋은 내용들을 정리한 것입니다.";

export const studyMindset: { title: string; body: string[] }[] = [
  {
    title: "마감은 없습니다 — 본인의 템포에 맞게",
    body: [
      "학습 완료 due date는 따로 정해두지 않습니다. 빨리 끝내는 것보다, 자신이 이해한 깊이가 더 중요합니다. 일정에 쫓기기보다 각자 맞는 호흡으로 진행하세요.",
    ],
  },
  {
    title: "학습 내용은 \"정리\"하면서, 궁금한 것은 \"질문\"하세요",
    body: [
      "공부한 내용은 본인이 알아볼 수 있는 형태로 반드시 정리하길 권장합니다 (메모, 노션, 블로그, 손글씨, 형식은 자유).",
      "정리 과정에서 궁금한 점, 이해가 안 되는 부분, 자료 간에 상충되어 보이는 내용 등이 있으면 주저하지 말고 교수에게 직접 질문하세요. 메일, 미팅, 언제든 좋습니다.",
      "같이 discussion 하는 과정 자체가 연구실 생활의 본질입니다. 질문은 \"잘 몰라서\"가 아니라 \"더 잘 이해하려고\" 하는 것입니다.",
    ],
  },
  {
    title: "가이드의 진짜 목적",
    body: [
      "이 학습 과정을 통해 교수는 각자가 어떤 스타일로 공부하는지, 어떤 주제에 흥미를 느끼고 어떤 부분을 어려워하는지, 교수와 어떻게 소통하는지를 파악합니다.",
      "이 정보를 토대로 각자에게 맞는 연구 방향과 지도 방식을 설계합니다. 단순히 지식을 주입하는 과정이 아니라, 서로를 알아가고 맞춰가는 과정이라고 생각하면 좋겠습니다.",
    ],
  },
];

export interface StudyStep {
  title: string;
  when: string; // 학습 순서 권장의 한 줄 설명
  note?: string;
  links: StudyLink[];
  groups?: { label: string; links: StudyLink[] }[];
}

// 권장 학습 순서대로
export const studySteps: StudyStep[] = [
  {
    title: "PyTorch 딥러닝 기초",
    when: "기본기가 없다면 여기서 시작",
    note: "시즌1은 TensorFlow 기반이었지만, 실제 연구에 쓰는 건 거의 PyTorch 입니다. PyTorch 버전(시즌2)을 권장합니다. 이 강의에는 Transformer 파트가 없으니 다음 단계로 보완하세요.",
    links: [{ title: "모두를 위한 딥러닝 시즌2 (PyTorch)", url: "https://deeplearningzerotoall.github.io/season2/lec_pytorch.html" }],
  },
  {
    title: "Transformer",
    when: "최근 모든 AI 연구의 기반",
    note: "YouTube에 Transformer를 시각적으로 잘 풀어 설명한 영상이 많으니, 여러 자료를 비교해 보는 것을 추천합니다.",
    links: [
      { title: "[딥러닝 기계 번역] Transformer: Attention Is All You Need (꼼꼼한 딥러닝 논문 리뷰와 코드 실습)", url: "https://www.youtube.com/watch?v=AA621UofTUA", note: "논문 기반 설명 + 실제 코드" },
      { title: "서울대 이준석 교수님 ML/DL 강의 (2024 가을)", url: "https://www.youtube.com/playlist?list=PL0E_1UqNACXA5u65LBjzFCAVSZ4xuBWqj", note: "Lecture 19부터 Transformer" },
    ],
  },
  {
    title: "GPU / CPU 기본 동작 원리",
    when: "System 연구의 전제",
    links: [
      { title: "GPU는 어떻게 작동할까?", url: "https://www.youtube.com/watch?v=ZdITviTD3VM" },
      { title: "CPU는 어떻게 작동할까?", url: "https://www.youtube.com/watch?v=Fg00LN30Ezg", note: "비교용 참고" },
      { title: "AI가 GPU를 좋아하는 이유", url: "https://www.youtube.com/watch?v=AKob3yZT0I4" },
    ],
  },
  {
    title: "MIT Han Lab — EfficientML",
    when: "연구실 주제와 직결. 시간을 충분히 투자할 것",
    note: "AI System / Architecture Optimization 관련 최고 수준의 강의입니다. 연구실 주제와 가장 직결되는 내용이니 반드시 수강하길 권장합니다.",
    links: [
      { title: "efficientml.ai", url: "https://efficientml.ai" },
      { title: "2024 Fall 전체 강의 (최신)", url: "https://hanlab.mit.edu/courses/2024-fall-65940" },
      { title: "2023 Fall 전체 강의", url: "https://hanlab.mit.edu/courses/2023-fall-65940" },
    ],
  },
  {
    title: "GPU 병렬 프로그래밍 (CUDA)",
    when: "실제 최적화 실습이 필요할 때",
    note: "5년 전 강의지만, GPU 병렬 프로그래밍 모델을 코드 레벨에서 설명하는 자료로는 위 영상들보다 훨씬 자세합니다.",
    links: [{ title: "GPU CUDA 병렬 프로그래밍 재생목록", url: "https://www.youtube.com/watch?v=zdqZjVxIHT4&list=PLKZ28p5qq0DGLcO6QZdMSG_jsprRtG15C" }],
  },
  {
    title: "Paper Search",
    when: "연구 주제가 좁혀지면 관련 논문 탐색 시작",
    links: [{ title: "cspapers.org", url: "https://cspapers.org", note: "Systems/Architecture 관련 논문 검색" }],
    groups: [
      {
        label: "주제별 논문 리스트",
        links: [
          { title: "Edge-AI-Paper-List", url: "https://github.com/xumengwei/Edge-AI-Paper-List/", note: "Edge AI" },
          { title: "Systems-for-Foundation-Models", url: "https://github.com/inpluslab-wuhui/Systems-for-Foundation-Models", note: "System-level optimization" },
          { title: "ml-systems-papers", url: "https://github.com/byungsoo-oh/ml-systems-papers", note: "System-level optimization" },
        ],
      },
      {
        label: "DRAM / NVM 관련",
        links: [
          { title: "CMU Parallel Data Laboratory", url: "https://www.pdl.cmu.edu/" },
          { title: "ETH SAFARI Research Group Publications", url: "https://ihpcs.ethz.ch/research/publications-safari-research-group.html" },
        ],
      },
    ],
  },
];

// ── 지원하기 전에 (Join 페이지 #before-apply) ──────────────────────────────

// 연구실이 바라는 자세
export const selfDriven = {
  title: "스스로 연구하는 연구실",
  body: [
    "연구실의 연구 분야에 대한 관심도 중요하지만, 그보다 더 중요한 것은 스스로 연구하려는 자세입니다.",
    "연구 아이디어나 읽어야 할 논문을 교수가 떠먹여 주지 않습니다. 문제를 찾고, 관련 연구를 조사하고, 아이디어를 세워 실험으로 확인하는 과정은 학생이 직접 주도합니다.",
    "교수는 학생이 스스로 하는 연구가 잘 나아갈 수 있도록 방향을 함께 고민하고, 막히는 지점에서 조언하며, 최대한 서포트합니다.",
  ],
};

// 지원 전에 가볍게 볼 한국어 영상 (각 10분 안팎)
export interface ApplyVideo {
  title: string;
  channel: string;
  length: string;
  topic: string;
  url: string;
}

export const applyVideos: ApplyVideo[] = [
  { topic: "온디바이스 AI", title: "애플·삼성이 주목하는 '온디바이스 AI'의 모든 것", channel: "대한상공회의소 인재개발TV", length: "14:00", url: "https://www.youtube.com/watch?v=nWNKfJjwn7I" },
  { topic: "메모리 장벽과 HBM", title: "[하이패스] 높아진 메모리 장벽, 대역폭의 병목을 넘는 HBM", channel: "SK하이닉스", length: "10:46", url: "https://www.youtube.com/watch?v=9AonXWzjxp0" },
  { topic: "LLM 추론과 메모리", title: "KV cache 시각화로 설명", channel: "임커밋", length: "8:19", url: "https://www.youtube.com/watch?v=sq3XGM1qdQY" },
  { topic: "PIM", title: "HBM 이후 차세대 AI 메모리 반도체!? PIM 이해하기", channel: "공학칼럼", length: "6:16", url: "https://www.youtube.com/watch?v=Xc1RbEbu02U" },
  { topic: "발열과 냉각", title: "반도체, AI 살리는 차세대 냉각 기술", channel: "YTN 사이언스", length: "12:50", url: "https://www.youtube.com/watch?v=y4WaHKI-S_E" },
  { topic: "논문 읽기", title: "컴퓨터 공학과를 위한 최신 논문 찾아 읽는 방법 정리 (입문자를 위한)", channel: "동빈나", length: "12:31", url: "https://www.youtube.com/watch?v=FPcdxHCxH_o" },
];

// 지원 전에 읽어볼 연구실 논문 (publications.ts 의 bibtexKey)
export const applyPaperKeys = ["lee2026islped", "chung2026cal", "na2026esl"]; // LayUp, DAWN, ReAx
