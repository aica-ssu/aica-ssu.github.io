// 연구실 학생용 비공개 페이지: 스스로 연구 주제를 찾아 첫 실험까지 가는 방법.
// 상단 메뉴에는 없고 /guides 목록(이것도 메뉴에 없음)에서만 링크한다. 검색엔진 수집은 막는다 (public/robots.txt).
import Link from "next/link";
import type { Metadata } from "next";
import CopyBlock from "@/components/CopyBlock";

export const metadata: Metadata = {
  title: "How to start my own research? - AICA Lab",
  robots: { index: false, follow: false, nocache: true, googleBot: { index: false, follow: false } },
};

// 3단계 프롬프트: RQ 로 관련 논문을 찾고, SOTA·다룰 가치·이미 해결됐는지를 판단받는다
const paperSearchPrompt = `나는 AI 시스템·컴퓨터 구조 분야를 공부하고 있는 학생이야. 아래는 내 연구 범위와, 공부하면서 흥미롭게 느낀 내용, 그리고 Research Question(RQ)이야.

## 내 연구 범위
- 분야: [예: LLM 추론]
- 타겟 workload / benchmark: [예: Llama 3.1 8B + ShareGPT 대화 trace, Jetson Orin]
- 최적화 타겟 metric: [예: 정확도 손실 1%p 이내에서 end-to-end latency]

## 흥미롭게 느낀 내용
- [예: LLM의 decode 단계는 memory-bound라서 GPU 연산 유닛이 대부분 놀고 있다는 점]
- [ ]

## 내 Research Question (최소 1개)
- RQ1: [예: KV cache를 4-bit로 양자화하면 decode는 얼마나 빨라지고, 정확도는 얼마나 떨어질까?]
- RQ2: [ ]

## 요청
웹에서 직접 검색해서 RQ마다 아래 네 가지를 정리해 줘. 내 분야의 탑티어 학회(예: ISCA, MICRO, HPCA, ASPLOS, OSDI, SOSP, MLSys, NeurIPS, ICML, ICLR, CVPR) 논문을 우선하고, 최신 arXiv 논문도 포함해 줘.

1. 관련 논문 (최근 3년 이내, 5~10편, 표로)
   - 제목, 학회(또는 arXiv)와 연도, 논문 링크, 공개 코드 링크(있으면)
   - 내 RQ와 어떻게 관련되는지 1~2문장
   - 해결한 것과 남겨 둔 한계 (논문의 limitation·future work 기준)
   - 비교 대상으로 쓴 baseline
   - 좋게 만든 metric과, 그 대가로 희생한 metric (예: 정확도 손실, 메모리·면적 증가)과 그 크기

2. SOTA
   - 이 문제를 다룬 여러 논문이 공통으로 baseline으로 쓰는 기준 연구와, 그것을 baseline으로 쓴 논문들
   - 그 기준 연구를 인용하면서 최근 탑티어 학회에서 기준 연구보다 나은 결과를 보인 논문(현재 SOTA 후보)과, 그렇게 판단한 근거
   - 인용이 거의 없거나 다른 논문이 비교하지 않는 연구는 SOTA로 꼽지 마.
   - SOTA의 약점: 간과한 가정이나 부분, 실험 결과에서 이득이 작거나 튀는 설정, 그리고 새로운 domain·모델 특성, 더 큰 workload(context 길이, batch 크기 등), 다른 타겟 디바이스(서버 vs. 엣지)에서 맞지 않을 수 있는 점. 근거가 된 논문(SOTA 논문 자체, 또는 SOTA와 비교한 후속 논문)과 함께 적고, 근거 없이 추측한 것은 추측이라고 표시해 줘.

3. 다룰 가치
   - 내 RQ가 겨냥하는 부분이 내 workload의 end-to-end latency(또는 내 metric)에서 대략 몇 %를 차지하는지, 근거가 되는 측정 결과가 있는 논문과 함께 알려 줘. 측정 결과를 못 찾으면 모른다고 적어 줘.
   - 그 비중이 작아서 Amdahl's law로 봤을 때 개선해도 전체 효과가 작을 것 같으면 그렇다고 말해 줘.
   - SOTA가 이미 그 부분을 크게 줄여 놓았다면 그것도 알려 줘.

4. 판단
   - 이미 해결된 문제인지, 일부만 다뤄졌는지, 아직 거의 다뤄지지 않았는지와 근거가 된 논문
   - 이미 해결됐거나 다룰 가치가 작다면, SOTA의 약점을 파고들어 더 구체적으로 좁히거나 방향을 바꾼 RQ 후보 2~3개

검색으로 실제 확인한 논문만 적어 줘. 링크로 확인할 수 없는 논문은 빼 줘.`;

const flow: { title: string; sub: string; back?: string }[] = [
  { title: "범위 정하기", sub: "분야 · workload · metric" },
  { title: "RQ 던지기", sub: "질문과 근거" },
  { title: "최신 연구 찾기", sub: "SOTA · 다룰 가치", back: "해결됐거나 가치가 작으면 → 2" },
  { title: "Preliminary 실험", sub: "해볼 만한지", back: "여지가 없으면 → 2" },
  { title: "본격 실험 → 논문", sub: "결과 정리", back: "결과가 안 나오면 → 2" },
];

const scope: { title: string; desc: string; examples: string[] }[] = [
  {
    title: "세부 분야",
    desc: "어느 분야의 문제를 풀지 정합니다.",
    examples: [
      "LLM", "CV", "VLM", "Agentic AI", "Computer-use agent", "Image/Video generation (diffusion)",
      "Computer architecture/systems", "Memory management", "Accelerator", "PIM", "HBM",
    ],
  },
  {
    title: "타겟 workload / benchmark",
    desc: "무엇을 돌려서 확인할지 정합니다. 모델, 데이터셋(또는 trace), 하드웨어까지 구체적으로 적습니다.",
    examples: [
      "Llama 3.1 8B + ShareGPT 대화 trace, Jetson Orin",
      "MLPerf Inference",
      "SPEC CPU2017, GAP Benchmark Suite",
      "OSWorld (computer-use agent)",
      "VBench (video generation)",
    ],
  },
  {
    title: "최적화 타겟 metric",
    desc: "무엇을 좋게 만들지 정합니다. 주 metric 하나와, 지켜야 할 조건을 같이 정합니다.",
    examples: [
      "성능: latency, throughput, TTFT·TPOT",
      "에너지: J/token, perf/W",
      "정확도: task accuracy, perplexity",
      "자원: 메모리 사용량, 대역폭, 칩 면적",
      "조건 예: 정확도 저하 없이, 또는 손실 1%p 미만",
    ],
  },
];

// 주 metric 별로 희생되기 쉬운 metric 과, 논문에서 그것을 단점으로 보이지 않게 정리하는 방법
const tradeoffs: { target: string; cost: string; cover: string[] }[] = [
  {
    target: "성능 타겟 (latency, throughput)",
    cost: "정확도(양자화·pruning·근사), 메모리 사용량, 전력·에너지, 칩 면적",
    cover: [
      "정확도 조건을 먼저 겁니다: “정확도 저하 없이” 또는 “손실 1%p 미만”. 결과를 바꾸지 않는 기법(스케줄링, 메모리 관리, kernel 최적화)이라면 정확도에 영향이 없다는 것 자체가 강점입니다.",
      "정확도–latency 곡선으로 같은 정확도에서 더 빠르고, 같은 속도에서 더 정확함을 보입니다.",
      "늘어난 메모리·면적·전력은 전체 대비 비율로 보입니다 (예: 칩 면적 0.5% 추가).",
    ],
  },
  {
    target: "에너지 타겟 (J/token, perf/W)",
    cost: "성능(clock을 낮추면 latency 증가), 정확도(저정밀도 연산)",
    cover: [
      "latency 목표(SLO, deadline)를 지키는 범위 안에서 에너지를 줄인다고 조건을 겁니다. 사용자가 느끼는 성능은 그대로입니다.",
      "전력(W)이 아니라 perf/W, J/token처럼 한 일의 양 기준 에너지 효율로 평가합니다. clock을 낮춰 전력만 줄이면 실행 시간이 늘어 총 에너지는 오히려 늘 수 있습니다.",
      "배터리·발열 제약이 있는 엣지 기기처럼 에너지가 먼저인 상황을 motivation으로 둡니다.",
    ],
  },
  {
    target: "정확도 타겟",
    cost: "연산량·latency(모델이 커지거나 단계가 늘어남), 메모리, 학습 비용",
    cover: [
      "같은 연산량(FLOPs)·latency·파라미터 수에서 정확도를 비교합니다 (iso-compute, iso-latency).",
      "추가 비용이 학습 때 한 번만 들고 추론 비용은 그대로라면 그 점을 보입니다.",
      "정확도 향상과 overhead를 같은 표에 수치로 함께 보입니다.",
    ],
  },
];

function Section({ n, title, desc, children }: { n?: number; title: string; desc?: string; children: React.ReactNode }) {
  return (
    <section className="mt-12">
      <h2 className="text-lg font-semibold flex items-center gap-2.5" style={{ color: "var(--text-primary)" }}>
        {n !== undefined && (
          <span
            className="shrink-0 w-7 h-7 rounded-full flex items-center justify-center text-xs font-bold"
            style={{ backgroundColor: "var(--bg-secondary)", color: "var(--accent)" }}
          >
            {n}
          </span>
        )}
        {title}
      </h2>
      {desc && <p className="text-sm mt-2 leading-relaxed" style={{ color: "var(--text-secondary)" }}>{desc}</p>}
      <div className="mt-4">{children}</div>
    </section>
  );
}

function Bullets({ items, ordered = false }: { items: React.ReactNode[]; ordered?: boolean }) {
  const List = ordered ? "ol" : "ul";
  return (
    <List className={`space-y-1.5 ${ordered ? "list-decimal" : "list-disc"} pl-5 text-sm leading-relaxed`} style={{ color: "var(--text-secondary)" }}>
      {items.map((it, i) => <li key={i}>{it}</li>)}
    </List>
  );
}

// 섹션 안의 소제목 묶음
function Sub({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className="mt-7 first:mt-0">
      <h3 className="text-sm font-semibold mb-2" style={{ color: "var(--text-primary)" }}>{title}</h3>
      {children}
    </div>
  );
}

const Para = ({ children, className = "" }: { children: React.ReactNode; className?: string }) => (
  <p className={`text-sm leading-relaxed ${className}`} style={{ color: "var(--text-secondary)" }}>{children}</p>
);

const Strong = ({ children }: { children: React.ReactNode }) => (
  <strong className="font-semibold" style={{ color: "var(--text-primary)" }}>{children}</strong>
);

const Next = ({ children }: { children: React.ReactNode }) => (
  <p className="text-sm mt-4 pl-3 border-l-2" style={{ borderColor: "var(--accent)", color: "var(--text-primary)" }}>{children}</p>
);

const card = { borderColor: "var(--border)", backgroundColor: "var(--bg-card)" };

export default function StartResearchPage() {
  return (
    <div className="max-w-4xl mx-auto px-4 pt-8 pb-16">
      <h1 className="text-3xl font-bold" style={{ color: "var(--text-primary)" }}>How to start my own research?</h1>
      <p className="text-sm mt-2" style={{ color: "var(--text-secondary)" }}>
        스스로 연구 주제를 찾아 첫 실험까지 가는 방법입니다. 대학원생, 학부생 모두 해당합니다.
      </p>

      {/* 한눈에 보기 */}
      <ol className="mt-8 grid grid-cols-1 sm:grid-cols-5 gap-2">
        {flow.map((f, i) => (
          <li key={f.title} className="px-3 py-2 sm:py-3 border flex sm:block gap-3" style={card}>
            <p className="text-xs font-bold pt-0.5 sm:pt-0" style={{ color: "var(--accent)" }}>{i + 1}</p>
            <div>
              <p className="text-sm font-semibold sm:mt-0.5" style={{ color: "var(--text-primary)" }}>
                {f.title} <span className="sm:hidden text-xs font-normal" style={{ color: "var(--text-muted)" }}>· {f.sub}</span>
              </p>
              <p className="hidden sm:block text-xs mt-0.5" style={{ color: "var(--text-muted)" }}>{f.sub}</p>
              {f.back && <p className="text-xs mt-0.5 sm:mt-2 font-medium" style={{ color: "var(--accent)" }}>↺ {f.back}</p>}
            </div>
          </li>
        ))}
      </ol>
      <p className="text-xs mt-2" style={{ color: "var(--text-muted)" }}>모든 단계를 미팅에서 공유하고 의견을 나눕니다.</p>

      <Section n={1} title="범위 정하기: 분야 · workload · metric" desc="주제를 고르기 전에 아래 세 가지를 먼저 정합니다. 셋이 정해져야 무엇을 읽고, 무엇을 돌리고, 무엇을 측정할지가 정해집니다.">
        <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
          {scope.map((s, i) => (
            <div key={s.title} className="p-4 border" style={card}>
              <p className="text-sm font-semibold" style={{ color: "var(--text-primary)" }}>
                <span style={{ color: "var(--accent)" }}>{"①②③"[i]}</span> {s.title}
              </p>
              <p className="text-xs mt-1.5 leading-relaxed" style={{ color: "var(--text-secondary)" }}>{s.desc}</p>
              {/* 분야는 짧은 이름이라 한 줄에 이어 쓰고, 나머지는 한 줄에 하나씩 */}
              {i === 0 ? (
                <p className="mt-2.5 text-xs leading-relaxed" style={{ color: "var(--text-muted)" }}>
                  {s.examples.map((e, j) => (
                    <span key={e}>{j > 0 && " · "}<span className="whitespace-nowrap">{e}</span></span>
                  ))}
                </p>
              ) : (
                <ul className="mt-2.5 space-y-1">
                  {s.examples.map((e) => (
                    <li key={e} className="text-xs" style={{ color: "var(--text-muted)" }}>· {e}</li>
                  ))}
                </ul>
              )}
            </div>
          ))}
        </div>

        <p className="text-sm mt-5" style={{ color: "var(--text-secondary)" }}>세 가지를 한 문장으로 써 봅니다.</p>
        <div className="mt-2 p-4 border-l-4" style={{ borderColor: "var(--accent)", backgroundColor: "var(--bg-secondary)" }}>
          <p className="text-sm" style={{ color: "var(--text-primary)" }}>
            [하드웨어/시스템]에서 [workload]를 돌릴 때, [조건]을 지키면서 [metric]을 개선한다.
          </p>
          <p className="text-xs mt-2" style={{ color: "var(--text-muted)" }}>
            예: Jetson Orin에서 Llama 3.1 8B로 긴 대화를 처리할 때, 정확도 손실 1%p 이내에서 토큰당 에너지를 줄인다.
          </p>
        </div>
        <Sub title="타겟 metric과 희생되는 metric">
          <Para className="mb-3">
            AI 연구에서는 정확도도 중요합니다. 한 metric을 좋게 만드는 기법은 대개 다른 metric을 희생하므로, 주 metric과 함께 무엇을 얼마까지 내줄지를 조건으로 먼저 정합니다.
            예: &ldquo;정확도 저하 없이 latency를 줄인다&rdquo;, &ldquo;정확도 손실 1%p 미만에서 에너지를 줄인다&rdquo;.
          </Para>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
            {tradeoffs.map((t) => (
              <div key={t.target} className="p-4 border" style={card}>
                <p className="text-sm font-semibold" style={{ color: "var(--text-primary)" }}>{t.target}</p>
                <p className="text-xs mt-2 font-medium" style={{ color: "var(--text-muted)" }}>희생되기 쉬운 것</p>
                <p className="text-xs mt-0.5 leading-relaxed" style={{ color: "var(--text-secondary)" }}>{t.cost}</p>
                <p className="text-xs mt-3 font-medium" style={{ color: "var(--text-muted)" }}>이렇게 정리합니다</p>
                <ul className="mt-0.5 space-y-1.5">
                  {t.cover.map((c) => (
                    <li key={c} className="text-xs leading-relaxed" style={{ color: "var(--text-secondary)" }}>· {c}</li>
                  ))}
                </ul>
              </div>
            ))}
          </div>
          <Para className="mt-3">
            희생한 metric을 숨기면 리뷰에서 바로 지적됩니다. 단점으로 보이지 않게 하는 방법은 숨기는 것이 아니라, 미리 조건으로 정하고 직접 측정해서 함께 보여 주는 것입니다.
          </Para>
        </Sub>

        <p className="text-xs mt-6" style={{ color: "var(--text-muted)" }}>
          분야가 아직 막막하면{" "}
          <Link href="/intern" className="hover:underline" style={{ color: "var(--accent)" }}>학습 가이드</Link>
          와 분야별 연구 페이지를 먼저 보세요.
        </p>
      </Section>

      <Section n={2} title="Research Question 던지기" desc="좁힌 topic에 대해 스스로 질문(RQ)을 몇 개 던지고, 질문마다 왜 중요한지 논리적인 근거를 붙입니다. 처음에는 간단해도 괜찮습니다.">
        <p className="text-sm font-semibold mb-2" style={{ color: "var(--text-primary)" }}>좋은 RQ는</p>
        <Bullets
          items={[
            <><Strong>측정해서 답할 수 있습니다.</Strong> &ldquo;어떻게 하면 빨라질까?&rdquo;보다 &ldquo;decode 시간 중 KV cache를 읽는 시간이 몇 %인가?&rdquo;가 낫습니다.</>,
            <><Strong>근거가 있습니다.</Strong> 왜 지금 이것이 문제인지 설명할 수 있습니다. 모델 크기·context 길이가 커지는 추세, profiling 결과, 기존 논문의 한계 같은 것이 근거가 됩니다.</>,
            <><Strong>전체에서 큰 부분을 겨냥합니다.</Strong> end-to-end 기준으로 비중이 작은 부분은 아무리 개선해도 전체가 거의 달라지지 않습니다 (3의 Amdahl&rsquo;s law).</>,
            <><Strong>1에서 정한 범위 안에 있습니다.</Strong> 정한 workload로 확인할 수 있고, 정한 metric으로 답이 나옵니다.</>,
          ]}
        />
        <p className="text-sm font-semibold mt-5 mb-2" style={{ color: "var(--text-primary)" }}>RQ의 형태 예</p>
        <div className="border text-sm" style={{ borderColor: "var(--border)" }}>
          {[
            ["분석", "X는 Y의 병목인가? 전체의 몇 %인가?"],
            ["개선", "X를 바꾸면 metric이 얼마나 좋아지고, 무엇을 잃는가?"],
            ["일반화", "기존 기법 A는 조건 B(다른 모델·하드웨어·workload)에서도 통하는가?"],
          ].map(([k, v], i) => (
            <div key={k} className={`flex gap-3 px-3 py-2 ${i ? "border-t" : ""}`} style={{ borderColor: "var(--border)" }}>
              <span className="w-14 shrink-0 text-xs font-semibold pt-0.5" style={{ color: "var(--text-muted)" }}>{k}</span>
              <span style={{ color: "var(--text-secondary)" }}>{v}</span>
            </div>
          ))}
        </div>
      </Section>

      <Section n={3} title="최신 연구 찾기 → RQ 다듬기" desc="RQ마다 관련 최신 연구를 찾아 지금의 SOTA가 무엇인지 파악하고, 그 약점에서 RQ를 구체화합니다. 그리고 이미 해결된 문제인지, 다룰 가치가 있는 문제인지 확인합니다.">
        <Sub title="SOTA 파악하기">
          <Para className="mb-3">
            아무도 비교 대상으로 삼지 않는 논문을 SOTA라고 하면 안 됩니다. 최근에 나왔다거나, 논문 스스로 가장 좋다고 주장한다는 것만으로는 SOTA가 아닙니다.
          </Para>
          <Bullets
            ordered
            items={[
              <><Strong>기준 연구 찾기.</Strong> 관련 논문들이 baseline으로 많이 쓰는 연구를 찾습니다. 여러 논문의 evaluation에 반복해서 등장하는 연구가 그 분야의 기준점입니다 (예: LLM serving의 vLLM).</>,
              <><Strong>그 뒤의 연구 보기.</Strong> 기준 연구를 인용한 최근 탑티어 학회 논문들을 봅니다 (Google Scholar에서 &lsquo;N회 인용&rsquo;을 누르면 나옵니다). 그중 기준 연구와 비교해 더 나은 결과를 보인 논문이 현재의 SOTA 후보입니다.</>,
              <><Strong>분석하기.</Strong> SOTA 논문의 핵심 아이디어, 전제한 가정, 실험 조건(모델·하드웨어·workload), 한계를 정리합니다.</>,
              <><Strong>코드 돌려 보기.</Strong> 코드가 공개돼 있으면 직접 돌려 봅니다. 논문의 결과가 내 환경에서도 나오는지, 실제로 어디에 시간을 쓰는지 확인할 수 있고, 그대로 내 baseline이 됩니다.</>,
            ]}
          />
        </Sub>

        <Sub title="SOTA의 약점에서 RQ 구체화하기">
          <Para className="mb-3">
            SOTA라고 약점이 없는 것은 아닙니다. SOTA를 이길 수 있는 RQ는 대개 SOTA를 자세히 분석하는 데서 나옵니다. 아래와 같은 곳을 파고들어 RQ를 구체화합니다.
          </Para>
          <Bullets
            items={[
              <><Strong>간과한 부분.</Strong> SOTA가 당연하게 전제한 가정(예: 요청이 짧다, 메모리가 충분하다), 측정하지 않은 metric, limitation·future work에 적힌 부분을 봅니다.</>,
              <><Strong>실험 결과에서 튀는 부분.</Strong> 평균만 보지 말고 모델·데이터셋·설정별 결과를 봅니다. 특정 설정에서만 이득이 작거나 오히려 나빠지는 결과, 설명 없이 넘어간 결과가 있으면 왜 그런지 파고듭니다. 직접 돌려 본 결과에서도 찾을 수 있습니다.</>,
              <>
                <Strong>조건이 바뀌면.</Strong> SOTA가 실험한 조건 밖에서도 통하는지 봅니다.
                <ul className="mt-1 space-y-1 list-[circle] pl-5">
                  <li><Strong>새로운 domain·모델 특성:</Strong> dense LLM에서 나온 기법이 MoE, VLM, diffusion 모델에는 맞지 않을 수 있습니다.</li>
                  <li><Strong>더 큰 workload:</Strong> context 길이, batch 크기, 모델 크기가 커지면 병목이 바뀌어 효과가 달라질 수 있습니다.</li>
                  <li><Strong>다른 타겟 디바이스:</Strong> 서버 GPU를 가정한 기법이 메모리·전력이 제한된 엣지 기기(예: Jetson Orin)에서는 맞지 않을 수 있고, 그 반대도 마찬가지입니다.</li>
                </ul>
              </>,
            ]}
          />
          <Para className="mt-3">
            찾은 약점은 그대로 RQ의 근거가 됩니다. 예: &ldquo;기법 A는 4K context까지만 평가됐다. 32K 이상에서는 [병목]이 커져 이득이 줄어드는가? 줄어든다면 무엇을 바꿔야 하는가?&rdquo;
            약점을 찾았으면, 그 약점이 end-to-end에서 의미 있는 크기인지 아래 &lsquo;다룰 가치&rsquo;에서 확인합니다.
          </Para>
        </Sub>

        <Sub title="이미 해결된 문제인가">
          <Bullets
            items={[
              <><Strong>이미 해결된 문제라면</Strong> 바로 버리지 말고 위처럼 SOTA의 약점을 파고들어 RQ를 구체화하거나, RQ의 방향을 틀어 2로 돌아갑니다.</>,
              <><Strong>일부만 다뤄졌거나 아직 다뤄지지 않았다면</Strong> 바로 뛰어들지 말고, 다룰 가치가 있는 문제인지 먼저 따져 봅니다.</>,
            ]}
          />
        </Sub>

        <Sub title="다룰 가치가 있는 문제인가">
          <Para className="mb-3">
            아무도 다루지 않은 데는 이유가 있을 수 있습니다. 흔한 이유는 타겟한 부분이 전체에서 차지하는 비중이 작아서, 풀어도 전체 결과가 거의 달라지지 않는 경우입니다.
            컴퓨터구조 시간에 배운 Amdahl&rsquo;s law를 떠올리세요.
          </Para>
          <div className="p-4 border-l-4 mb-4" style={{ borderColor: "var(--accent)", backgroundColor: "var(--bg-secondary)" }}>
            <p className="text-sm" style={{ color: "var(--text-primary)" }}>
              전체 speedup = 1 / ((1 &minus; p) + p / s)
            </p>
            <p className="text-xs mt-1" style={{ color: "var(--text-muted)" }}>p: 타겟한 부분이 전체 시간에서 차지하는 비율, s: 그 부분의 speedup</p>
            <ul className="mt-3 space-y-1 text-xs" style={{ color: "var(--text-secondary)" }}>
              <li>· p = 10%이면, 그 부분을 무한히 빠르게 해도 전체는 1 / 0.9 &asymp; 1.11배, 즉 latency가 10%밖에 줄지 않습니다.</li>
              <li>· p = 60%이면, 그 부분을 2배만 빠르게 해도 전체가 1 / (0.4 + 0.3) &asymp; 1.43배 빨라집니다.</li>
            </ul>
          </div>
          <Bullets
            items={[
              <>그래서 <Strong>진짜 bottleneck</Strong>, 즉 end-to-end latency(또는 1에서 정한 metric)에서 큰 비중을 차지하는 부분을 타겟해야 합니다. 특정 kernel만 떼어 내 10배 빨라졌다는 결과는, 그 kernel이 전체의 몇 %인지와 함께 봐야 의미가 있습니다.</>,
              <>비중은 workload와 설정(prompt·context 길이, batch 크기 등)에 따라 달라집니다. 1에서 정한 workload로, SOTA를 적용한 상태에서 따져 봅니다. SOTA가 이미 줄여 놓은 병목이라면 남은 여지는 작습니다.</>,
              <>논문에 나온 수치로 먼저 가늠하고, 실제 비중은 4에서 profiling으로 측정합니다.</>,
            ]}
          />
        </Sub>

        <Sub title="AI로 찾아보기">
          <Para className="mb-3">
            아래 프롬프트의 [ ] 부분을 채워 웹 검색이 되는 AI(ChatGPT, Claude, Gemini 등)에 붙여 넣으면, 관련 논문과 SOTA, 다룰 가치에 대한 정리를 받을 수 있습니다.
            AI는 없는 논문을 지어내기도 하니 링크를 열어 실제로 있는지 확인하고, SOTA 논문과 내 RQ에 가장 가까운 논문은 직접 읽으세요.
            &ldquo;이미 해결됨&rdquo;, &ldquo;SOTA&rdquo;, &ldquo;비중&rdquo; 같은 AI의 판단도 직접 확인한 뒤에 받아들입니다.
          </Para>
          <CopyBlock text={paperSearchPrompt} />
        </Sub>
      </Section>

      <Section n={4} title="Preliminary 실험" desc="본격적으로 시작하기 전에, RQ가 해볼 만한지 작은 실험으로 빠르게 확인합니다.">
        <Bullets
          items={[
            <>3에서 찾은 기준 연구와 SOTA의 코드를 돌려 baseline을 확보합니다.</>,
            <>Profiling으로 타겟한 부분이 정한 workload의 end-to-end latency(또는 metric)에서 실제로 몇 %를 차지하는지 측정합니다 (PyTorch Profiler, Nsight Systems 등). SOTA를 적용한 상태에서 잽니다.</>,
            <>그 비중을 Amdahl&rsquo;s law에 넣어 <Strong>개선 여지(upper bound)</Strong>를 계산합니다. 타겟한 부분을 완전히 없애도 전체가 5%밖에 좋아지지 않는다면 다른 RQ를 찾는 편이 낫습니다.</>,
          ]}
        />
        <Next>개선 여지가 보이면 5로, 아니면 2로 돌아갑니다.</Next>
      </Section>

      <Section n={5} title="본격 실험 → 논문">
        <Bullets
          items={[
            <>해볼 만한 RQ가 생기면 실험을 설계해 baseline(기준 연구와 SOTA)과 end-to-end로 비교합니다. 주 metric과 함께 1에서 정한 조건(정확도 등)도 같이 측정해 보여 줍니다.</>,
            <>
              결과가 좋으면 정리해서 논문을 씁니다. 참고:{" "}
              <Link href="/guides/paper-outline-v2" className="hover:underline" style={{ color: "var(--accent)" }}>논문 Outline 작성 가이드라인</Link>,{" "}
              <Link href="/deadlines" className="hover:underline" style={{ color: "var(--accent)" }}>학회 마감일</Link>
            </>,
            <>결과가 안 나오면 왜 안 되는지 정리하고 2로 돌아가 다시 RQ를 찾습니다. 안 된 이유가 다음 RQ의 근거가 됩니다.</>,
          ]}
        />
      </Section>

      <Section title="미팅에서 공유하기" desc="위 과정은 혼자 다 끝낸 뒤에 가져오는 것이 아닙니다. 각 단계에서 생각한 것을 미팅에서 공유하고 의견을 나누세요.">
        <p className="text-sm font-semibold mb-2" style={{ color: "var(--text-primary)" }}>미팅에 가져올 것 (있는 것만)</p>
        <Bullets
          items={[
            "분야 · workload · metric 한 문장",
            "RQ와 근거",
            "SOTA(기준 연구와 최근 탑티어 논문), 그 약점, 내 RQ가 다른 점",
            "타겟한 부분이 end-to-end에서 차지하는 비중",
            "Preliminary 결과 (그래프 하나라도)",
            "다음에 해 볼 것",
          ]}
        />
      </Section>
    </div>
  );
}
