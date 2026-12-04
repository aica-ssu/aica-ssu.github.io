// 연구실 학생용 비공개 페이지: 스스로 연구 주제를 찾아 첫 실험까지 가는 방법.
// 메뉴와 /guides 목록에 링크하지 않고 검색엔진 수집도 막는다 (public/robots.txt). 주소를 받은 사람만 본다.
import Link from "next/link";
import type { Metadata } from "next";
import CopyBlock from "@/components/CopyBlock";

export const metadata: Metadata = {
  title: "How to start my own research? - AICA Lab",
  robots: { index: false, follow: false, nocache: true, googleBot: { index: false, follow: false } },
};

// 흥미로운 내용·RQ 로 최신 논문을 찾고, 이미 해결된 문제인지 판단받는 AI 프롬프트 (3단계)
const paperSearchPrompt = `나는 AI 시스템·컴퓨터 구조 분야를 공부하고 있는 학생이야. 아래는 내가 공부하면서 흥미롭게 느낀 내용과, 공부하면서 생긴 Research Question(RQ)이야.

## 흥미롭게 느낀 내용
- [예: LLM의 decode 단계는 memory-bound라서 GPU 연산 유닛이 대부분 놀고 있다는 점]
- [ ]

## 내 Research Question (최소 1개)
- RQ1: [예: KV cache를 4-bit로 양자화하면 decode는 얼마나 빨라지고, 정확도는 얼마나 떨어질까?]
- RQ2: [ ]

## 요청
RQ마다 관련된 최근 3년 이내 논문을 웹에서 직접 검색해서 5~10편씩 찾아 줘. 내 분야의 탑티어 학회(예: ISCA, MICRO, HPCA, ASPLOS, OSDI, SOSP, MLSys, NeurIPS, ICML, ICLR, CVPR)에 실린 논문을 우선하고, 최신 arXiv 논문도 포함해 줘.

논문마다 아래 내용을 표로 정리해 줘.
1. 제목, 학회(또는 arXiv)와 연도, 링크
2. 내 RQ와 어떻게 관련되는지 1~2문장
3. 이 논문이 해결한 것과 남겨 둔 한계 (논문의 limitation·future work 기준)

마지막으로 RQ마다
- 이미 해결된 문제인지, 일부만 다뤄졌는지, 아직 거의 다뤄지지 않았는지 판단하고 근거가 된 논문을 적어 줘.
- 이미 해결된 문제라면, 더 구체적으로 좁히거나 방향을 바꾼 RQ 후보를 2~3개 제안해 줘.

검색으로 실제 확인한 논문만 적어 줘. 링크로 확인할 수 없는 논문은 빼 줘.`;

const flow: { title: string; sub: string; back?: string }[] = [
  { title: "범위 정하기", sub: "분야 · workload · metric" },
  { title: "RQ 던지기", sub: "질문과 근거" },
  { title: "최신 연구 찾기", sub: "이미 해결된 문제인지", back: "이미 해결됐으면 → 2" },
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
      "조건 예: 정확도 손실 1%p 이내",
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

function Bullets({ items }: { items: React.ReactNode[] }) {
  return (
    <ul className="space-y-1.5 list-disc pl-5 text-sm leading-relaxed" style={{ color: "var(--text-secondary)" }}>
      {items.map((it, i) => <li key={i}>{it}</li>)}
    </ul>
  );
}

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
        <p className="text-xs mt-3" style={{ color: "var(--text-muted)" }}>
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

      <Section n={3} title="최신 연구 찾기 → RQ 다듬기" desc="RQ마다 관련 최신 연구를 찾아, 이미 해결된 문제인지 확인합니다.">
        <Bullets
          items={[
            <><Strong>이미 해결된 문제라면</Strong> 더 detail하게 들어가거나(그 논문이 다루지 않은 조건·workload·하드웨어, limitation과 future work에 적힌 부분), RQ의 방향을 틀어 2로 돌아갑니다.</>,
            <><Strong>일부만 다뤄졌거나 아직 다뤄지지 않았다면</Strong> 4로 넘어갑니다.</>,
          ]}
        />
        <p className="text-sm mt-5 mb-3 leading-relaxed" style={{ color: "var(--text-secondary)" }}>
          아래 프롬프트의 [ ] 부분을 채워 웹 검색이 되는 AI(ChatGPT, Claude, Gemini 등)에 붙여 넣으면, 관련 논문 목록과 RQ별 판단을 받을 수 있습니다.
          AI는 없는 논문을 지어내기도 하니 링크를 열어 실제로 있는지 확인하고, 내 RQ와 가장 가까운 논문 몇 편은 직접 읽으세요.
          &ldquo;이미 해결됨&rdquo;이라는 AI의 판단도 직접 읽고 확인한 뒤에 받아들입니다.
        </p>
        <CopyBlock text={paperSearchPrompt} />
      </Section>

      <Section n={4} title="Preliminary 실험" desc="본격적으로 시작하기 전에, RQ가 해볼 만한지 작은 실험으로 빠르게 확인합니다.">
        <Bullets
          items={[
            <>Profiling으로 문제가 실제로 있는지, 전체에서 얼마나 큰지 측정합니다 (PyTorch Profiler, Nsight Systems 등).</>,
            <>문제를 완전히 없앤 이상적인 경우를 가정해 <Strong>개선 여지(upper bound)</Strong>를 계산합니다. 병목을 다 없애도 5%밖에 좋아지지 않는다면 다른 RQ를 찾는 편이 낫습니다.</>,
            <>관련 오픈소스를 돌려 비교 대상(baseline)을 확보합니다.</>,
          ]}
        />
        <Next>개선 여지가 보이면 5로, 아니면 2로 돌아갑니다.</Next>
      </Section>

      <Section n={5} title="본격 실험 → 논문">
        <Bullets
          items={[
            <>해볼 만한 RQ가 생기면 실험을 설계해 baseline과 비교합니다.</>,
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
            "찾은 관련 연구와, 내 RQ와의 차이",
            "Preliminary 결과 (그래프 하나라도)",
            "다음에 해 볼 것",
          ]}
        />
      </Section>
    </div>
  );
}
