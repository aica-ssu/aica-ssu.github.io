import type { Publication } from "@/data/publications";

// 연구 분야. Research 페이지(/research, /research/<slug>), 홈, Join 페이지가 함께 쓴다.
// - match: publications.ts 의 논문 중 이 분야에 속하는 것 (태그·제목 기준, 새 논문은 자동 반영)
// - study: 이 분야를 공부하려는 학생을 위한 학습 가이드 (공통 사전 학습은 src/data/study.ts)
// - news: 관련 기사. 관련도 높은 순으로 적는다 (Join 페이지는 앞의 3건만, 화면에는 날짜순으로 표시)

export interface StudyLink {
  title: string;
  url?: string;
  note?: string;
}

export interface StudyPaper {
  title: string;
  venue: string; // 예: "SOSP 2023"
  url: string;
  note: string;
}

export interface Article {
  title: string;
  source: string;
  date: string; // YYYY-MM-DD
  url: string;
}

export interface ResearchArea {
  slug: string;
  title: string;
  titleKo: string;
  description: string;
  descriptionKo: string;
  image?: string;
  topics: string[];
  match: (p: Publication) => boolean;
  study: {
    concepts: string[];
    courses: StudyLink[];
    papers: StudyPaper[];
    tools: StudyLink[];
  };
  news: Article[];
}

const has = (p: Publication, ...tags: Publication["tags"]) => tags.some((t) => p.tags.includes(t));

export const researchAreas: ResearchArea[] = [
  {
    slug: "edge-ai",
    title: "Edge AI System Design & Optimization",
    titleKo: "Edge AI 시스템 설계 및 최적화",
    description:
      "Making LLMs, Mixture-of-Experts (MoE) models, and other DNNs run fast and energy-efficiently on memory-limited GPUs and edge devices — for both inference and on-device training — through system-level scheduling, memory management, quantization, and hardware acceleration.",
    descriptionKo:
      "메모리가 제한된 GPU와 엣지 디바이스에서 LLM, MoE 등 AI 모델의 추론과 학습을 빠르고 에너지 효율적으로 수행하는 기법을 연구합니다. 시스템 수준의 스케줄링과 메모리 관리, 양자화, 하드웨어 가속을 함께 다룹니다.",
    image: "/images/research/edge-ai.png",
    topics: ["LLM/MoE Inference", "On-device LLM Training", "Model Quantization", "Edge Devices", "Neural Processing Unit"],
    match: (p) => has(p, "AI", "Edge", "Quantization") && !has(p, "ECC"),
    study: {
      concepts: [
        "LLM 추론 과정: prefill과 decode 단계, KV cache, decode 단계가 memory-bound인 이유 (roofline 모델)",
        "양자화(PTQ/QAT, INT8·INT4), 가지치기, 지식 증류 등 모델 경량화 기법",
        "Mixture-of-Experts(MoE) 구조와, GPU 메모리가 부족할 때 expert를 오프로딩·캐싱하는 방법",
        "GPU 메모리 계층과 CPU-GPU 간 데이터 이동, 엣지 디바이스의 unified memory 구조",
        "엣지에서의 학습·미세조정: LoRA 등 PEFT, activation 메모리, 레이어 단위 병렬화",
        "성능·전력 측정: PyTorch Profiler, Nsight Systems, 디바이스 전력 측정",
      ],
      courses: [
        { title: "MIT 6.5940 TinyML and Efficient Deep Learning Computing (Fall 2024)", url: "https://hanlab.mit.edu/courses/2024-fall-65940", note: "양자화·가지치기·LLM 효율화. 공통 사전 학습의 EfficientML 강의를 이 분야 관점에서 다시 깊게 보기" },
        { title: "CMU Deep Learning Systems (dlsyscourse.org)", url: "https://dlsyscourse.org", note: "딥러닝 프레임워크가 내부에서 어떻게 동작하는지 직접 구현하며 배우는 강의" },
        { title: "Andrej Karpathy, Let's build GPT: from scratch, in code, spelled out", url: "https://www.youtube.com/watch?v=kCc8FmEb1nY", note: "GPT 구조를 코드로 처음부터 만들어 보며 LLM 동작을 이해" },
      ],
      papers: [
        { title: "Efficient Memory Management for Large Language Model Serving with PagedAttention", venue: "SOSP 2023", url: "https://doi.org/10.1145/3600006.3613165", note: "KV cache를 페이지 단위로 관리하는 vLLM의 핵심 아이디어" },
        { title: "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness", venue: "NeurIPS 2022", url: "https://arxiv.org/abs/2205.14135", note: "메모리 접근을 줄여 attention을 빠르게 하는, 하드웨어를 고려한 알고리즘 설계의 대표 사례" },
        { title: "AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration", venue: "MLSys 2024", url: "https://arxiv.org/abs/2306.00978", note: "on-device LLM을 위한 4-bit weight 양자화 (MLSys 2024 Best Paper)" },
        { title: "LLM in a flash: Efficient Large Language Model Inference with Limited Memory", venue: "ACL 2024", url: "https://doi.org/10.18653/v1/2024.acl-long.678", note: "DRAM이 부족할 때 flash에 둔 weight를 불러오며 LLM을 추론하는 기법" },
        { title: "Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity", venue: "JMLR 2022", url: "https://arxiv.org/abs/2101.03961", note: "Mixture-of-Experts 구조의 기본" },
        { title: "LoRA: Low-Rank Adaptation of Large Language Models", venue: "arXiv 2021", url: "https://arxiv.org/abs/2106.09685", note: "적은 메모리로 LLM을 미세조정하는 PEFT의 기본" },
      ],
      tools: [
        { title: "PyTorch Profiler", url: "https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html", note: "연산별 시간·메모리 측정" },
        { title: "Hugging Face Transformers", url: "https://github.com/huggingface/transformers", note: "LLM·VLM 모델 로딩과 실험" },
        { title: "vLLM", url: "https://github.com/vllm-project/vllm", note: "LLM 서빙 엔진 (PagedAttention)" },
        { title: "llama.cpp", url: "https://github.com/ggml-org/llama.cpp", note: "CPU·엣지 디바이스용 경량 LLM 추론" },
        { title: "NVIDIA Nsight Systems", url: "https://developer.nvidia.com/nsight-systems", note: "GPU 커널·메모리 이동 타임라인 분석" },
        { title: "NVIDIA Jetson + jtop", url: "https://github.com/rbonghi/jetson_stats", note: "엣지 GPU 보드의 사용률·전력 모니터링" },
      ],
    },
    news: [
      { title: "FreeToken Unlocks Frontier MoE Inference on Consumer Hardware via Dynamic Co-Execution", source: "InfoQ", date: "2026-08-29", url: "https://www.infoq.com/news/2026/08/freetoken-local-inference/" },
      { title: "The AI Inference Revolution Is Here", source: "IEEE Spectrum", date: "2026-09-15", url: "https://spectrum.ieee.org/inference-hardware-revolution" },
      { title: "디노티시아, 메모리 병목 해결할 KV 캐시 20배 압축기술 'STAR-KV' 공개", source: "ZDNet Korea", date: "2026-07-02", url: "https://zdnet.co.kr/view/?no=20260702091150" },
      { title: "[스냅드래곤 서밋 2026] 퀄컴 \"인식 중심 AI, 생성형 AI를 거쳐 에이전틱 AI로 발전\"", source: "아이뉴스24", date: "2026-09-26", url: "https://inews24.com/view/2009076" },
      { title: "삼성전자, 퀄컴서 LPDDR6 업계 첫 검증…AI폰 공략 '속도'", source: "데일리안", date: "2026-09-23", url: "https://www.dailian.co.kr/news/view/1694099/" },
    ],
  },
  {
    slug: "robust-memory",
    title: "Robust Memory Systems",
    titleKo: "강건한 메모리 시스템",
    description:
      "Designing error correction codes (ECC) and refresh techniques that keep HBM and DRAM reliable and energy-efficient, exploiting the characteristics of AI workloads such as quantized DNN inference.",
    descriptionKo:
      "HBM, DDR5 등 최신 메모리의 신뢰성을 높이는 ECC 기법을 개발하고, 양자화된 DNN 추론 같은 AI 워크로드의 데이터 특성을 활용해 refresh 에너지를 줄이는 기법을 연구합니다.",
    image: "/images/research/robust-memory.png",
    topics: ["Error Correction Code (ECC)", "Reliability", "HBM Refresh Optimization", "Memory for AI"],
    match: (p) => has(p, "ECC") || (has(p, "Memory") && /refresh|error|resilien|reliab|retention/i.test(p.title)),
    study: {
      concepts: [
        "DRAM 구조: channel·rank·bank·row·column, 주요 타이밍, refresh와 retention time",
        "HBM 구조(3D 적층, TSV, pseudo-channel)와 DDR5·LPDDR5와의 차이",
        "ECC 기초: Hamming 부호(SEC-DED), BCH·Reed-Solomon, Chipkill, DDR5 on-die ECC",
        "메모리 오류 모델: transient/permanent fault, retention error, RowHammer, 실제 데이터센터 오류 통계",
        "AI 워크로드 관점의 신뢰성: 양자화된 정수 값 분포, 0이 많은 데이터, 모델의 오류 내성",
        "OS 메모리 관리: 페이지와 hugepage, 고장 난 메모리 영역을 격리(page offlining)하는 방법",
      ],
      courses: [
        { title: "ETH Zürich Computer Architecture (Prof. Onur Mutlu)", url: "https://safari.ethz.ch/architecture/", note: "DRAM, refresh, RowHammer, 메모리 컨트롤러 강의 자료와 영상" },
        { title: "Onur Mutlu Lectures (YouTube)", url: "https://www.youtube.com/@OnurMutluLectures", note: "위 강의를 포함한 메모리 시스템 강의 영상 모음" },
        { title: "B. Jacob, S. Ng, D. Wang, Memory Systems: Cache, DRAM, Disk (Morgan Kaufmann)", note: "DRAM 구조와 접근 프로토콜을 자세히 다루는 교재" },
        { title: "S. Lin, D. J. Costello, Error Control Coding, 2nd ed. (2004)", note: "Hamming, BCH, Reed-Solomon 등 부호 이론 교재" },
      ],
      papers: [
        { title: "Flipping Bits in Memory Without Accessing Them: An Experimental Study of DRAM Disturbance Errors", venue: "ISCA 2014", url: "https://doi.org/10.1109/ISCA.2014.6853210", note: "RowHammer 현상을 처음 체계적으로 보인 논문" },
        { title: "RAIDR: Retention-Aware Intelligent DRAM Refresh", venue: "ISCA 2012", url: "https://doi.org/10.1109/ISCA.2012.6237001", note: "row마다 다른 retention time을 이용해 refresh를 줄이는 고전" },
        { title: "DRAM Errors in the Wild: A Large-Scale Field Study", venue: "SIGMETRICS 2009", url: "https://doi.org/10.1145/1555349.1555372", note: "실제 서버 DRAM 오류 통계 분석" },
        { title: "Revisiting Memory Errors in Large-Scale Production Data Centers: Analysis and Modeling of New Trends from the Field", venue: "DSN 2015", url: "https://doi.org/10.1109/DSN.2015.57", note: "대규모 데이터센터의 메모리 오류 경향 분석" },
        { title: "Bamboo ECC: Strong, Safe, and Flexible Codes for Reliable Computer Memory", venue: "HPCA 2015", url: "https://doi.org/10.1109/HPCA.2015.7056025", note: "Reed-Solomon 기반 메모리 ECC 설계" },
        { title: "XED: Exposing On-Die Error Detection Information for Strong Memory Reliability", venue: "ISCA 2016", url: "https://doi.org/10.1109/ISCA.2016.38", note: "on-die ECC 정보를 시스템 ECC와 결합" },
      ],
      tools: [
        { title: "Ramulator 2.0", url: "https://github.com/CMU-SAFARI/ramulator2", note: "DRAM·HBM 시뮬레이터" },
        { title: "DRAMSim3", url: "https://github.com/umd-memsys/DRAMSim3", note: "DRAM 타이밍·전력 시뮬레이터" },
        { title: "DRAMPower", url: "https://github.com/tukl-msd/DRAMPower", note: "DRAM 명령 단위 전력 계산" },
        { title: "Python 오류 주입 실험", note: "ECC 부호화·복호화를 직접 구현하고 무작위 오류를 넣어 정정률을 확인" },
      ],
    },
    news: [
      { title: "Micron Warns AI Memory Wall Worsens; Cites HBM in 17% of Meta Llama 3 Training Interruptions", source: "TrendForce", date: "2026-08-25", url: "https://www.trendforce.com/news/2026/08/25/news-micron-warns-ai-memory-wall-worsens-cites-hbm-in-17-of-meta-llama-3-training-interruptions/" },
      { title: "Silent Data Errors Redefine Test Coverage And Fleet Maintenance Strategies", source: "Semiconductor Engineering", date: "2026-09-10", url: "https://semiengineering.com/silent-data-errors-redefine-test-coverage-and-fleet-maintenance-strategies/" },
      { title: "엔비디아(NVIDIA) 보안 뚫렸다… 신종 'GPUThor' 공격에 최고 관리자 권한 빼앗겨", source: "보안뉴스", date: "2026-08-28", url: "https://www.boannews.com/news/articleView.html?idxno=145526" },
      { title: "유창식 교수 \"맞춤형 D램 수요 폭발…D램 팹리스·파운드리 분업화 시대 올 것\"", source: "ZDNet Korea", date: "2026-10-15", url: "https://zdnet.co.kr/view/?no=20261015151345" },
    ],
  },
  {
    slug: "nextgen-memory",
    title: "Next-Generation Memory Architecture",
    titleKo: "차세대 메모리 아키텍처",
    description:
      "Exploring Processing-in-Memory (PIM) and Computing-in-Memory (CIM) for LLM and quantized DNN acceleration, monolithic 3D integration, hybrid SRAM/MRAM memories, and emerging non-volatile memory technologies.",
    descriptionKo:
      "LLM 추론과 양자화 DNN 가속을 위한 PIM/CIM 구조, Monolithic 3D 집적, SRAM/MRAM 하이브리드 메모리, 차세대 비휘발성 메모리 기반 시스템을 연구합니다.",
    image: "/images/research/nextgen-memory.png",
    topics: ["Processing-in-Memory (PIM)", "Computing-in-Memory (CIM)", "PIM for LLM Inference", "Monolithic 3D Integration", "SRAM/MRAM Hybrid", "FeRAM, STT-MRAM, ReRAM"],
    match: (p) => has(p, "PIM/CIM", "Arch"),
    study: {
      concepts: [
        "메모리 벽(memory wall)과 데이터 이동 비용, roofline 모델",
        "PIM의 종류: bank 옆에 연산기를 두는 near-bank PIM, 메모리 셀 배열에서 직접 곱셈·누산을 하는 CIM",
        "LLM decode 단계의 attention·GEMV가 PIM에 잘 맞는 이유",
        "DNN 가속기 dataflow (weight/output stationary, systolic array)",
        "차세대 메모리 소자 특성: STT-MRAM, ReRAM, FeRAM, PCM의 읽기·쓰기 지연과 에너지, 내구성",
        "3D 집적: TSV 기반 적층과 monolithic 3D의 차이",
      ],
      courses: [
        { title: "V. Sze, Y.-H. Chen, T.-J. Yang, J. Emer, Efficient Processing of Deep Neural Networks (2020)", url: "https://doi.org/10.1007/978-3-031-01766-7", note: "DNN 가속기 설계의 표준 교재" },
        { title: "MIT 6.5930/1 Hardware Architecture for Deep Learning", url: "https://csg.csail.mit.edu/6.5930/", note: "위 교재 저자들의 강의" },
        { title: "ETH Zürich Computer Architecture (Prof. Onur Mutlu)", url: "https://safari.ethz.ch/architecture/", note: "Processing-in-Memory 강의 포함" },
      ],
      papers: [
        { title: "A Modern Primer on Processing in Memory", venue: "Springer 2022", url: "https://arxiv.org/abs/2012.03112", note: "PIM 전반을 정리한 입문 자료" },
        { title: "Hardware Architecture and Software Stack for PIM Based on Commercial DRAM Technology", venue: "ISCA 2021", url: "https://doi.org/10.1109/ISCA52012.2021.00013", note: "상용 DRAM 기반 PIM(HBM-PIM)의 하드웨어·소프트웨어 구조" },
        { title: "AttAcc! Unleashing the Power of PIM for Batched Transformer-based Generative Model Inference", venue: "ASPLOS 2024", url: "https://doi.org/10.1145/3620665.3640422", note: "LLM attention을 PIM으로 처리" },
        { title: "NeuPIMs: NPU-PIM Heterogeneous Acceleration for Batched LLM Inferencing", venue: "ASPLOS 2024", url: "https://doi.org/10.1145/3620666.3651380", note: "NPU와 PIM을 함께 쓰는 LLM 추론" },
        { title: "ISAAC: A Convolutional Neural Network Accelerator with In-Situ Analog Arithmetic in Crossbars", venue: "ISCA 2016", url: "https://doi.org/10.1109/ISCA.2016.12", note: "crossbar 아날로그 연산 기반 CIM 가속기" },
        { title: "Eyeriss: A Spatial Architecture for Energy-Efficient Dataflow for Convolutional Neural Networks", venue: "ISCA 2016", url: "https://doi.org/10.1109/ISCA.2016.40", note: "DNN 가속기 dataflow 개념의 기본" },
      ],
      tools: [
        { title: "Samsung PIMSimulator", url: "https://github.com/SAITPublic/PIMSimulator", note: "HBM-PIM 시뮬레이터" },
        { title: "AttAcc simulator", url: "https://github.com/scale-snu/attacc_simulator", note: "LLM 추론용 PIM 시스템 시뮬레이터" },
        { title: "PrIM benchmarks", url: "https://github.com/CMU-SAFARI/prim-benchmarks", note: "실제 PIM 시스템(UPMEM)용 벤치마크" },
        { title: "NeuroSim", url: "https://github.com/neurosim", note: "CIM 기반 DNN 가속기 평가" },
        { title: "NVSim", url: "https://github.com/SEAL-UCSB/NVSim", note: "비휘발성 메모리의 면적·지연·에너지 모델" },
        { title: "CACTI", url: "https://github.com/HewlettPackard/cacti", note: "SRAM 캐시·DRAM의 면적·지연·에너지 모델" },
        { title: "gem5", url: "https://www.gem5.org", note: "전체 시스템 아키텍처 시뮬레이터" },
      ],
    },
    news: [
      { title: "[창간기획]HBM 다음 메모리 기술 'PIM'…추론·온디바이스 핵심축 부상", source: "전자신문", date: "2026-09-22", url: "https://www.etnews.com/20260914000445" },
      { title: "Hot Chips 2026: Samsung reveals a three-phase HBM roadmap that puts logic and compute inside memory", source: "Tom's Hardware", date: "2026-09-01", url: "https://www.tomshardware.com/tech-industry/semiconductors/hot-chips-2026-samsung-reveals-a-three-phase-hbm-roadmap-that-puts-logic-and-compute-inside-memory-zhbm-ultimately-stacks-dram-directly-on-top-of-the-processor" },
      { title: "HBM만으론 부족…AI 메모리 계층화 경쟁 본격화", source: "디지털데일리", date: "2026-11-18", url: "https://www.ddaily.co.kr/page/view/2026111816294526614" },
      { title: "Qualcomm Has Eyes On The AI Inference Datacenter With HBC And AI250", source: "The Next Platform", date: "2026-11-02", url: "https://www.nextplatform.com/ai/2026/11/02/qualcomm-has-eyes-on-the-ai-inference-datacenter-with-hbc-and-ai250/5306954" },
      { title: "Samsung CXL Memory Pooling Demo With AMD at OCP 2026 Claims 38 Percent Lower TTFT and 3.3x Goodput for Agentic AI", source: "StorageReview", date: "2026-10-15", url: "https://www.storagereview.com/news/samsung-cxl-memory-pooling-amd-ocp-2026-cmm-d-agentic-ai" },
    ],
  },
  {
    slug: "thermal",
    title: "Thermal-Aware System Optimization",
    titleKo: "발열을 고려한 시스템 최적화",
    description: "Developing thermal modeling methodologies and thermal-aware microarchitecture designs for mobile processors and 3D stacked systems.",
    descriptionKo: "모바일 프로세서 및 3D 적층 시스템의 열 모델링 및 발열을 고려한 설계 기법을 연구합니다.",
    image: "/images/research/thermal.png",
    topics: ["Thermal Modeling", "Temperature-Aware Refresh", "Chiplet Thermal Management"],
    match: (p) => has(p, "Thermal"),
    study: {
      concepts: [
        "전력 소모: dynamic power(CV²f)와 leakage power, 온도가 오르면 leakage가 커지는 관계",
        "열 저항·열 용량으로 칩 온도를 계산하는 compact thermal(RC) 모델",
        "DVFS, thermal throttling, dark silicon",
        "3D 적층·칩렛·HBM의 열 문제와, 고온에서 DRAM refresh 주기가 짧아지는 이유",
        "모바일 AP의 열 관리와 측정 (온도 센서, 열화상 카메라)",
      ],
      courses: [
        { title: "J. Hennessy, D. Patterson, Computer Architecture: A Quantitative Approach", note: "1장의 전력·에너지 추세 부분부터" },
        { title: "ETH Zürich Computer Architecture (Prof. Onur Mutlu)", url: "https://safari.ethz.ch/architecture/", note: "프로세서·메모리 구조 전반" },
      ],
      papers: [
        { title: "Temperature-Aware Microarchitecture", venue: "ISCA 2003", url: "https://doi.org/10.1145/859618.859620", note: "아키텍처 수준 열 관리 연구의 출발점" },
        { title: "HotSpot: A Compact Thermal Modeling Methodology for Early-Stage VLSI Design", venue: "IEEE TVLSI 2006", url: "https://doi.org/10.1109/TVLSI.2006.876103", note: "가장 널리 쓰이는 아키텍처용 열 모델" },
        { title: "Dark Silicon and the End of Multicore Scaling", venue: "ISCA 2011", url: "https://doi.org/10.1145/2000064.2000108", note: "전력·열 제약이 프로세서 설계를 어떻게 제한하는지" },
        { title: "McPAT: An Integrated Power, Area, and Timing Modeling Framework for Multicore and Manycore Architectures", venue: "MICRO 2009", url: "https://doi.org/10.1145/1669112.1669172", note: "프로세서 전력 모델링 도구" },
      ],
      tools: [
        { title: "HotSpot", url: "https://github.com/uvahotspot/HotSpot", note: "칩 온도 시뮬레이터" },
        { title: "3D-ICE", url: "https://www.epfl.ch/labs/esl/research/open-source-software-projects/3d-ice/", note: "3D 적층 칩 열 시뮬레이터" },
        { title: "McPAT", url: "https://github.com/HewlettPackard/mcpat", note: "프로세서 전력 모델" },
        { title: "gem5", url: "https://www.gem5.org", note: "성능 시뮬레이션 결과를 전력·열 모델의 입력으로 사용" },
      ],
    },
    news: [
      { title: "AI Interposers Grow Larger, Raising HBM4E Cooling Challenges: How Samsung, SK hynix Are Responding", source: "TrendForce", date: "2026-10-12", url: "https://www.trendforce.com/news/2026/10/12/news-ai-interposers-grow-larger-raising-hbm4e-cooling-challenges-how-samsung-sk-hynix-are-responding/" },
      { title: "Stacking Chips Sideways Gives AI More Memory", source: "IEEE Spectrum", date: "2026-07-08", url: "https://spectrum.ieee.org/stacking-chips-sideways" },
      { title: "“AI 시대 핵심 병목은 발열”…반도체 ‘열 잡기’ 경쟁", source: "뉴스토마토", date: "2026-09-02", url: "https://newstomato.com/ReadNews.aspx?no=1312290" },
      { title: "반도체 패키징 전문가, “AI 인프라 최대 병목은 '열'…AI로 해결해야” 한 목소리", source: "전자신문", date: "2026-08-20", url: "https://www.etnews.com/20260820000339" },
      { title: "\"액체냉각, AI칩 적용비중 올해 첫 50% 돌파\"", source: "ZDNet Korea", date: "2026-08-17", url: "https://zdnet.co.kr/view/?no=20260817161731" },
    ],
  },
];

export function getArea(slug: string) {
  return researchAreas.find((a) => a.slug === slug);
}
