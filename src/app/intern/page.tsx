import Link from "next/link";
import { Metadata } from "next";
import StudyGuide from "@/components/StudyGuide";

export const metadata: Metadata = {
  title: "인턴 지원자 학습 가이드 - AICA Lab",
};

// 인턴 지원자에게 안내하던 주소. 내용은 Join 페이지의 사전 학습 가이드와 같다 (src/data/study.ts).
export default function InternGuidePage() {
  return (
    <div className="max-w-4xl mx-auto px-4 py-16">
      <h1 className="text-3xl font-bold mb-1" style={{ color: "var(--text-primary)" }}>
        AICA Lab 학습 가이드
      </h1>
      <p className="text-sm mb-8" style={{ color: "var(--text-secondary)" }}>
        연구 인턴십을 지원하거나, 연구실에서 다루는 주제를 미리 공부하고 싶은 학부생을 위한 가이드입니다. 같은 내용이{" "}
        <Link href="/recruiting#prep" className="hover:underline" style={{ color: "var(--accent)" }}>
          Join 페이지
        </Link>
        에도 있습니다.
      </p>
      <StudyGuide />
    </div>
  );
}
