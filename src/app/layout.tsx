import type { Metadata } from "next";
import type { ReactNode } from "react";
import "./globals.css";

export const metadata: Metadata = {
  title: "OmniStress-VLM · Parametric Visual Reasoning & Stress-Testing Benchmark",
  description:
    "Visual Task Factory: programmatic image generators with 100% verified ground truth, four levels of adversarial visual stress, an async multi-model VLM evaluation harness, and a diagnostic dashboard with breaking-point matrix and model arena.",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body className="antialiased">{children}</body>
    </html>
  );
}
