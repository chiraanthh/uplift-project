import type { Metadata } from "next";
import { Mukta } from "next/font/google";

import { MetaProvider } from "@/components/app/meta-provider";
import { ApiBanner, SiteFooter, SiteHeader } from "@/components/app/shell";
import { Toaster } from "@/components/ui/sonner";
import { TooltipProvider } from "@/components/ui/tooltip";
import "./globals.css";

// Mukta (Ek Type, India): humanist sans with a proper ₹ glyph and Devanagari support.
const mukta = Mukta({ variable: "--font-mukta", subsets: ["latin"], weight: ["400", "500", "600", "700"] });

export const metadata: Metadata = {
  title: "Uplift planner: e-mail the customers it will change",
  description: "Rank customers by how much an e-mail changes their behaviour, set a budget, download the list.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en-IN" className={`${mukta.variable} h-full antialiased`}>
      <body className="flex min-h-full flex-col">
        <MetaProvider>
          <TooltipProvider>
            <SiteHeader />
            <ApiBanner />
            <main className="flex-1">{children}</main>
            <SiteFooter />
            <Toaster position="bottom-right" />
          </TooltipProvider>
        </MetaProvider>
      </body>
    </html>
  );
}
