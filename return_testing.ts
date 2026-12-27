#!/usr/bin/env node
/**
 * return_testing.ts
 *
 * Test: Can Decodo's Target.Universal reach Instagram tag/explore pages
 * for account discovery?
 *
 * USAGE: DECODO_API_KEY=... node return_testing.ts
 * ENV:   TEST_QUERIES=nba,baking,perfume
 */

import { DecodoClient, Target } from "@decodo/sdk-ts";

const env = (k: string, d: string) =>
  process.env[k]?.trim() ? process.env[k].trim() : d;

const CONFIG = {
  decodo: {
    apiKey: env("DECODO_API_KEY", "YOUR_DECODO_API_KEY"),
    pool: env("DECODO_POOL", "standard") as "standard" | "premium",
    timeoutMs: 90_000,
    maxAttempts: 3,
  },
  testQueries: env("TEST_QUERIES", "nba,baking,perfume")
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean),
};

const decodoClient = new DecodoClient({
  webScrapingApi: {
    token: process.env.DECODO_API_KEY || "",
  },
  timeoutMs: CONFIG.decodo.timeoutMs,
});

const delay = (ms: number): Promise<void> => {
  const { promise, resolve } = Promise.withResolvers<void>();
  setTimeout(resolve, ms);
  return promise;
};

const log = (...a: unknown[]): void => console.log(...a);

async function scrape(
  url: string,
  opts: { pool?: string } = {},
): Promise<{ status: number; body: string }> {
  let lastError: Error | null = null;
  for (let a = 1; a <= CONFIG.decodo.maxAttempts; a++) {
    try {
      const result = await decodoClient.webScrapingApi.scrape({
        target: Target.Universal,
        url,
    proxy_pool: (opts.pool ?? CONFIG.decodo.pool) as "standard" | "premium",
        // minimal - no custom headers yet
      });
      if (!result.results?.length) {
        throw new Error("No results returned");
      }
      const r = result.results[0];
      if (r.status_code === 404) return { status: 404, body: "" };
      if (r.status_code >= 400) throw new Error(`Status ${r.status_code}`);
      const content =
        typeof r.content === "string" ? r.content : JSON.stringify(r.content ?? "");
      return { status: r.status_code, body: content };
    } catch (e: unknown) {
      const err = e as Error;
      console.error(`  attempt ${a}: ${err.message}`);
      lastError = err;
      await delay(500 * a);
    }
  }
  throw lastError ?? new Error("scrape failed");
}

/** Extract @handles from HTML/text. */
function extractHandles(text: string): string[] {
  const found = [...text.matchAll(/@([a-z0-9._]{1,30})/gi)].map((m) => m[1].toLowerCase());
  const reserved = new Set(
    "p reel reels explore stories tv accounts directory about legal web developer _u popular tags locations direct challenge privacy terms press api help blog jobs".split(
      " ",
    ),
  );
  return [...new Set(found)].filter((h) => !reserved.has(h));
}

async function main(): Promise<void> {
  if (CONFIG.decodo.apiKey === "YOUR_DECODO_API_KEY") {
    console.error("Missing DECODO_API_KEY. Set it and re-run.");
    process.exit(1);
  }

  log(`\n═══ Decodo Instagram tag discovery test ═══\n`);
  log(`Pool: ${CONFIG.decodo.pool}`);
  log(`Queries: ${CONFIG.testQueries.join(", ")}\n`);

  for (const q of CONFIG.testQueries) {
    log(`\n─── Tag page: /explore/tags/${q}/ ───`);
    const tagUrl = `https://www.instagram.com/explore/tags/${encodeURIComponent(q)}/`;
    try {
      const r = await scrape(tagUrl);
      const handles = extractHandles(r.body);
      log(`  status=${r.status}  bodyBytes=${r.body.length}  handles=${handles.length}`);
      if (handles.length) log(`    → ${handles.slice(0, 15).join(", ")}`);
      else log(`    (no handles)  preview: ${r.body.slice(0, 200).replace(/\s+/g, " ")}`);
    } catch (e: unknown) {
      const err = e as Error;
      log(`  ERROR: ${err.message}`);
    }
    await delay(500);
  }

  log(`\n═══ Done ═══\n`);
}

main()
  .then(() => process.exit(0))
  .catch((e: unknown) => {
    const err = e as Error;
    console.error("Fatal:", err.message);
    process.exit(1);
  });