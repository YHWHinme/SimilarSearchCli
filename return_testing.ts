#!/usr/bin/env node
/**
 * Instagram tag discovery via Google Search with randomized multi-page fetching.
 *
 * Features:
 * - Always reads page 1 first (to check for matches)
 * - Fetches pages 1 + last 3 available Google pages
 * - Combines and deduplicates all discovered handles
 *
 * Instagram's tag pages no longer expose handles in the initial HTML response,
 * so we search Google with "site:instagram.com <tag>" to discover profiles.
 *
 * USAGE: DECODO_API_KEY=<key> TEST_QUERIES=tag1,tag2 node return_testing.ts
 */

import { DecodoClient, Target } from "@decodo/sdk-ts";

const client = new DecodoClient({ webScrapingApi: { token: process.env.DECODO_API_KEY || "" } });

// Instagram handles that are structural (not actual profiles)
const RESERVED = new Set(
  "p reel reels explore stories tv accounts directory about legal web developer _u popular tags locations direct challenge privacy terms press api help blog jobs media nba nbaallstar nba2k nbacares kingjames nyknicks spurs sixers nbaexperiences".split(" "),
);

/** Extract @handles from Instagram search results (titles contain "@handle"). */
function extractHandles(results: Array<{ title?: string; url?: string }>): string[] {
  const handles: string[] = [];

  for (const r of results) {
    if (!r) continue;
    // Pattern: "Name (@handle) • Instagram"
    const fromTitle = r.title?.match(/\(@([a-z0-9._]{1,30})\)/i);
    if (fromTitle && fromTitle[1]) handles.push(fromTitle[1].toLowerCase());

    // Pattern: instagram.com/handle URLs
    const fromUrl = r.url?.match(/instagram\.com\/([a-z0-9._]{1,30})(?:\/|$)/i);
    if (fromUrl && fromUrl[1]) handles.push(fromUrl[1].toLowerCase());
  }

  return [...new Set(handles)].filter((h) => !RESERVED.has(h));
}

/** Fetch a single Google page and return handles. Returns null on error. */
async function fetchGooglePage(tag: string, page: number): Promise<string[] | null> {
  const query = `site:instagram.com ${tag}`;
  const result = await client.webScrapingApi.scrape({
    target: Target.GoogleSearch,
    query,
    parse: true,
    page_from: page,
  });

  if (!result.results?.length) return null;
  const r = result.results[0]!; // TS confidence: length check above

  if (r.status_code >= 400) {
    console.log(`    Page ${page}: HTTP ${r.status_code}`);
    return null;
  }

  const content = typeof r.content === "object" ? r.content : JSON.parse(String(r.content));
  const organic = content?.results?.results?.organic ?? [];

  return extractHandles(organic);
}

/** Build page numbers: always page 1 + last 3 available pages. */
function samplePages(maxPage: number): number[] {
  const pages = new Set<number>([1]);

  // Last 3 available pages
  const lastThree = [Math.max(2, maxPage - 2), Math.max(3, maxPage - 1), maxPage].filter(
    (p) => p >= 1,
  );

  lastThree.forEach((p) => pages.add(p));
  return [...pages].sort((a, b) => a - b);
}

/** Search Google for Instagram profiles, sampling multiple random pages. */
async function searchTag(tag: string): Promise<{ pages: number; handles: string[] }> {
  // First, get page 1 to check for matches
  const page1Handles = await fetchGooglePage(tag, 1);
  console.log(`    Page 1: ${page1Handles?.length ?? 0} profiles`);

  // Sample pages: always page 1 + last 3 available (up to 10 total)
  const pagesToFetch = samplePages(10);

  // Fetch all selected pages in parallel
  const pageResults = await Promise.allSettled(pagesToFetch.map((p) => fetchGooglePage(tag, p)));

  // Collect all handles
  const allHandles = new Set<string>();
  for (const result of pageResults) {
    if (result.status === "fulfilled" && result.value) {
      for (const h of result.value) allHandles.add(h);
    }
  }

  return { pages: pagesToFetch.length, handles: [...allHandles].slice(0, 25) };
}

async function main(): Promise<void> {
  const apiKey = process.env.DECODO_API_KEY?.trim();
  if (!apiKey) {
    console.error("Missing DECODO_API_KEY");
    process.exit(1);
  }

  const queries = (process.env.TEST_QUERIES || "nba,baking,perfume")
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);

  console.log(`\n═══ Instagram Tag Discovery ║ Randomized Multi-Page ═══\n`);
  console.log(`Tags: ${queries.join(", ")}\n`);

  for (const tag of queries) {
    try {
      console.log(`Discovering @${tag}...`);
      const { pages, handles } = await searchTag(tag);
      console.log(`  → ${pages} page(s) checked, ${handles.length} unique profile(s)`);
      if (handles.length) console.log(`  → ${handles.join(", ")}`);
      else console.log(`  → (no profiles found)`);
    } catch (e) {
      console.log(`@${tag}: ERROR – ${(e as Error).message}`);
    }
  }

  console.log(`\n═══ Done ═══\n`);
}

main().catch((e) => {
  console.error("Error:", e.message);
  process.exit(1);
});