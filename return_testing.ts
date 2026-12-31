#!/usr/bin/env node
/**
 * Instagram tag discovery via Google Search.
 *
 * Collects exactly 5 profile handles per tag, spreading them across Google pages:
 *   profile 1-2 from page 1
 *   profile 3 from page 2
 *   profile 4 from page 3
 *   profile 5 from page 4
 *
 * This avoids returning the same few profiles every time.
 *
 * USAGE: DECODO_API_KEY=<key> TEST_QUERIES=tag1,tag2 node return_testing.ts
 */

import { DecodoClient, Target } from "@decodo/sdk-ts";

const client = new DecodoClient({ webScrapingApi: { token: process.env.DECODO_API_KEY || "" } });

// Instagram handles that are structural (not actual profiles)
const RESERVED = new Set(
  "p reel reels explore stories tv accounts directory about legal web developer _u popular tags locations direct challenge privacy terms press api help blog jobs media".split(" "),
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

/** Fetch one Google page and return Instagram handles. */
async function fetchGooglePage(tag: string, page: number): Promise<string[]> {
  const query = `site:instagram.com ${tag}`;
  const result = await client.webScrapingApi.scrape({
    target: Target.GoogleSearch,
    query,
    parse: true,
    page_from: page,
  });

  if (!result.results?.length) return [];
  const r = result.results[0]!;

  if (r.status_code >= 400) {
    console.log(`    Page ${page}: HTTP ${r.status_code}`);
    return [];
  }

  const content = typeof r.content === "object" ? r.content : JSON.parse(String(r.content));
  const organic = content?.results?.results?.organic ?? [];

  return extractHandles(organic);
}

/** Collect 5 handles across pages, taking 1 handle per page after the first 2 from page 1. */
async function collectProfiles(tag: string, targetCount: number = 5): Promise<string[]> {
  const collected: string[] = [];
  let page = 1;

  while (collected.length < targetCount && page <= 10) {
    const handles = await fetchGooglePage(tag, page);
    console.log(`    Page ${page}: ${handles.length} profiles`);

    if (page === 1) {
      // Take first 2 from page 1
      for (const h of handles) {
        if (collected.length >= 2) break;
        if (!collected.includes(h)) collected.push(h);
      }
    } else {
      // Take 1 handle from each subsequent page
      for (const h of handles) {
        if (collected.includes(h)) continue;
        collected.push(h);
        break; // only one per page
      }
    }

    page++;
  }

  return collected;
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

  console.log(`\n═══ Instagram Tag Discovery ║ Sequential Pages ═══\n`);
  console.log(`Tags: ${queries.join(", ")}\n`);

  for (const tag of queries) {
    try {
      console.log(`Discovering @${tag}...`);
      const handles = await collectProfiles(tag, 5);
      console.log(`  → ${handles.length} profile(s)`);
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