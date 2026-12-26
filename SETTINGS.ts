// SETTINGS.ts - read by find-similar-ig.mjs. Edit the values and keep the export names.
// Anything that still starts with "YOUR_" is a placeholder and is ignored.

// WHY you want similar accounts, and what you will do with the list. The AI uses this to decide which
// qualifiers are core and which are low priority, so be specific.
// Example: "I run a small artisan perfume brand in Ireland. I want direct peers to watch as competitors and
//           approach for collaborations. They must be real small perfume makers, ideally Irish and about my size."
export const PURPOSE: string =
  "Find social profiles that are for the most part posting the same type of one content";

// OPTIONAL: your own priorities, most important first. They override the AI's ranking where they conflict.
// Example: "Perfume brand first, then artisanal/small-batch, then based in Ireland, then similar follower count.
//           Content style is a nice-to-have."
export const PRIORITIES: string =
  "Accounts who sell their own artisanal, self produced perfume. Preferabbly those who tend to have only one type of content";

// NEGATIVE: an account that CLEARLY has any of these is rejected, however well it matches everything else.
// Examples: "reseller or discount perfume shop", "mass-market brand", "inactive or abandoned page"
export const NEGATIVE_PROMPTS: string[] = ["YOUR_NEGATIVE_PROMPT_2"];

// POSITIVE: an account that CLEARLY has any of these is let in even if it is not that similar.
// Examples: "beautiful, consistent product photography", "founder talks to camera about how the scents are made"
export const POSITIVE_PROMPTS: string[] = ["Perfume Niche", "YOUR_POSITIVE_PROMPT_2"];
