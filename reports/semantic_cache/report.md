# Would a semantic cache in front of the commentary model give wrong lines?

**Yes, most of the time.** With Google's tutorial threshold of 0.95, a semantic cache would answer 84% of the balls of a
match, and 74% of those lines would be wrong for the ball: another result, another player, or both. That is 62% of all balls.
A stricter threshold removes the wrong lines only when almost no hits are left. So it is not deployed.

| Similarity threshold | Whole matches: answered from the cache | of those, wrong (95% interval) | Random test balls: answered from the cache | of those, wrong (95% interval) |
|---|---|---|---|---|
| 0.90 (Apigee's default) | 97% | 91% (90 to 92) | 49% | 94% (91 to 96) |
| 0.95 (Google's tutorial) | 84% | 74% (72 to 75) | 6% (37 balls) | 86% (72 to 94) |
| 0.99 | 8% | 18% (14 to 22) | none | |
| 0.995 | 2% (95 balls) | 0% (0 to 4) | none | |
| Exact same prompt only | none | | none | |

![Hits and wrong hits by threshold](chart.svg)

- **Under 1% wrong:** in matches from 0.995 on, with 95 of 4,795 balls left. On the test balls no threshold gets there.
- **Exact-match caching** is safe but useless here: 0 hits in both sets, because score and over make every prompt different.
- **What a wrong hit looks like:** same teams, often the same batter, another result. Invented example: "Sample to Example,
  good length, they take a single" is reused two overs later, when Sample bowls Example out. Few words of the prompt changed.
- **Our own checks do not rescue it.** At 0.95, 60% of the reused lines fail the application's fact check. Its retry sends the
  same prompt, so it would get the same cached line again and end in the template line. Another 13% have the right result but
  the wrong batter or bowler. The fact check does not look at names, so those would go on air.
- **Shorter memory does not help:** with Apigee's default expiry of 60 seconds, about one ball, 70% of the hits at 0.95 are still wrong.

**What was tested.** 600 held-out test balls in random order, with the lines the fine-tuned v2 model wrote for them, and 20 whole
T20 matches ball by ball (byes and leg byes left out), one cache per match. No model lines exist for whole matches, so there each ball's own line is the
project's template line. Apigee embeds the text that `UserPromptSource` points at, by default the last message only (in Gemini's
request format; ours would need its own path), so the table embeds the user message. With the system prompt added, all prompts look more alike and it gets worse: at 0.95, 99% of match
balls are answered and 94% of those are wrong.

**How far to trust it**
- **The wrong shares are a lower bound.** Only result and names count. 58% of the match lines counted as right at 0.95 still give a
  speed, line, length or shot that is not this ball's (those fields are synthetic). At 0.995 it is 59 of the 95.
- **No threshold carries over.** Google's embedding model was not available, so an open one was used (`BAAI/bge-small-en-v1.5`).
  Another model gives other similarity numbers: take the size of the effect as indicative and measure again before using one.
- Read by hand at 0.95: 26 wrong hits, all really wrong (22 another result, 4 only a wrong name), and 23 right hits, all with the
  right result and no wrong name, but only 6 without any detail from the earlier ball that is wrong or unknown for this one.
- Balls of one match are related, so the intervals for matches are too narrow. This is a replay, not a run on Apigee.

All numbers: `results.json`. Code: `scripts/semantic_cache_test.py`. Ball data: [Cricsheet](https://cricsheet.org) (ODC-BY 1.0).
Policies: [SemanticCacheLookup](https://docs.cloud.google.com/apigee/docs/api-platform/reference/policies/semantic-cache-lookup-policy),
[tutorial](https://docs.cloud.google.com/apigee/docs/api-platform/tutorials/using-semantic-caching-policies).
