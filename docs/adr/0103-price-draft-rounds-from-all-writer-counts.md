# ADR-0103: price draft rounds from every writer count's rounds

**Status:** draft, 2026-12-23. Supersedes [ADR-0079](0079-several-slots-take-more-rows-only-when-the-slowest-writes-no-slower.md)
items 1, 3 and 5 in part, for a drafter whose depth the core chooses (DFlash 2 at its default depth). Item 2 applies to
every drafter. Extends [ADR-0041](0041-drafts-from-the-slots-own-tokens.md).
**Revisit when:** two or more requests writing at once, this change against the commit before it in alternating order,
give fewer tokens a second in total or for the slowest request, or the misses of a round stop growing as a power of its
rows.

## Context

- The core chooses how many drafts a round verifies by its expected tokens over its expected time. A width it prices
  too high is not run, so its price is not corrected.
- The time of a round of some width depends on how many requests share it. Requests on different text need more
  distinct experts than one request's consecutive tokens. One table for every number of writers gives a wrong price
  when the number changes. One table for each number starts empty, and has to time its widths again before it can
  choose between them.
- The CPU computes an expert once however many rows of a round need it, so the distinct misses grow more slowly than
  the rows.
- A round can be slow because it misses many experts, or because the host stalled. Only the first says what a miss
  costs.

## Decision

1. The core keeps the times of all rounds of several slots together, and also those of each number of slots. A number
   of slots is priced from its own rounds and the rest (`RoundTimes::over`): the cost a miss is fitted to all rounds.
   A width's net time is the net time over all rounds, moved by what this number's rounds take past it, on average over
   its widths and then at the width itself. Both moves are shrunk as if one more round had taken no more than the rest.
   The draft layer's passes keep one table for all numbers.
2. A round is expected to take its width's mean time and the cost of its misses past the width's mean misses. A round
   that takes longer than that by more than 0.85 of the mean (0.5 in a width's second round) counts as one at that
   limit, with all its misses.
3. The distinct misses of a round are expected to grow as a power of its rows. The power is fitted to the rounds
   lately, starts from 1 and stays between 0 and 1. A width is priced at its own expected misses.
4. A plain step of several slots that is priced at least 2% faster than every even split with drafts, and has not been
   timed twice with that number of slots, is run at the first two choices that find it so and at every 32nd after
   them. Each slot's first draft must have been measured (ADR-0079 item 3). Only a timed plain step is chosen for its
   price.
5. Only a width timed twice shortens a lone slot's proposal for its price. A shorter width not timed for 32 lone
   rounds, or 128 where it has its two timings, is tried where the chance of accepting the first draft left out is at most 5%.
   A request makes one attempt in 32 checks, and a second right after it to finish a width's timings. While no
   shorter width is timed, the first attempt does not wait for the 32 rounds.
6. The slot's own tokens (ADR-0041) compete with the prefix of the held proposal that the core would verify, at the
   tokens that prefix is expected to give. Making this comparison spends no attempt.
7. The trial of ADR-0079 item 5 starts both arms level. Drafters with a fixed depth keep its lower start for the wide
   count.

## Why

Items 1 and 3 let a number of writers use what the others' rounds have shown about the widths, and correct it after a
few rounds. The lower start for the wide count in ADR-0079 stood for prices that mixed numbers of writers. With prices
that follow each number, it holds the wide count back for as long as it takes to decay (item 7).

Items 4 and 5 are the same rule: a choice that looks good but has no time, or that lost on an old time, is run now and
then so that a real time decides. An interpolated price alone never keeps the choice.

## Options not chosen

- Copying the shared times into a number's own table when it first runs. The copy takes many rounds to give way to the
  number's own times, and a narrow width with its own time is priced no dearer than a copied wider one.
- A mean of the misses for each width. A width seldom run keeps the misses of old text, and one never run has none.
- Dropping a slow round. Rounds with many misses would then never teach their cost.
- Trying the untimed width with the best interpolated price first. The core tries the shortest, whose time also
  narrows the prices of those between it and the full width.

## Consequences

- Only the number of drafts verified changes. The target samples every token as before.
- The attempts of items 4 and 5 go on for as long as the engine runs, at the rates given.
- Four writers that start with no earlier round of several slots still time two splits before they choose by price.
- On Qwen4 with four writers, a window accepts more drafts than with a separate table for each number of writers, and
  fewer than with one table for all ([record](../measurements/MEASUREMENTS.md#2026-12-23-draft-round-prices)). This ADR
  stays a draft while that holds ([ADR-0016](0016-how-a-change-is-judged.md) item 5).
- `lookup_test` and `draft_round_test` check each item without a card.
