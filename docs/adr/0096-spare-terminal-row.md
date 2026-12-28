# ADR-0096: use a spare row for a terminal sibling

**Status:** superseded by [ADR-0129](0129-linear-verification.md). Extends [ADR-0095](0095-terminal-sibling.md).
**Revisit when:** the scheduler prices a spare row from the slot's recent windows.

## Decision

Rank alternatives within the page that holds the scratch row. An unreachable runner-up cannot
displace a reachable one. Prefer replacing the last draft if a sibling scores above the full path.

When the probability floor stops the primary path, the first unused row can instead hold a sibling
of any retained draft, including the last. Rank again for that row's page. Keep every primary token.
The sibling must score at least 0.25. This is a trial cutoff on the estimated path probability:
the extra row costs time on every attempt but earns a token only on a hit.

The request budget bounds the physical width. The probability stop still describes the primary path.
The verifier checks the context and mapped cells before extending the window. A shared window sees
only the original linear proposal.
