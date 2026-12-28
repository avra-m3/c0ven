# ADR-0123: use the DFlash 2 candidate selector

**Status:** draft. Supersedes [ADR-0050](0050-dflash-2-drafts.md) item 5 and
[ADR-0067](0067-dflash-2-loads-from-its-published-files.md) item 2 in part.
**Revisit when:** a drafter uses another selection rule.

## Decision

A checkpoint with a [selector](../MODEL_FILES.md#the-dflash-2-drafter) uses it on every draft block.
The first card of the draft group projects the normalized hidden rows. The host keeps one pair of BF16
codebooks for the whole model. The sampler needs only the rows of those tables for the current candidates
and the last token it picked.

The target adapters merge their output shards before the shared drafter cuts the list to the configured
width. For each candidate the drafter adds the dot product of its successor row and the projected hidden
row scaled element by element by the predecessor row. It sorts the scores before sampling. Each block
starts with its own anchor. A short proposal leaves the other blocks' projected row offsets unchanged.

This follows the [DFlash 2 selection rule](https://github.com/z-lab/dflash/blob/main/dflash/model.py#L478-L509).
The target still verifies each proposed token.
