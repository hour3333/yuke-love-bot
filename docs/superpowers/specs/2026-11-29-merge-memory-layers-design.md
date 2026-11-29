# Merge memory layers — design (short)

## Intent
One piece of information about Ling (or Yuke) should live in one place. Today it
can land in four tables (`facts`, `important_memories`, `long_term_memories`,
`user_profiles`) and every reader has to de-duplicate. Make `long_term_memories`
the single store for learned knowledge.

## Goals
- All learned knowledge is written only to `long_term_memories`, tagged by
  category: `fact`, `plan`, `problem`, `request`, `question`, `topic`, `detail`,
  `favorite`, `ongoing_topic`, `concern`.
- Category sets default importance: plans/problems/requests rank above topics and
  questions.
- Every reader (reply memory context, daily affirmation, Ling report) reads only
  `long_term_memories` for learned knowledge.
- Existing rows in the old tables are copied once at startup (insert-if-absent, so
  re-running is harmless). Old tables stay in place, unused.

## Non-goals
- Raw messages + embeddings, daily/progressive summaries, and mood logs stay as
  they are (different jobs: conversation flow, recaps, weekly mood numbers).
- No table drops, no new tables.

## Approaches
1. **Make `long_term_memories` the one store (picked).** Already has stable keys,
   repeat merging, corrections, importance and confidence.
2. New `memories` table: cleaner name, but rebuilds working merge logic.
3. De-duplicate only at read time: no schema work, but the four-way writes and
   wipe confusion remain.

## Builder notes
- Done first in the live copy (`~/projects/yuke-love-bot`), then ported to the
  Desktop copy.
