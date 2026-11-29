# Ling care & check-ins — design (short)

## Intent
Make Mini Yuke a caring companion for Ling: it knows a few things about her, is
extra gentle during her period, keeps learning about her by asking questions, and
texts her first every 1–2 hours.

## Goals
- Ling's prompt knows: her period usually falls on the 20th–25th of each month;
  she loves Khmer noodles (num banh chok).
- During the 20th–25th (Phnom Penh time), every reply and check-in gets a
  "period care" hint: gentle, ask how she feels, cramps/rest/warm drinks, no lectures.
- Mini Yuke is curious: most messages end with one natural question about her
  life (day, food, feelings, study, friends, dreams, favourites). Her answers are
  saved by the existing memory pipeline.
- Proactive check-ins, random 60–120 min apart, only 9:00–22:00 Phnom Penh time.

## Anti-goals
- Spamming: skip a check-in if Ling messaged in the last 60 min; after 2
  unanswered check-ins in a row, stay quiet until she replies.
- Interrogating: one question per message, never a list.
- Medical advice beyond gentle comfort.

## Approaches
1. **Interval job + in-memory pacing (picked).** One APScheduler job every 10 min
   decides whether a check-in is due, using recent DB messages for "did she just
   talk / did she reply". Simple, fits the existing scheduler, survives restarts
   well enough (pacing resets on restart, which is harmless).
2. Fixed cron times (e.g. 9, 10:30, 12, …). Predictable and robotic; ignores
   whether she is already chatting.
3. Persist pacing state in a new DB table. More robust, but a schema change for
   little gain.

## Builder notes
- Period window and check-in hours are constants in `config.py`.
- Unanswered count = check-ins sent after her last message (in-memory list).
- Existing good morning / affirmation / good night jobs stay as they are.
- Applies to both the live copy (`~/projects/yuke-love-bot`) and the Desktop copy.
