# Evaluation: baseline

2026-11-25, answers and judge: `gemini:gemini-3.5-flash-lite`.

| Metric | All | domain-relevant | metrics-generated | novel-generated |
|---|---|---|---|---|
| Questions | 81 | 32 | 12 | 37 |
| Correct | 45/81 (56%) | 11/32 (34%) | 8/12 (67%) | 26/37 (70%) |
| Incorrect | 12/81 (15%) | 5/32 (16%) | 0/12 (0%) | 7/37 (19%) |
| Not found | 24/81 (30%) | 16/32 (50%) | 4/12 (33%) | 4/37 (11%) |
| Unclear verdict | 0/81 (0%) | 0/32 (0%) | 0/12 (0%) | 0/37 (0%) |
| Pages read per question | 5.0 | 5.0 | 5.0 | 5.0 |
| Recall of evidence pages | 58.6% | 54.7% | 79.2% | 55.4% |
| An evidence page read | 50/81 (62%) | 18/32 (56%) | 11/12 (92%) | 21/37 (57%) |
| Answers citing an evidence page | 35/57 (61%) | 8/16 (50%) | 8/8 (100%) | 19/33 (58%) |
| Cited pages that are evidence pages | 35/74 (47%) | 8/25 (32%) | 8/8 (100%) | 19/41 (46%) |
| Answers with no citation | 1/57 (2%) | 1/16 (6%) | 0/8 (0%) | 0/33 (0%) |
| Invented citations dropped | 1 | 1 | 0 | 0 |
