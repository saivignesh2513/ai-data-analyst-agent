# Privacy masking: measured results

Written 30 Dec 2026. Every number below was measured on a **fake** 200-row customer file generated for this project
(`masker_testdata.py`, seed 2027, Australian names, emails, phone numbers and dates of birth). It contains **1,003 labelled
personal items** (307 names, 235 emails, 242 phones, 219 dates of birth) and **836 look-alikes** that must NOT be masked
(products such as "Jordan Running Shoes", cities, order references, the words "April" and "Victoria"). It is not real data,
and the names mostly follow a "First Last" pattern, so real-world results will differ. The scorer is `masker_eval.py`.

## Which masker, how it is run

"By column" means only the columns marked personal are masked, which is how the app works. "Every column" masks everything
and is a harsher test. A number is only meaningful with its mode.

| Masker (by column) | Personal items caught | Look-alikes wrongly masked |
|---|---|---|
| None | 0 of 1,003 | 0 of 836 |
| Regex only (emails, phones, dates) | 696 (69.4%) | 0 |
| Microsoft Presidio (default recognisers, small English model) | 973 (97.0%) | 18 (2.2%), all the word "April" in notes |
| Own masker as first written (Office Script ported to Python, proven identical to the original) | 920 (91.7%) | 0 |
| **Own masker plus dates written out in words** | **1,003 (100%)** | **0** |

Masking every column instead: Presidio 973 caught but 555 of 836 look-alikes wrongly masked (66.4%); own masker 1,003 caught
but 679 wrongly masked (81.2%). So masking has to be limited to the columns the user marks as personal.

Known weaknesses of the own masker, kept as written: a decimal such as 3372.97 is read as a phone number, "O'Brien" is only
half masked, and a bare 9-digit mobile stored as a number is labelled an ID number (still masked). Presidio misses names after
"Customer" or "Delivery left with" and phones written as "+61 442 639 236", and reads "Gift" as a person.

## What the app shows the user

- A masked copy of the data, shown below the original, so the user can see what the AI will receive.
- **Estimated coverage**, checked by Presidio as a second, independent detector reading the masked copy:
  masked items / (masked items + possible leftovers). On the fake file: 1,051 items masked, 22 possible leftovers
  (all the word "Gift" read as a person), 97.9%. The true leakage on this file is 0, so the estimate is conservative here.
  It is an estimate, not a guarantee, and on large files only a random sample of distinct cell values is checked (and the screen says so).
- **A privacy check after every answer**: the app searches every message actually sent to the AI for the real text behind all
  masked values. Free tests show 0 real values found with masking on, and all of them found when masking is off.
- A De-sanitize switch that restores the real values on the user's screen only (text and chart labels).
- The Executive Brief shows the estimated percentage only; the Full Audit Deck adds the detail and the per-answer check.
  Neither export ever contains an original value or the code table.

Wording to use: masking **reduces exposure**. Never "removes all personal information".

## Fresh-file check (not tuned on)

The masker was tuned while looking at the first file, so I generated a second fake file with a different random seed (4141:
1,002 personal items, 848 look-alikes) and scored it once with no changes. Own masker plus written-out dates: **1,002 of 1,002
caught, 0 of 848 wrongly masked** (without the written-out dates: 933, 93.1%). Regex only: 708 (70.7%). Same caveat: fake
names, mostly "First Last".

## Live run with the real AI (30 Dec 2026, `python run_tests_masked.py`)

| Item | Result |
|---|---|
| Extra questions on the fake file, answers checked against pandas | 6 of 6 |
| Full suite with masking on (`run_tests.py`) | 80 of 81 (99%); only test 80 failed (known wording flake) |
| Questions asked with masking on | 87 (50 on files with personal columns, 6 of those the extra ones) |
| Messages sent to the AI and checked | 149 (full run) |
| Real values found in anything sent | **0 distinct, 0 instances** |

Test files with no personal columns (customer_id, customer_comment, patient_id) masked 0 items, as expected.
