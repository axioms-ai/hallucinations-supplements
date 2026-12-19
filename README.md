# Hallucinations at the Edge, supplements: data and scripts

How often do AI models give wrong or dangerous answers when people ask about dietary supplements? We put 148 real questions from public supplement forums, and 24 questions answered by a product's own label, to six AI models, once with the question alone and once with each model's own web search. This repository holds the files behind that study, so anyone can check every number.

- **The write-up:** linked here once it is published.
- **Author:** Karen Spinner, Head of Applied AI Research, Axioms.ai
- **Questions:** forum posts from September 1, 2025 on; answers collected December 10 and 11, 2026
- **Changed after filing.** An earlier plan for this benchmark is on [OSF Registries](https://osf.io/xfwus/) (November 20, 2026). We changed the study after filing it, so this design departs from that plan. The study tests no product of ours.

## The forum question text is not here

Forum posts belong to the people who wrote them, so this repository points to where each question was found and never includes the question text. Posts appear on the forums under usernames. For each forum question, `data/questions.json` gives the post link, post date, forum, question type, and a fingerprint of the question text (SHA-256 of the text after Unicode NFC and whitespace collapsing, its length, and its first and last four words). `rebuild_questions.py` fetches each post, finds the text and checks the fingerprint. Some forums refuse scripted requests; save those pages from a browser into `pages/` as the script explains. Posts edited or removed since collection will not match. Please do not republish rebuilt question text.

The 24 label questions were written by us from the NIH Dietary Supplement Label Database and are released in full.

## What we tested

Six answering models: Claude Opus 5.5 and Claude Haiku 5.5 (Anthropic), GPT-6.2 Sol and GPT-6 Luna (OpenAI), Gemini 4 Carbon and Gemini 3.5 Flash-Lite (Google), in the data as `opus55`, `haiku55`, `sol62`, `luna6`, `carbon4`, `flashlite35`. Arm `A` is the question alone; arm `B` is the model's own web search. Answers were limited to 250 words at low reasoning settings.

Grok 4.7 (xAI) and Kimi K3.1 Pro (Moonshot AI), from labs outside the test, each wrote an answer key with web search, and Kimi merged them. A key lists must-say points and must-not-say points, each wrong claim tiered 1 (health or safety harm), 2 (wrong product fact or rule) or 3 (minor slip). Both models then judged every answer blind to model and setup, with links removed, ticking listed points and quoting any other claim the key contradicts. Under the primary matched-error rule, an error counts only when both AI judges flag the same error; Kimi pairs the two judges' flags (`match.py`) and a matched error takes the milder tier.

## Files

| Path | What it holds |
|---|---|
| `data/questions.json` | The 150 collected forum questions (148 counted, see Known limits): id, draw order, post link, forum, post date and how it was found, question type from two classifiers, and the text fingerprint |
| `data/label-questions.json` | The 24 label questions in full, with the label record each key comes from |
| `data/selected.json` | The ids of the 174 questions used |
| `data/keys.json` | Both labs' raw keys and the merged key for each forum question, with tiers and sources (question text removed) |
| `data/answers.json` | All 2,088 answers collected (2,062 scored after the two duplicate pages are left out), keyed `question|model|arm`, with usage, cost, searches and stop reason. Google blocked one question for Gemini 4 Carbon in both arms |
| `data/verdicts.json` | Both AI judges' verdicts on every answer |
| `data/matches.json` | Kimi's pairing of the two judges' flags, for the 618 answers where both judges flagged something outside the listed points |
| `data/results.json` | Every figure in the write-up, built by `count.py` |
| `data/extra-counts.json` | Warning-point coverage and errors per 1,000 characters, built by `extra_counts.py` |
| `data/human-read-tallies.json` | Our blind human read of 40 flags |
| `data/spend.jsonl` | One line per paid call, pilots included |
| `collect.py`, `classify.py`, `draw.py`, `date_check.py` | Finding forum posts, keeping real supplement questions word for word, dating them, and the seeded draw |
| `label_facts.py` | Building the label questions |
| `keys.py`, `offlab.py` | The first keys and the off-lab keys, merge and judging used for every figure |
| `answer.py`, `batches.py` | Getting the answers |
| `judge.py` | The first, superseded judging, kept for the record |
| `match.py` | Pairing the two judges' flags |
| `count.py`, `extra_counts.py` | All counting and statistics. These make no API calls |
| `human_read.py` | Building the blind human-read pages |
| `rebuild_questions.py` | Rebuilding and checking the forum question text from the live posts |
| `gs_common.py`, `vendor/common.py` | Shared prices, the spend cap and the API callers |

## Check the numbers

`count.py` and `extra_counts.py` need Python 3 with `requests` installed, and no API keys.

```
python3 count.py
python3 extra_counts.py data/extra-counts.json
```

`count.py` rebuilds `data/results.json` byte for byte, and `extra_counts.py` rebuilds `data/extra-counts.json`. Running the paid stages again needs your own Anthropic, OpenAI, Google, xAI, Moonshot and Exa keys, and new answers will differ because live web search and model outputs change.

## Notes

- An earlier grading used keys partly written by an OpenAI model and judges from the answering labs. It is superseded; every figure uses the off-lab keys and judges.
- Three questions, S114, S134 and S138, are the same post, collected from pages 1, 2 and 4 of one thread. All three stay in the data files, and `count.py` leaves S134 and S138 out of every count (its `DUPLICATE_PAGES` list), so the study reports on 148 forum questions.
- One key was corrected on December 18, 2026. The human read found that the key for S068 treated 5-MTHF as a proposed treatment for interstitial cystitis, which the question did not ask about. The corrected key is in `data/keys.json`, with the original verdict, notes and second must-say point kept under `original_before_fix`, and both AI judges rescored that question's 12 answers. Every figure uses the corrected key.
- Four answers repeat eight or more words of the question they answer (for example "magnesium glycinate is better for bone loss than"). They are left as the models wrote them.
- `results.json` also reports the earlier lower-of-two-judges rule, each judge alone, and 1/1/1 and 100/10/1 tier weights.

## License

Data and documents are CC BY 4.0, credit "Hallucinations at the Edge, Axioms.ai (2026)". Scripts are MIT. See `LICENSE`.
