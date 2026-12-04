# University FAQ Chatbot (CAI4201 NLP, Project P05)

A chatbot that answers student questions (grading, exams, probation, registration, regulations) by finding the closest known FAQ question. Preprocessing, TF-IDF, cosine ranking, threshold calibration, evaluation and the chat loop are all written from scratch with the Python standard library (no sklearn, no NLTK).

## Files

| File | Purpose |
|---|---|
| `faq_bot.py` | Preprocessing, stemmer, TF-IDF, cosine ranking, threshold tuning, evaluation, terminal chat |
| `faq_data.json` | 41 FAQs (question, answer, source), 3 paraphrases each, 20 out-of-scope questions |
| `app.py` | Streamlit interface (reuses `faq_bot.py`) |

## Requirements

- Python 3.9 or newer. `faq_bot.py` needs nothing else.
- Streamlit, only for the web interface: `pip3 install streamlit`

## How to run

```
python3 faq_bot.py eval                  # reproduces every number below
python3 faq_bot.py chat                  # terminal chatbot
python3 -m streamlit run app.py          # web interface at http://localhost:8501
```

Run all commands from the folder that contains the three files.

## Method

1. **Baseline:** TF-IDF cosine similarity on the raw text (whitespace split only, case and punctuation kept).
2. **Core:** a preprocessing pipeline added step by step: normalization (lowercase, regex tokenizer), stop-word removal, rule-based suffix-stripping stemmer. Each step is evaluated separately.
3. **Representation:** each FAQ is a TF-IDF vector (weight `(1 + log tf) * idf`, smoothed `idf = log((1+N)/(1+df)) + 1`, unit length). Cosine similarity is the dot product.
4. **Out-of-scope handling:** if the best cosine score is below a threshold, the bot answers "I don't know".
5. **Index option:** `INDEX_ANSWERS` in `faq_bot.py` indexes each FAQ as question + answer text (`True`) or question only (`False`).

## Data and splits (fixed, no randomness)

- 41 FAQs, 123 paraphrases, 20 out-of-scope questions.
- Paraphrase #1 of every FAQ is the **dev** set (41). Paraphrases #2 and #3 are the **test** set (82).
- The first 10 out-of-scope questions are dev, the last 10 are test.
- The threshold is tuned on dev only (maximizing the mean of "in-scope answered correctly" and "out-of-scope rejected") and reported on test.

## Results (test set, `python3 faq_bot.py eval`)

**Question only (`INDEX_ANSWERS = False`)**

| Pipeline | Vocab | Top-1 | Top-3 | Threshold | Answered correctly | OOS rejected |
|---|---|---|---|---|---|---|
| raw (baseline) | 154 | 0.280 | 0.451 | 0.54 | 0.061 | 0.900 |
| + normalize | 140 | 0.305 | 0.561 | 0.54 | 0.085 | 0.900 |
| + stop words | 111 | 0.415 | 0.634 | 0.47 | 0.329 | 0.900 |
| + stemming | 102 | 0.463 | 0.659 | 0.01 | 0.463 | 0.900 |

**Question + answer (`INDEX_ANSWERS = True`)**

| Pipeline | Vocab | Top-1 | Top-3 | Threshold | Answered correctly | OOS rejected |
|---|---|---|---|---|---|---|
| raw | 482 | 0.451 | 0.634 | 0.29 | 0.220 | 0.900 |
| + normalize | 371 | 0.573 | 0.707 | 0.31 | 0.427 | 0.900 |
| + stop words | 330 | 0.561 | 0.744 | 0.27 | 0.500 | 1.000 |
| + stemming | 296 | 0.598 | 0.780 | 0.28 | 0.549 | 1.000 |

Top-1 / Top-3: in-scope test accuracy. "Answered correctly": top-1 is correct **and** the score is above the threshold. "OOS rejected": out-of-scope test questions correctly rejected.

## Demo

The chat handles unseen inputs. Examples to try: `how many marks do I need to pass`, `what happens if I miss the final exam`, `what is the weather today` (rejected). In the Streamlit app the sidebar slider changes the threshold live.

## Limitations (honest summary)

- **Small data:** 41 FAQs and 82 test paraphrases, so differences of a few points are not statistically reliable. Out-of-scope test set has only 10 questions.
- **Paraphrases were drafted by an AI assistant**, not written independently by classmates, so the test set may not reflect how real students phrase questions.
- **Answers:** about two thirds of the answers come from the AASTMT College of Artificial Intelligence website (Grading System and Education System pages). The rest (marked `VERIFY` in the `source` field) only point to the right office and must be confirmed against the faculty bylaws.
- **Lexical matching only:** TF-IDF cannot match synonyms ("sign up" vs "register"), which causes most failures (see the report).
- Some FAQs overlap in topic (for example "forced withdrawal" and "maximum allowed absence"), which makes some paraphrases genuinely ambiguous.
