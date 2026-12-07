# Grounded or not

A small, deterministic checker: give it a reference document and an AI answer, and it labels each claim in the answer as supported, partially supported, unsupported, contradicted, or off topic. No API, no dependencies, Python 3.10+.

## Run it

```
python -m unittest -v                          # tests
python grounded.py --demo                      # bundled cases
python grounded.py --demo --json               # machine-readable bundled cases
python grounded.py -r policy.txt -a answer.txt # check your own files
python grounded.py -r policy.txt -a answer.txt --omissions --json
```

## What's here

| File | Purpose |
|---|---|
| `grounded.py` | the checker (library + CLI) |
| `policy.txt` | the reference: a short returns policy |
| `cases.json` | 6 cases: supported, unsupported, in-between (core), plus contradicts-number, contradicts-negation, off-topic (stretch) |
| `test_grounded.py` | runs every case plus a few behaviour tests |

## How it works

1. Split the answer into claims (sentences, then split on "and also" / ", and we...").
2. Reduce every claim and every reference sentence to content-word stems (stopwords dropped, crude plural/-ed/-ing folding, number words turned into digits).
3. Weight words by rarity in the reference, so "warranty" matters more than "items".
4. A claim's score is the weighted share of its words found in its single best-matching reference sentence. Matching against one sentence, not the whole document, stops a claim from being "supported" by words scattered across unrelated rules.
5. Two hard checks override the score: a **negation mismatch** with a closely matching sentence, or a **different number** in that sentence, gives `contradicted`.
6. Thresholds: >= 0.75 supported, 0.4 to 0.75 partial, below that unsupported. A claim sharing no topical vocabulary with the reference is `off_topic`.
7. `--omissions` lists reference sentences containing a number, limit or condition that the answer touched on but only partly carried over. It is a "possibly" list, not a verdict.

## Where it gets it wrong

I probed this after the tests passed. These are real outputs, not guesses:

- **Paraphrase is a miss.** "Customers have a month after delivery to send things back and get all their money back" scores 0.11 and comes out `unsupported`. It only knows words, not meaning.
- **Wrong subject or reversed condition passes.** "We pay return shipping unless the item arrived damaged" and "Customers pay return shipping *if* the item arrived damaged" both score `supported` (1.0). Same words, opposite meaning, and there is no negation or number for the hard checks to catch.
- **Wrong fact with the right words passes.** "...within 5 business days *before* we receive the item" scores 0.89 `supported`. Single-word flips ("before"/"after", "increase"/"decrease") are invisible.
- **Added conditions are only softly caught.** "...unless the customer is a student" comes out `partially_supported` (0.64), which is right-ish but it names the unmatched words and does not say the condition is invented.
- **Omissions are noisy.** Any answer that shares one word with a rule can trigger it, and an off-topic answer lists the whole policy.
- Thresholds were set by hand on six cases. They are not tuned on anything bigger.

## One thing I'd change

Replace word overlap with an entailment check (a small NLI model, or an LLM judge) for the borderline band, and keep these deterministic rules as a fast first pass. The failures above are all the same failure: the checker compares vocabulary, and the cases that matter in a support setting (flipped conditions, wrong subject) change meaning without changing vocabulary. I'd also build a labelled set of 50+ answer/policy pairs so thresholds are measured rather than guessed.
