"""grounded.py - check which claims in an AI answer a reference document supports.

Pure standard library, fully deterministic, no API calls.

    python grounded.py --demo                      # run the bundled example cases
    python grounded.py -r policy.txt -a answer.txt # check your own files
    python grounded.py -r policy.txt -a answer.txt --omissions --json

How it works (see README.md for the limits):
  1. Split the reference into sentences and the answer into claims.
  2. Reduce each to content-word stems (stopwords dropped, plurals/-ed/-ing folded).
  3. Weight words by rarity inside the reference (rare words matter more).
  4. A claim's support = weighted share of its words found in its best-matching
     reference sentence.
  5. Override with two hard checks: negation mismatch and number mismatch,
     which produce "contradicted".
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import asdict, dataclass, field

SUPPORTED = "supported"
PARTIAL = "partially_supported"
UNSUPPORTED = "unsupported"
CONTRADICTED = "contradicted"
OFF_TOPIC = "off_topic"

STOPWORDS = set(
    """a an the is are was were be been being am do does did has have had having
    i you your yours we our ours they their theirs he she it its them us me my
    this that these those there here of in on at to for from by with within
    without about as into than then so such too very can could will would shall
    should may might must also any all every each some more most other just
    and or but if when while because which who whom what how not no never
    cannot nor non unable yes please sure thanks thank hello hi happy help""".split()
)
NEGATIONS = {"not", "no", "never", "cannot", "nor", "non", "unable", "without"}
NUMBER_WORDS = {
    "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
    "seven": "7", "eight": "8", "nine": "9", "ten": "10", "twelve": "12",
    "fourteen": "14", "fifteen": "15", "twenty": "20", "thirty": "30",
    "sixty": "60", "ninety": "90",
}
KEY_WORDS = {"unless", "only", "must", "cannot", "except", "never", "required"}


# ---------------------------------------------------------------- text utils
def _stem(word: str) -> str:
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            word = word[: -len(suffix)]
            break
    if word.endswith("e") and len(word) > 3:
        word = word[:-1]
    return word


def _words(text: str) -> list[str]:
    text = text.lower().replace("n't", " not").replace("’", "'")
    raw = re.findall(r"[a-z]+|\\d+(?:\\.\\d+)?", text)
    return [NUMBER_WORDS.get(w, w) for w in raw]


def content_tokens(text: str) -> dict[str, str]:
    """stem -> first original word, for non-stopword tokens."""
    out: dict[str, str] = {}
    for w in _words(text):
        if w in STOPWORDS or w in NEGATIONS:
            continue
        out.setdefault(w if w.isdigit() or "." in w else _stem(w), w)
    return out


def polarity_negated(text: str) -> bool:
    """True if the text contains an odd number of negation words."""
    return sum(1 for w in _words(text) if w in NEGATIONS) % 2 == 1


def numbers(tokens) -> set[str]:
    return {t for t in tokens if re.fullmatch(r"\\d+(?:\\.\\d+)?", t)}


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"^\\s*[-*\\u2022]\\s*", "", text, flags=re.M)
    parts = re.split(r"(?<=[.!?])\\s+|\\n+|;\\s+", text)
    return [p.strip() for p in parts if p and p.strip()]


def split_claims(answer: str) -> list[str]:
    """Sentences, further split on '; ' and ', and also' / ', and we|you|...'."""
    claims: list[str] = []
    for sent in split_sentences(answer):
        pieces = re.split(
            r",?\\s+and also\\s+|,\\s+and\\s+(?=(?:we|you|they|it|customers|the)\\b)",
            sent,
            flags=re.I,
        )
        claims.extend(p.strip() for p in pieces if p.strip())
    return claims


# ------------------------------------------------------------------- results
@dataclass
class ClaimVerdict:
    claim: str
    verdict: str
    score: float
    evidence: str | None
    reason: str


@dataclass
class Report:
    overall: str
    claims: list[ClaimVerdict] = field(default_factory=list)
    possibly_omitted: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


# ------------------------------------------------------------------ the core
class _Reference:
    def __init__(self, text: str):
        self.sentences = split_sentences(text)
        self.tokens = [content_tokens(s) for s in self.sentences]
        n = max(len(self.sentences), 1)
        self.n = n
        df: dict[str, int] = {}
        for toks in self.tokens:
            for t in toks:
                df[t] = df.get(t, 0) + 1
        self.df = df
        self.idf = {t: math.log(1 + n / c) for t, c in df.items()}
        self.unseen = math.log(1 + n)  # words the reference never uses

    def weight(self, token: str) -> float:
        return self.idf.get(token, self.unseen)

    def coverage(self, claim_toks, sent_toks) -> float:
        total = sum(self.weight(t) for t in claim_toks)
        if total == 0:
            return 0.0
        return sum(self.weight(t) for t in claim_toks if t in sent_toks) / total

    def is_common(self, token: str) -> bool:
        """Appears in >=80% of sentences, so says nothing about topic."""
        return self.df.get(token, 0) / self.n >= 0.8


def check(reference: str, answer: str, check_omissions: bool = False) -> Report:
    ref = _Reference(reference)
    verdicts: list[ClaimVerdict] = []
    all_answer_tokens: set[str] = set()

    for claim in split_claims(answer):
        ctoks = content_tokens(claim)
        if not ctoks:  # "Sure, happy to help!" is not a factual claim
            continue
        all_answer_tokens |= set(ctoks)
        verdicts.append(_judge(ref, claim, ctoks))

    report = Report(overall=_overall(verdicts), claims=verdicts)
    if check_omissions:
        report.possibly_omitted = _omissions(ref, all_answer_tokens)
    return report


def _judge(ref: _Reference, claim: str, ctoks: dict[str, str]) -> ClaimVerdict:
    # Does the claim touch the document's vocabulary at all?
    topical = [t for t in ctoks if t in ref.df and not ref.is_common(t)]
    if not topical:
        return ClaimVerdict(claim, OFF_TOPIC, 0.0, None,
                            "shares no meaningful vocabulary with the reference")

    covs = [ref.coverage(ctoks, st) for st in ref.tokens]
    best_i = max(range(len(covs)), key=covs.__getitem__)
    best, evidence = covs[best_i], ref.sentences[best_i]
    claim_neg = polarity_negated(claim)

    # 1) Negation mismatch against any sentence that is clearly about this claim.
    for i, st in enumerate(ref.tokens):
        shared = set(ctoks) & set(st)
        if (
            covs[i] >= 0.45
            and len(shared) >= 2
            and polarity_negated(ref.sentences[i]) != claim_neg
            and any(ref.df[t] <= 2 for t in shared)
        ):
            return ClaimVerdict(claim, CONTRADICTED, round(covs[i], 2),
                                ref.sentences[i],
                                "reference says the opposite (negation differs)")

    # 2) Number mismatch against the best sentence.
    extra_nums = numbers(ctoks) - numbers(ref.tokens[best_i])
    if extra_nums and best >= 0.4:
        if numbers(ref.tokens[best_i]):
            return ClaimVerdict(claim, CONTRADICTED, round(best, 2), evidence,
                                f"number differs: answer says {sorted(extra_nums)}, "
                                f"reference says {sorted(numbers(ref.tokens[best_i]))}")

    # 3) Plain overlap.
    unmatched = [ctoks[t] for t in ctoks if t not in ref.tokens[best_i]]
    if best >= 0.75 and not extra_nums:
        return ClaimVerdict(claim, SUPPORTED, round(best, 2), evidence,
                            "all key terms found in one reference sentence")
    if best >= 0.4:
        return ClaimVerdict(claim, PARTIAL, round(best, 2), evidence,
                            f"not in the reference sentence: {', '.join(unmatched)}")
    return ClaimVerdict(claim, UNSUPPORTED, round(best, 2), evidence if best > 0.2 else None,
                        f"not found in the reference: {', '.join(unmatched)}")


def _overall(verdicts: list[ClaimVerdict]) -> str:
    kinds = {v.verdict for v in verdicts}
    if not verdicts:
        return "no_claims"
    if CONTRADICTED in kinds:
        return "contradicts_reference"
    if kinds == {SUPPORTED}:
        return "grounded"
    if kinds <= {UNSUPPORTED, OFF_TOPIC}:
        return "ungrounded"
    return "mixed"


def _omissions(ref: _Reference, answer_tokens: set[str]) -> list[str]:
    """Reference sentences with a number, limit or condition that the answer
    touched on but did not fully carry over. Deliberately a 'possibly' list."""
    out = []
    for sent, toks in zip(ref.sentences, ref.tokens):
        is_key = bool(numbers(toks)) or polarity_negated(sent) or any(
            w in KEY_WORDS for w in _words(sent))
        mine = [t for t in toks if not ref.is_common(t)]
        if not is_key or not mine:
            continue
        cov = sum(t in answer_tokens for t in mine) / len(mine)
        if 0 < cov < 0.6:
            out.append(sent)
    return out


# ----------------------------------------------------------------------- CLI
def format_report(report: Report) -> str:
    lines = [f"OVERALL: {report.overall}"]
    for v in report.claims:
        lines.append(f"  [{v.verdict:<19}] {v.claim}")
        lines.append(f"      why: {v.reason}")
        if v.evidence:
            lines.append(f"      ref: {v.evidence}")
    for s in report.possibly_omitted:
        lines.append(f"  [possibly omitted    ] {s}")
    return "\\n".join(lines)


def _demo(omissions: bool, as_json: bool = False) -> int:
    import pathlib
    here = pathlib.Path(__file__).parent
    policy = (here / "policy.txt").read_text()
    results = []
    for case in json.loads((here / "cases.json").read_text()):
        report = check(policy, case["answer"], omissions)
        if as_json:
            results.append({"name": case["name"], "answer": case["answer"],
                            "report": report.to_dict()})
            continue
        print(f"\\n=== {case['name']}: {case['description']}")
        print(f"ANSWER: {case['answer']}")
        print(format_report(report))
    if as_json:
        print(json.dumps(results, indent=2))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\\n")[0])
    p.add_argument("-r", "--reference", help="path to the reference text")
    p.add_argument("-a", "--answer", help="path to the AI answer text")
    p.add_argument("--omissions", action="store_true", help="also list possibly omitted facts")
    p.add_argument("--json", action="store_true", help="print JSON instead of text")
    p.add_argument("--demo", action="store_true", help="run the bundled cases")
    args = p.parse_args(argv)

    if args.demo:
        return _demo(args.omissions, args.json)
    if not (args.reference and args.answer):
        p.error("give --reference and --answer (or --demo)")
    with open(args.reference, encoding="utf-8") as f:
        ref = f.read()
    with open(args.answer, encoding="utf-8") as f:
        ans = f.read()
    report = check(ref, ans, args.omissions)
    print(json.dumps(report.to_dict(), indent=2) if args.json else format_report(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
