
import json
import math
import re
import sys
from collections import Counter

DATA_FILE = "faq_data.json"
PIPELINES = ["raw", "norm", "stop", "stem"]  # raw -> +normalize -> +stop words -> +stemming
BEST_PIPELINE = "stem"

STOP_WORDS = set("""a an the is are was were be been am do does did i me my we our you your
can could should would will shall may might to of in on at for from by with about as into than
that this these those it its and or but if then so how what when where which who whom why there
here please tell""".split())

# ---------------------------------------------------------------- preprocessing
# Suffix-stripping rules, tried in order (first match wins). Stem must keep >= 3 chars.
STEM_RULES = [("ational", "ate"), ("ization", "ize"), ("ations", "ate"), ("ation", "ate"),
              ("ingly", ""), ("edly", ""), ("ies", "y"), ("sses", "ss"), ("ing", ""),
              ("ed", ""), ("ly", ""), ("es", ""), ("s", "")]


def stem(word):
    if len(word) <= 3 or word.endswith("ss"):
        return word
    for suffix, repl in STEM_RULES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: len(word) - len(suffix)] + repl
    return word


def preprocess(text, pipe):
    if pipe == "raw":                       # whitespace split only, case and punctuation kept
        return text.split()
    tokens = re.findall(r"[a-z0-9]+", text.lower())          # normalization
    if pipe in ("stop", "stem"):
        tokens = [t for t in tokens if t not in STOP_WORDS]  # stop-word removal
    if pipe == "stem":
        tokens = [stem(t) for t in tokens]                   # stemming
    return tokens


# ---------------------------------------------------------------- TF-IDF + cosine
class TfidfIndex:
    def __init__(self, docs_tokens):
        n = len(docs_tokens)
        df = Counter()
        for toks in docs_tokens:
            df.update(set(toks))
        self.idf = {w: math.log((1 + n) / (1 + d)) + 1 for w, d in df.items()}  # smoothed idf
        self.doc_vecs = [self.vectorize(toks) for toks in docs_tokens]

    def vectorize(self, tokens):
        counts = Counter(t for t in tokens if t in self.idf)      # unknown words are ignored
        vec = {w: (1 + math.log(c)) * self.idf[w] for w, c in counts.items()}
        norm = math.sqrt(sum(v * v for v in vec.values()))
        return {w: v / norm for w, v in vec.items()} if norm else {}

    def rank(self, tokens):
        """Return [(score, doc_index)] sorted best first."""
        q = self.vectorize(tokens)
        scores = [(cosine(q, d), i) for i, d in enumerate(self.doc_vecs)]
        return sorted(scores, key=lambda x: -x[0])


def cosine(a, b):
    """Vectors are already unit length, so cosine = dot product."""
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b.get(w, 0.0) for w, v in a.items())


# ---------------------------------------------------------------- data + evaluation
def load_data(path=DATA_FILE):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    faqs, oos = data["faqs"], data["out_of_scope"]
    dev_q, test_q = [], []
    for i, faq in enumerate(faqs):          # paraphrase #1 -> dev, the rest -> test
        for j, p in enumerate(faq["paraphrases"]):
            (dev_q if j == 0 else test_q).append((p, i))
    half = len(oos) // 2                    # first half of out-of-scope -> dev, rest -> test
    return faqs, dev_q, test_q, oos[:half], oos[half:]


INDEX_ANSWERS = True   # True = index question + answer, False = question only

def build_index(faqs, pipe):
    docs = []
    for f in faqs:
        text = f["question"] + (" " + f["answer"] if INDEX_ANSWERS else "")
        docs.append(preprocess(text, pipe))
    return TfidfIndex(docs)


def scores_for(index, queries, pipe):
    return [(index.rank(preprocess(q, pipe)), true_i) for q, true_i in queries]


def in_scope_metrics(ranked, threshold):
    n = len(ranked)
    top1 = sum(r[0][1] == t for r, t in ranked) / n
    top3 = sum(t in [i for _, i in r[:3]] for r, t in ranked) / n
    answered_ok = sum(r[0][1] == t and r[0][0] >= threshold for r, t in ranked) / n
    return top1, top3, answered_ok


def rejection_rate(index, oos, pipe, threshold):
    return sum(index.rank(preprocess(q, pipe))[0][0] < threshold for q in oos) / len(oos)


def tune_threshold(index, dev_q, dev_oos, pipe):
    """Pick the threshold maximizing the mean of (correctly answered in-scope, rejected out-of-scope)."""
    dev_ranked = scores_for(index, dev_q, pipe)
    best_t, best_score = 0.0, -1.0
    for step in range(0, 91):
        t = step / 100
        score = (in_scope_metrics(dev_ranked, t)[2] + rejection_rate(index, dev_oos, pipe, t)) / 2
        if score > best_score + 1e-9:
            best_t, best_score = t, score
    return best_t


def evaluate():
    faqs, dev_q, test_q, dev_oos, test_oos = load_data()
    print(f"{len(faqs)} FAQs | dev paraphrases {len(dev_q)} | test paraphrases {len(test_q)} "
          f"| OOS dev {len(dev_oos)} / test {len(test_oos)}\n")
    header = f"{'pipeline':<8}{'vocab':>6}{'top1':>8}{'top3':>8}{'thr':>6}{'ans_ok':>8}{'reject':>8}"
    print(header + "\n" + "-" * len(header))
    for pipe in PIPELINES:
        index = build_index(faqs, pipe)
        thr = tune_threshold(index, dev_q, dev_oos, pipe)
        top1, top3, ok = in_scope_metrics(scores_for(index, test_q, pipe), thr)
        rej = rejection_rate(index, test_oos, pipe, thr)
        print(f"{pipe:<8}{len(index.idf):>6}{top1:>8.3f}{top3:>8.3f}{thr:>6.2f}{ok:>8.3f}{rej:>8.3f}")
    print("\ntop1/top3: in-scope TEST accuracy | thr: tuned on DEV | ans_ok: top-1 correct AND accepted "
          "| reject: out-of-scope TEST correctly rejected")

    # Error analysis for the best pipeline: show failures to group by reason (aim for 20)
    index = build_index(faqs, BEST_PIPELINE)
    thr = tune_threshold(index, dev_q, dev_oos, BEST_PIPELINE)
    print(f"\n=== Failures with pipeline '{BEST_PIPELINE}' (threshold {thr:.2f}) ===")
    for q, true_i in test_q:
        r = index.rank(preprocess(q, BEST_PIPELINE))
        if r[0][1] != true_i or r[0][0] < thr:
            kind = "WRONG MATCH" if r[0][1] != true_i else "REJECTED (below threshold)"
            print(f"[{kind}] '{q}' -> '{faqs[r[0][1]]['question']}' ({r[0][0]:.2f}); "
                  f"expected '{faqs[true_i]['question']}'")
    for q in test_oos:
        r = index.rank(preprocess(q, BEST_PIPELINE))
        if r[0][0] >= thr:
            print(f"[FALSE ACCEPT] '{q}' -> '{faqs[r[0][1]]['question']}' ({r[0][0]:.2f})")


def chat():
    faqs, dev_q, _, dev_oos, _ = load_data()
    index = build_index(faqs, BEST_PIPELINE)
    thr = tune_threshold(index, dev_q, dev_oos, BEST_PIPELINE)
    print(f"University FAQ bot (pipeline={BEST_PIPELINE}, threshold={thr:.2f}). Type 'quit' to exit.")
    while True:
        try:
            q = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in ("quit", "exit", "q"):
            break
        if not q:
            continue
        ranked = index.rank(preprocess(q, BEST_PIPELINE))
        score, i = ranked[0]
        if score < thr:
            print("Bot: I don't know the answer to that. Try asking about registration, exams or regulations.")
            print("     Closest topics: " + " | ".join(faqs[j]["question"] for s, j in ranked[:3] if s > 0))
        else:
            print(f"Bot: {faqs[i]['answer']}\n     (matched: '{faqs[i]['question']}', similarity {score:.2f})")


if __name__ == "__main__":
    {"eval": evaluate, "chat": chat}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: print(__doc__))()
