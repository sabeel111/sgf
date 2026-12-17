"""LongMemEval-based multi-session memory benchmark at 8K/16K (frozen before any recall code was written).

Source: LongMemEval (Wu et al., ICLR 2025, arXiv 2410.10813), cleaned release `longmemeval_s_cleaned.json`, MIT
license (huggingface.co/datasets/xiaowu0162/longmemeval-cleaned). Questions and answers are human-written.

Per question we build a chat history of at most L tokens from that question's OWN haystack sessions:
* all evidence sessions (`answer_session_ids`) plus distractor sessions of the same instance;
* sessions are kept in chronological order (dates matter for knowledge updates);
* the evidence must be far back: distractors dated after the last evidence session are added first, and a sample is
  kept only if the last evidence turn ends >= MIN_GAP tokens before the question (beyond every method's exact window);
* final user turn: "[Current date: ...]" + the question + "Answer briefly."
Question types used: single-session-user, single-session-assistant, knowledge-update (short factual answers;
multi-session counting, temporal arithmetic and preference questions are left out as beyond a 2B model / need a judge).

Split: dev if int(sha1(question_id), 16) % 10 < 3 else test (fixed, independent of results).
Lexical overlap: |content_words(question) & content_words(evidence turns)| with orbital.content_words (no stemming);
"low overlap" subset = overlap <= 1.
Scoring (fixed): normalize (lowercase, punctuation -> space, number words 0-20 -> digits); answer alternatives are
the answer and any "(or X)" parts; correct if a normalized alternative is a substring of the normalized output, or,
for alternatives with >= 3 content words, if >= 75% of them appear in the output.

usage: python lme.py build   -> results/benchmark/lme_spec.jsonl (+ sha256 printed; commit it)
"""
import hashlib
import json
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "data", "longmemeval", "longmemeval_s_cleaned.json")
SPEC = os.path.join(HERE, "results", "benchmark", "lme_spec.jsonl")
TYPES = ("single-session-user", "single-session-assistant", "knowledge-update")
LENGTHS = (8192, 16384)
MIN_GAP = 2048
Q_RESERVE = 200

NUM = {w: str(i) for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                                       "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}


def split_of(qid):
    return "dev" if int(hashlib.sha1(qid.encode()).hexdigest(), 16) % 10 < 3 else "test"


def load_source():
    return {e["question_id"]: e for e in json.load(open(SRC)) if e["question_type"] in TYPES}


def session_messages(e, sid):
    i = e["haystack_session_ids"].index(sid)
    msgs = [{"role": t["role"], "content": t["content"]} for t in e["haystack_sessions"][i]]
    if msgs and msgs[0]["role"] == "user":
        msgs[0] = {"role": "user", "content": f"[Session date: {e['haystack_dates'][i]}]\n" + msgs[0]["content"]}
    return msgs


def question_text(e):
    return f"[Current date: {e['question_date']}]\n{e['question']}\nAnswer briefly."


def render(tok, e, session_ids):
    """Chat-template token ids for history (given sessions, in the given order) + final question."""
    msgs = []
    for sid in session_ids:
        msgs += session_messages(e, sid)
    msgs.append({"role": "user", "content": question_text(e)})
    return tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False,
                                   return_tensors="pt", return_dict=True)["input_ids"]


def evidence_text(e):
    out = []
    for sid in e["answer_session_ids"]:
        i = e["haystack_session_ids"].index(sid)
        out += [t["content"] for t in e["haystack_sessions"][i] if t.get("has_answer")]
    return " ".join(out)


def evidence_end_from_last(tok, e, session_ids, ids):
    """Tokens between the end of the last has_answer turn and the end of the prompt (approximate, by re-rendering
    the history up to and including that turn)."""
    msgs, last = [], None
    for sid in session_ids:
        i = e["haystack_session_ids"].index(sid)
        sm = session_messages(e, sid)
        for t, m in zip(e["haystack_sessions"][i], sm):
            msgs.append(m)
            if sid in e["answer_session_ids"] and t.get("has_answer"):
                last = len(msgs)
    if last is None:
        return None
    pre = tok.apply_chat_template(msgs[:last], tokenize=True, enable_thinking=False)
    n_pre = len(pre["input_ids"] if hasattr(pre, "keys") else pre)
    return ids.shape[1] - n_pre


def build():
    import orbital
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.path.join(HERE, "models", "MiniCPM5-2B"))
    src = load_source()
    os.makedirs(os.path.dirname(SPEC), exist_ok=True)
    rows, drops = [], {}
    for qid in sorted(src):
        e = src[qid]
        date = dict(zip(e["haystack_session_ids"], e["haystack_dates"]))
        order = {s: i for i, s in enumerate(e["haystack_session_ids"])}
        ev = [s for s in e["answer_session_ids"] if s in order]
        if not ev:
            drops["no_evidence"] = drops.get("no_evidence", 0) + 1
            continue
        last_ev = max(order[s] for s in ev)
        others = [s for s in e["haystack_session_ids"] if s not in ev]
        ov = content_overlap = len(orbital.content_words(e["question"]) & orbital.content_words(evidence_text(e)))
        for L in LENGTHS:
            rng = random.Random(f"{qid}-{L}")
            later = [s for s in others if order[s] > last_ev]
            earlier = [s for s in others if order[s] < last_ev]
            rng.shuffle(later)
            rng.shuffle(earlier)
            chosen = list(ev)
            for s in later + earlier:  # sessions after the evidence first, to push it far back
                trial = sorted(chosen + [s], key=lambda x: order[x])
                if render(tok, e, trial).shape[1] <= L:
                    chosen = trial
            chosen = sorted(chosen, key=lambda x: order[x])
            ids = render(tok, e, chosen)
            if ids.shape[1] > L or ids.shape[1] < 0.8 * L:
                drops[f"length_{L}"] = drops.get(f"length_{L}", 0) + 1
                continue
            gap = evidence_end_from_last(tok, e, chosen, ids)
            if gap is None or gap < MIN_GAP:
                drops[f"gap_{L}"] = drops.get(f"gap_{L}", 0) + 1
                continue
            rows.append({"question_id": qid, "type": e["question_type"], "len": L, "split": split_of(qid),
                         "sessions": chosen, "n_tokens": int(ids.shape[1]), "evidence_gap": int(gap),
                         "overlap": ov, "answer": str(e["answer"]),
                         "ids_sha256": hashlib.sha256(json.dumps(ids[0].tolist()).encode()).hexdigest()})
        print(qid, len(rows), flush=True)
    with open(SPEC, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    h = hashlib.sha256(open(SPEC, "rb").read()).hexdigest()
    print("drops", drops)
    print("rows", len(rows), "sha256", h)


# ---------------------------------------------------------------------------------------------- scoring
def _norm(s):
    s = re.sub(r"[^a-z0-9]+", " ", s.lower())
    return " ".join(NUM.get(w, w) for w in s.split())


def alternatives(ans):
    alts = [re.sub(r"\(or [^)]*\)", "", ans).strip()]
    alts += [m.strip() for m in re.findall(r"\(or ([^)]*)\)", ans)]
    return [a for a in alts if a]


def score(answer, output):
    import orbital
    out_n = " " + _norm(output) + " "
    out_w = set(_norm(output).split())
    for a in alternatives(answer):
        an = _norm(a)
        if an and (" " + an + " ") in out_n:
            return True
        cw = [w for w in an.split() if w in {_norm(x) for x in orbital.content_words(a)} or w.isdigit()]
        if len(cw) >= 3 and sum(w in out_w for w in cw) / len(cw) >= 0.75:
            return True
    return False


if __name__ == "__main__":
    if sys.argv[1:] == ["build"]:
        build()
