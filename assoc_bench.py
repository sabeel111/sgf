"""AssocNIAH: a NoLiMa-style low-lexical-overlap needle benchmark calibrated for small models (backup to NoLiMa).

Design (fixed before any method is run on it):
* Needle states a fact about a named character; the question asks for the character via an ASSOCIATED concept that
  shares no content word with the needle ("Actually, Nadia lives next to the Eiffel Tower." -> "Which character has
  been to Paris?"). Relations: landmark -> city / country, diet -> food, condition -> food/drink, job -> activity,
  hometown -> language. Direct and inverted needle phrasings, as in NoLiMa.
* Lexical check (automatic): content words (orbital.content_words, plus crude plural stripping) of question and needle
  must be disjoint, and the question's key concept must not occur in the haystack slice.
* Calibration uses ONLY the stock model with full attention, never a compression method: a candidate pair is kept if
  the model answers it correctly in a ~500-token context in >= 2 of 3 haystack/character draws. This ensures the
  model knows the association, so failures at long context are memory failures.
* Haystack: NoLiMa's official shuffled book text (rand_book_k); character names from a fixed list, absent from the
  books (checked).
* Scoring: correct if the character's name appears in the output (as in NoLiMa); open answer, chance ~0.
* Split: dev/test by hash of the underlying fact (landmark / diet / job / city), so phrasings never straddle splits; spec frozen with a sha256 before any method runs.
usage: python assoc_bench.py candidates   (writes results/benchmark/assoc_candidates.jsonl, CPU)
       python assoc_bench.py calibrate    (full-KV short-context filter, GPU) -> assoc_pairs.jsonl
"""
import hashlib
import json
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "benchmark")
NAMES = ["Nadia", "Tobias", "Ingrid", "Rafael", "Selma", "Dmitri", "Amara", "Lorenzo", "Freya", "Kenji",
         "Odile", "Bastian", "Priya", "Emeric", "Talia", "Hugo"]

LANDMARKS = [  # (landmark, city, country)
    ("the Eiffel Tower", "Paris", "France"), ("the Colosseum", "Rome", "Italy"), ("Big Ben", "London", "England"),
    ("the Statue of Liberty", "New York", "the United States"), ("the Golden Gate Bridge", "San Francisco",
                                                                  "the United States"),
    ("the Sydney Opera House", "Sydney", "Australia"), ("the Taj Mahal", "Agra", "India"),
    ("the Kremlin", "Moscow", "Russia"), ("the Brandenburg Gate", "Berlin", "Germany"),
    ("the Sagrada Familia", "Barcelona", "Spain"), ("the Acropolis", "Athens", "Greece"),
    ("the Burj Khalifa", "Dubai", "the United Arab Emirates"), ("the Christ the Redeemer statue", "Rio de Janeiro",
                                                                "Brazil"),
    ("the Forbidden City", "Beijing", "China"), ("the Leaning Tower", "Pisa", "Italy"),
    ("the CN Tower", "Toronto", "Canada"), ("the Space Needle", "Seattle", "the United States"),
    ("the Petronas Towers", "Kuala Lumpur", "Malaysia"), ("the Hollywood sign", "Los Angeles", "the United States"),
    ("Buckingham Palace", "London", "England"), ("the Alhambra", "Granada", "Spain"),
    ("the Louvre", "Paris", "France"), ("the Rijksmuseum", "Amsterdam", "the Netherlands"),
    ("the Little Mermaid statue", "Copenhagen", "Denmark"), ("the Atomium", "Brussels", "Belgium"),
    ("Charles Bridge", "Prague", "the Czech Republic"), ("Table Mountain", "Cape Town", "South Africa"),
    ("the Blue Mosque", "Istanbul", "Turkey"), ("the Gateway Arch", "St. Louis", "the United States"),
    ("Machu Picchu", None, "Peru"), ("the Great Pyramid of Giza", None, "Egypt"), ("Mount Fuji", None, "Japan"),
    ("Angkor Wat", None, "Cambodia"), ("Stonehenge", None, "England"), ("Neuschwanstein Castle", None, "Germany"),
]
NEEDLES_LANDMARK = ["Actually, {C} lives next to {L}.", "{L} is right next to where {C} lives.",
                    "{C} spent last summer working as a tour guide at {L}.",
                    "Every morning, {C} could see {L} from the bedroom window."]
Q_PLACE = "Which character has been to {P}?"

DIET = [  # (needle fact, question food) — needle and question share no content word
    ("{C} mentioned having been strictly vegan for years.", ["cheese", "eggs", "chicken", "butter", "salmon"]),
    ("There was a vegan guest at the table, named {C}.", ["cheese", "eggs", "beef", "yogurt"]),
    ("A message came in from {C} saying, \"I'm lactose intolerant.\"", ["milk", "ice cream", "cream cheese"]),
    ("{C} has celiac disease and is careful at every meal.", ["bread", "pasta", "wheat crackers"]),
    ("{C} has a severe peanut allergy.", ["satay sauce", "a Snickers bar"]),
    ("{C} has kept a strict halal diet since childhood.", ["pork", "bacon", "ham"]),
]
Q_DIET = "Which character should not eat {F}?"
Q_DRINK = "Which character should not drink {F}?"
DRINKS = {"milk"}

JOBS = [  # (needle, question)
    ("{C} has worked as a dentist for ten years.", "Which character fixes teeth for a living?"),
    ("{C} recently earned a commercial pilot's license.", "Which character is qualified to fly an airliner?"),
    ("{C} is the head chef of a busy restaurant.", "Which character cooks meals professionally?"),
    ("{C} works as a firefighter downtown.", "Which character puts out blazes as a job?"),
    ("{C} teaches mathematics at the local high school.", "Which character works with students and algebra?"),
    ("{C} is a veterinarian at the animal hospital.", "Which character treats sick dogs and cats?"),
    ("{C} works night shifts as a nurse.", "Which character cares for patients in a hospital?"),
    ("{C} is a professional violinist in the city orchestra.", "Which character plays a stringed instrument?"),
]
LANG = [  # (city, language)
    ("Lisbon", "Portuguese"), ("Madrid", "Spanish"), ("Tokyo", "Japanese"), ("Seoul", "Korean"),
    ("Cairo", "Arabic"), ("Stockholm", "Swedish"), ("Warsaw", "Polish"), ("Athens", "Greek"),
    ("Budapest", "Hungarian"), ("Helsinki", "Finnish"), ("Hanoi", "Vietnamese"), ("Bangkok", "Thai"),
]
NEEDLES_LANG = ["{C} was born and raised in {X}.", "Born and raised in {X}, {C} moved here only recently."]
Q_LANG = "Which character is most likely a native {Y} speaker?"


def _stem(w):
    return w[:-1] if len(w) > 4 and w.endswith("s") else w


def cwords(text):
    import orbital
    return {_stem(w) for w in orbital.content_words(text)}


def candidates():
    rows = []

    def add(rel, needle, question, key, fact):
        n_cw = cwords(needle.replace("{C}", ""))
        q_cw = cwords(question)
        rows.append({"rel": rel, "needle": needle, "question": question, "key": key, "fact": fact,
                     "overlap": sorted(n_cw & q_cw)})
    for L, city, country in LANDMARKS:
        for j, nt in enumerate(NEEDLES_LANDMARK):
            nd = nt.replace("{L}", L)
            if city:
                add("landmark_city", nd, Q_PLACE.replace("{P}", city), city, L)
            add("landmark_country", nd, Q_PLACE.replace("{P}", country), country, L)
    for nd, foods in DIET:
        for food in foods:
            q = (Q_DRINK if food in DRINKS else Q_DIET).replace("{F}", food)
            add("diet", nd, q, food, nd)
    for nd, q in JOBS:
        add("job", nd, q, q.split()[-1].rstrip("?"), nd)
    for city, lang in LANG:
        for nt in NEEDLES_LANG:
            add("language", nt.replace("{X}", city), Q_LANG.replace("{Y}", lang), lang, city)
    for r in rows:
        r["pair_id"] = hashlib.sha1((r["needle"] + "|" + r["question"]).encode()).hexdigest()[:12]
        r["split"] = "dev" if int(hashlib.sha1(r["fact"].encode()).hexdigest(), 16) % 10 < 3 else "test"  # by fact
    os.makedirs(OUT, exist_ok=True)
    bad = [r for r in rows if r["overlap"]]
    rows = [r for r in rows if not r["overlap"]]
    with open(os.path.join(OUT, "assoc_candidates.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(len(rows), "candidates;", len(bad), "dropped for lexical overlap:",
          [(b["needle"][:40], b["question"], b["overlap"]) for b in bad][:10])


TEMPLATE = ("You will answer a question based on the following book snippet:\n\n{haystack}\n\nUse the information "
            "provided in the book snippet to answer the question. Your answer should be short and based on either "
            "explicitly stated facts or strong, logical inferences.\n\nQuestion: {question}\n\n Return only the final "
            "answer with no additional explanation or reasoning.")  # NoLiMa's task template, verbatim
LENGTHS = (8192, 16384)
DEPTHS = (0.1, 0.25, 0.4, 0.55)  # evidence far back: needle in the first ~55% of the context


def _inst(r, char):
    return {"needle": r["needle"].replace("{C}", char), "question": r["question"], "template": TEMPLATE}


def calibrate():
    """Keep a candidate if the stock model (full KV) answers it in a ~500-token context in >= 2 of 3 draws."""
    import torch
    import nolima_run
    import runner
    tok, model, sink = runner.load()
    hb = nolima_run.books(tok)
    cands = [json.loads(l) for l in open(os.path.join(OUT, "assoc_candidates.jsonl"))]
    kept = []
    for i, r in enumerate(cands):
        hits = []
        for d in range(3):
            rng = random.Random(f"cal-{r['pair_id']}-{d}")
            char = rng.choice(NAMES)
            hay = hb[d % len(hb)]
            off = rng.randrange(0, len(hay) - 1000)
            ids = nolima_run.build(tok, _inst(r, char), hay[off:], 512, 0.5)
            out = runner.generate(model, tok, sink, ids, "baseline", max_new_tokens=16)["text"]
            hits.append(char.lower() in out.lower())
        r["cal_hits"] = sum(hits)
        if sum(hits) >= 2:
            kept.append(r)
        print(i, r["cal_hits"], r["needle"][:50], "->", r["question"], flush=True)
        torch.cuda.empty_cache()
    with open(os.path.join(OUT, "assoc_calibration.jsonl"), "w") as f:
        for r in cands:
            f.write(json.dumps(r) + "\n")
    print(len(kept), "of", len(cands), "kept")


def freeze():
    """Final sample list: every kept pair at each length, with deterministic character, book, offset and depth;
    drops samples whose question key occurs in the haystack slice. Writes assoc_spec.jsonl and prints its sha256."""
    import nolima_run
    import runner
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.path.join(HERE, "models", "MiniCPM5-2B"))
    hb = nolima_run.books(tok)
    cal = [json.loads(l) for l in open(os.path.join(OUT, "assoc_calibration.jsonl"))]
    rows, drop = [], 0
    for r in cal:
        if r["cal_hits"] < 2:
            continue
        for L in LENGTHS:
            rng = random.Random(f"spec-{r['pair_id']}-{L}")
            char = rng.choice(NAMES)
            b = rng.randrange(len(hb))
            off = rng.randrange(0, len(hb[b]) - L - 10)
            depth = rng.choice(DEPTHS)
            ids = nolima_run.build(tok, _inst(r, char), hb[b][off:], L, depth)
            text = tok.decode(ids[0])
            hay_only = text.replace(r["needle"].replace("{C}", char), "").replace(r["question"], "")
            if re.search(r"\b" + re.escape(r["key"]) + r"\b", hay_only, re.I) or char in hay_only:
                drop += 1
                continue
            rows.append({**{k: r[k] for k in ("pair_id", "rel", "needle", "question", "key", "fact", "split")},
                         "len": L, "char": char, "book": b, "offset": off, "depth": depth,
                         "n_tokens": int(ids.shape[1]),
                         "ids_sha256": hashlib.sha256(json.dumps(ids[0].tolist()).encode()).hexdigest()})
    path = os.path.join(OUT, "assoc_spec.jsonl")
    with open(path, "w") as f:
        for x in rows:
            f.write(json.dumps(x) + "\n")
    print(len(rows), "samples;", drop, "dropped (key or name in haystack); sha256",
          hashlib.sha256(open(path, "rb").read()).hexdigest())


if __name__ == "__main__":
    {"candidates": candidates, "calibrate": calibrate, "freeze": freeze}[sys.argv[1]]()
