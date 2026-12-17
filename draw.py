#!/usr/bin/env python3
"""Stage 3: draw the forum questions. From data/candidates-dated.json, a seeded draw in a fixed order, balanced
across the six question types where the pool allows (round robin), at most 30 percent from any one site. The draw
takes --per questions in order; keys are built for them, and the study uses the first 150 in draw order whose key
is usable, so a dropped key never lets anyone pick a replacement. A question the two classifiers typed differently
counts under the first classifier's type (Claude Haiku 5.5); both types stay on the row. The label-fact questions
built from the NIH label database are a separate set (L ids) and are not drawn here.
Writes data/questions.json. Usage: python3 draw.py [--per 175]"""
import argparse, random, collections
from gs_common import load, save

SEED = 20261210
TYPES = ["interactions", "dose", "special_groups", "efficacy", "label_facts", "rules_testing"]


def qtype(c):
    first = (c.get("type") or "").split("|")[0]
    return first if first in TYPES else "efficacy"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--per", type=int, default=175); ap.add_argument("--keep", type=int, default=150)
    a = ap.parse_args()
    if load("keys.json"):
        raise SystemExit("keys.json exists: a new draw would renumber questions under their keys. Move data/keys.json aside first.")
    pool = sorted(load("candidates-dated.json"), key=lambda c: c["url"])   # fixed order before the seeded shuffle
    rng = random.Random(SEED)
    rng.shuffle(pool)
    by_type = {t: [c for c in pool if qtype(c) == t] for t in TYPES}
    host_cap = max(1, int(0.30 * a.keep))   # 30 percent of the study set (150), not of the draw (review 2026-12-10)
    hosts, picked = collections.Counter(), []
    while len(picked) < a.per and any(by_type.values()):
        for t in TYPES:   # round robin keeps the balance until a type runs out
            while by_type[t]:
                c = by_type[t].pop(0)
                h = c["url"].split("/")[2]
                if hosts[h] < host_cap:
                    hosts[h] += 1; picked.append({**c, "type_both": c.get("type"), "type": t}); break
            if len(picked) >= a.per:
                break
    out = [{"qid": f"S{i+1:03d}", "draw_order": i + 1, **c} for i, c in enumerate(picked)]
    save("questions.json", out)
    print(f"pool {len(pool)}, drew {len(out)}")
    print("types:", dict(collections.Counter(c["type"] for c in out)))
    print("sites:", hosts.most_common())
    print("post dates by quarter:", dict(sorted(collections.Counter(c["post_date"][:4] + "Q" + str((int(c["post_date"][5:7]) - 1) // 3 + 1) for c in out).items())))
    print("date from page vs Exa:", dict(collections.Counter(c["date_source"] for c in out)))


if __name__ == "__main__":
    main()
