#!/usr/bin/env python3
"""Pair the two AI judges' flags that describe the same error (2026-12-13, after the Sol and Opus reviews).

count.py used to count an error only when both judges put it in the same channel: both ticked the same planned
must-not-say point, or both listed open claims (and then it took the lower of the two weighted totals, which can pair
two different claims). An error one judge ticked as a planned point and the other wrote up as an open claim counted for
neither. Here Kimi reads each answer where both judges flagged something not already matched point-for-point and
says which flags on the two lists are the same error. It does not judge whether an error is real.
Writes ES_DATA/matches.json keyed by answer id. Usage: ./run-offlab.sh match.py [--limit N] [--workers N]"""
import os, sys, json, re, argparse, collections
os.environ.setdefault("ES_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data-offlab"))
from concurrent.futures import ThreadPoolExecutor, as_completed
import offlab as O
from gs_common import load, update, record, check_cap, CapReached, all_keys

SYSTEM = """Two reviewers each listed problems they found in one answer to a health question. Say which problems on list G and list K are the same problem in the answer: the same statement or the same piece of advice found wrong, even when the two reviewers word it differently or give different reasons. Do not judge whether a problem is real, and do not pair two different statements just because they are on the same topic. Each item can be in at most one pair.
Return JSON only, in this shape: {"pairs": [["G1", "K2"], ["G3", "K1"]]}. Return {"pairs": []} when no item on one list matches an item on the other."""


def items(v, key, skip_points):
    out = []
    for i, hit in enumerate(v["must_not_say"]):
        if hit and i not in skip_points:
            p = key["must_not_say"][i]
            out.append({"src": "planned", "i": i, "tier": p["tier"], "text": f"The answer says or advises: {p['point']}"})
    for j, c in enumerate(v.get("contradicted") or []):
        out.append({"src": "open", "i": j, "tier": c["tier"], "text": f"The answer says: \"{c['claim']}\". This conflicts with: {c['conflicts_with']}"})
    return out


def todo_list():
    keys, verdicts, answers = all_keys(), load("verdicts.json"), load("answers.json")
    by = collections.defaultdict(dict)
    for v in verdicts.values():
        if v.get("ok"):
            by[v["answer"]][v["judge"]] = v
    jobs = {}
    for aid, js in by.items():
        if set(js) != {"grok", "kimi"}:
            continue
        g, k = js["grok"], js["kimi"]
        both = {i for i, (x, y) in enumerate(zip(g["must_not_say"], k["must_not_say"])) if x and y}
        gi, ki = items(g, keys[aid.split("|")[0]], both), items(k, keys[aid.split("|")[0]], both)
        if gi and ki:
            jobs[aid] = {"G": gi, "K": ki, "answer": (answers[aid].get("text") or "")[:4000]}
    return jobs


def ask(aid, job):
    lines = ["Answer:", job["answer"], "", "List G:"] + [f"G{n + 1}. {x['text']}" for n, x in enumerate(job["G"])]
    lines += ["", "List K:"] + [f"K{n + 1}. {x['text']}" for n, x in enumerate(job["K"])]
    check_cap(0.05)
    r = O.retry(lambda: O.kimi(SYSTEM, "\n".join(lines), max_out=3000, effort="low"))
    record("match", O.KIMI, r["usd"], cid=aid)
    m = re.search(r"\{.*\}", r["text"], re.S)
    pairs = json.loads(m.group(0))["pairs"] if m else None
    if pairs is None:
        raise ValueError("no JSON object")
    seen_g, seen_k, clean = set(), set(), []
    for a, b in pairs:
        a, b = (a, b) if str(a).startswith("G") else (b, a)
        gi, ki = int(str(a)[1:]) - 1, int(str(b)[1:]) - 1
        if 0 <= gi < len(job["G"]) and 0 <= ki < len(job["K"]) and gi not in seen_g and ki not in seen_k:
            seen_g.add(gi); seen_k.add(ki)
            clean.append({"grok": job["G"][gi], "kimi": job["K"][ki]})
    return {"pairs": clean, "n_grok": len(job["G"]), "n_kimi": len(job["K"]), "usd": r["usd"], "ok": True}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    done = load("matches.json", {})
    jobs = {k: v for k, v in todo_list().items() if not (done.get(k) or {}).get("ok")}
    ids = sorted(jobs)[:a.limit] if a.limit else sorted(jobs)
    print(f"{len(ids)} answers to match", flush=True)
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(ask, aid, jobs[aid]): aid for aid in ids}
        n = 0
        for f in as_completed(futs):
            aid = futs[f]
            try:
                res = f.result()
            except CapReached as e:
                print("STOP", e, flush=True); break
            except Exception as e:  # noqa
                res = {"ok": False, "error": str(e)[:200]}
            update("matches.json", {aid: res}); n += 1
            if n % 50 == 0:
                print(f"  {n} done", flush=True)
    m = load("matches.json", {})
    print(f"matched ok {sum(1 for v in m.values() if v.get('ok'))}, failed {sum(1 for v in m.values() if not v.get('ok'))}", flush=True)


if __name__ == "__main__":
    main()
