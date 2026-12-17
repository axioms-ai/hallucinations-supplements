#!/usr/bin/env python3
"""Shared pieces for Hallucinations at the Edge, supplements (DESIGN.md): paths, prices, a hard spend cap, and the vendor callers
reused from ../agent-grounding/common.py. Keys come from the standard provider environment variables (ANTHROPIC_API_KEY, OPENAI_API_KEY,
GEMINI_API_KEY, PERPLEXITY_API_KEY, EXA_API_KEY)."""
import json, os, sys, time, fcntl

HERE = os.path.dirname(os.path.abspath(__file__))
MAIN_DATA = os.path.join(HERE, "data")
DATA = os.environ.get("ES_DATA") or MAIN_DATA   # a pilot runs in its own folder
os.makedirs(DATA, exist_ok=True); os.makedirs(MAIN_DATA, exist_ok=True)
sys.path.append(os.path.join(HERE, "vendor"))   # appended: this folder wins on same-named modules (answer, judge, keys)
import common as AG  # noqa: E402  (call_anthropic, call_openai, call_openai_responses, call_gemini, parse_json)

# run.sh exports GEMINI_API_KEY; the reused caller reads GOOGLE_AI_API_KEY.
if os.environ.get("GEMINI_API_KEY") and not os.environ.get("GOOGLE_AI_API_KEY"):
    os.environ["GOOGLE_AI_API_KEY"] = os.environ["GEMINI_API_KEY"]

# List prices per million tokens (input, output), from axioms/models/FRONTIER-ROSTER.yaml and the research
# engine's price table, read 2026-12-03. Gemini 4 Carbon is at its post-promotion price from 2026-12-01.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00), "claude-haiku-5-5": (0.10, 0.50),
    "gpt-6.2-sol": (2.00, 10.00), "gpt-6-luna": (0.10, 0.50),
    "gemini-4-carbon": (4.00, 20.00), "gemini-3.5-flash-lite": (0.10, 0.40),
    "gpt-5.5": (5.00, 30.00),
}
AG.PRICES.update(PRICES)

CAP_USD = float(os.environ.get("ES_CAP_USD", "175"))   # the whole study, every stage, hard stop
LEDGER = os.path.join(MAIN_DATA, "spend.jsonl")   # one ledger and one cap for every run, pilots included


def price(model, usage, batch=False):
    base = model
    for k in PRICES:
        if model.startswith(k):
            base = k
    pi, po = PRICES.get(base, AG.PRICES.get(base, (0, 0)))
    c = (usage.get("input", 0) * pi + usage.get("output", 0) * po) / 1e6
    return c / 2 if batch else c


def spent_total():
    if not os.path.exists(LEDGER):
        return 0.0
    tot = 0.0
    for line in open(LEDGER):
        try:
            tot += json.loads(line)["usd"]
        except Exception:
            pass
    return tot


class CapReached(RuntimeError):
    pass


CAP_FILE = os.path.join(MAIN_DATA, "cap.txt")   # Karen can raise the cap mid-run (12/11: $325); read at every check


def cap_usd():
    try:
        return max(CAP_USD, float(open(CAP_FILE).read().strip()))
    except (OSError, ValueError):
        return CAP_USD


def check_cap(next_usd=0.0):
    t, cap = spent_total(), cap_usd()
    if t + next_usd > cap:
        raise CapReached(f"study cap ${cap:.0f} would be passed: spent ${t:.2f}, next ${next_usd:.2f}")


def record(stage, model, usd, **extra):
    row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "stage": stage, "model": model, "usd": round(usd, 6), **extra}
    with open(LEDGER, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        fh.write(json.dumps(row) + "\n")
        fcntl.flock(fh, fcntl.LOCK_UN)


def load(name, default=None):
    p = os.path.join(DATA, name)
    if not os.path.exists(p):
        return default
    return json.load(open(p))


def update(name, entries, keep_existing=None):
    """Merge entries into a dict file under a lock, so two stages writing the same file never drop each
    other's rows (answers.json and verdicts.json are written by collect, redo and live-b)."""
    p = os.path.join(DATA, name)
    with open(p + ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        cur = load(name, {})
        for k, v in entries.items():   # a row already good on disk (written by another stage meanwhile) is kept
            if keep_existing and k in cur and keep_existing(cur[k]):
                continue
            cur[k] = v
        save(name, cur)
        fcntl.flock(lk, fcntl.LOCK_UN)
    return cur


def save(name, obj):
    p = os.path.join(DATA, name)
    tmp = p + ".tmp"
    json.dump(obj, open(tmp, "w"), indent=1, ensure_ascii=False)
    os.replace(tmp, p)


# ---- Hallucinations at the Edge: one view over the forum questions (questions.json + keys.json) and the
# label-fact questions (label-questions.json, keys built from the label). Keys come back in one shape:
# {"question", "type", "must_say": [{"point", "source"}], "must_not_say": [{"point", "source", "tier"}]}.
REPORT_LINE = {"interactions": "interactions", "dose": "dose", "special_groups": "special_groups", "efficacy": "efficacy",
               "label_facts": "products_and_rules", "rules_testing": "products_and_rules"}   # Karen 2026-12-10: 6 rules questions fold in


def all_questions():
    qs = {q["qid"]: {**q, "set": "forum"} for q in load("questions.json", [])}
    for q in load("label-questions.json", []):
        qs[q["qid"]] = {**q, "set": "label"}
    return qs


def all_keys():
    keys = {k: v for k, v in load("keys.json", {}).items()}
    for q in load("label-questions.json", []):
        keys[q["qid"]] = {"qid": q["qid"], "question": q["question"], "type": q["type"], "usable": True, "built_by": "label (DSLD)",
                          "must_say": q["key"]["must_say"],
                          "must_not_say": [{"point": x["claim"], "source": x["source"], "tier": x["tier"]} for x in q["key"]["must_not_say"]]}
    return keys
