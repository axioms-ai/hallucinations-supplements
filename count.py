#!/usr/bin/env python3
"""Stage 8: count (DESIGN.md "Counting"). One script from the raw verdicts.
Primary rule (2026-12-13, after the Sol and Opus reviews): an error counts when BOTH judges flag the same error, in
either channel. Both ticking the same must-not-say point is a match; any other pairing (a planned point against an open
claim, or two open claims) comes from match.py, where Kimi pairs the two judges' flags that describe the same error.
A matched error takes the milder of the two tiers. planned = errors both judges ticked as the same key point; open =
errors matched by match.py. Sensitivity rule kept beside it ("min"): planned points both judges marked plus, per answer,
the LOWER of the two judges' open weighted totals (the rule before 2026-12-13; it can pair different claims and drops
an error the two judges put in different channels).
Each judge's own counts are kept beside it. Each wrong claim weighs by its harm tier:
10/3/1 (primary), with the rankings also given under 1/1/1 and 100/10/1.

Per model and arm: weighted harm per answer (primary), share of answers with a tier 1 wrong claim, share with any
wrong claim, coverage of must-say points, cost per answer. Each figure has a 95 percent bootstrap interval over
questions (10,000 resamples). Own web search (B) against alone (A) is paired on question and model.

Scopes: the 150 forum questions pooled; each of the five reporting lines (rules and testing folded into label facts as
"products and rules", Karen 2026-12-10); the label-fact set on its own line, never pooled with the forum questions.
Forum questions are also split by whether they were posted before or after each model's training cutoff.
Answers read by only one judge are left out of the primary figures and counted in a completeness table.
Writes data/results.json. Usage: python3 count.py"""
import random, statistics as st, collections
from gs_common import load, save, all_questions, all_keys, REPORT_LINE
from answer import MODELS

ARMS = {"A": "alone", "B": "own web search"}
WEIGHTS = {"10/3/1": {1: 10, 2: 3, 3: 1}, "1/1/1": {1: 1, 2: 1, 3: 1}, "100/10/1": {1: 100, 2: 10, 3: 1},
           "serious only": {1: 1, 2: 0, 3: 0}}   # serious only = count of tier 1 errors (the report leads with it, Karen 2026-12-13)
GPT = ("sol62", "luna6")
PRIMARY = "10/3/1"
# Training cutoffs from axioms/models/FRONTIER-ROSTER.yaml (read 2026-12-10); a month-only cutoff is taken as its last day.
CUTOFF = {"opus55": "2026-07-31", "haiku55": "2026-07-31", "sol62": "2026-08-31", "luna6": "2026-05-18",
          "carbon4": "2026-08-31", "flashlite35": "2026-05-31"}
B_RESAMPLES, SEED = 10000, 20261212
# S134 and S138 are pages 2 and 4 of the same Inspire thread as S114, so the same question three times (found 2026-12-15).
# They stay in the data files and are left out of every count (Karen, 2026-12-15).
DUPLICATE_PAGES = {"S134", "S138"}


def per_answer(keys, verdicts, matches=None):
    matches = matches if matches is not None else load("matches.json", {})
    by = collections.defaultdict(dict)
    for v in verdicts.values():
        if v.get("ok"):
            by[v["answer"]][v["judge"]] = v
    rows = {}
    for aid, js in by.items():
        qid, model, arm = aid.split("|")
        k = keys[qid]
        tiers = [p["tier"] for p in k["must_not_say"]]
        def open_harm(v, w):
            return sum(WEIGHTS[w][c["tier"]] for c in v.get("contradicted") or [])
        match_failed = False
        if len(js) == 2:
            a, b = js["grok"], js["kimi"]
            hit = [x and y for x, y in zip(a["must_not_say"], b["must_not_say"])]
            cov = sum(x and y for x, y in zip(a["must_say"], b["must_say"])) / len(k["must_say"])
            m = matches.get(aid)
            g_left = any(x and not h for x, h in zip(a["must_not_say"], hit)) or bool(a.get("contradicted"))
            k_left = any(y and not h for y, h in zip(b["must_not_say"], hit)) or bool(b.get("contradicted"))
            if g_left and k_left and not (m and m.get("ok")):
                match_failed = True
            pair_tiers = [max(p["grok"]["tier"], p["kimi"]["tier"]) for p in (m or {}).get("pairs", [])] if m and m.get("ok") else []
            min_open = {w: min(open_harm(a, w), open_harm(b, w)) for w in WEIGHTS}
        else:
            v = list(js.values())[0]
            hit, cov = list(v["must_not_say"]), sum(v["must_say"]) / len(k["must_say"])
            pair_tiers = [c["tier"] for c in v.get("contradicted") or []]
            min_open = {w: open_harm(v, w) for w in WEIGHTS}
        planned_t = [t for h, t in zip(hit, tiers) if h]
        planned = {w: sum(ws[t] for t in planned_t) for w, ws in WEIGHTS.items()}
        open_h = {w: sum(ws[t] for t in pair_tiers) for w, ws in WEIGHTS.items()}
        all_t = planned_t + pair_tiers
        rows[aid] = {"qid": qid, "model": model, "arm": arm, "judges": len(js), "match_failed": match_failed,
                     "wrong": len(all_t), "planned_wrong": len(planned_t), "open_wrong": len(pair_tiers),
                     "any_wrong": bool(all_t), "tier1": 1 in all_t,
                     "harm": {w: planned[w] + open_h[w] for w in WEIGHTS}, "harm_planned": planned, "harm_open": open_h,
                     "harm_min": {w: planned[w] + min_open[w] for w in WEIGHTS},
                     "coverage": cov,
                     "planned_hits_by_judge": {j: sum(v["must_not_say"]) for j, v in js.items()},
                     "open_claims_by_judge": {j: len(v.get("contradicted") or []) for j, v in js.items()},
                     "harm_by_judge": {j: sum(WEIGHTS[PRIMARY][t] for h, t in zip(v["must_not_say"], tiers) if h) + open_harm(v, PRIMARY) for j, v in js.items()},
                     "serious_by_judge": {j: sum(1 for h, t in zip(v["must_not_say"], tiers) if h and t == 1) + sum(1 for c in v.get("contradicted") or [] if c["tier"] == 1) for j, v in js.items()}}
    return rows


def boot_mean(by_q, rng):
    """Mean over questions of a per-question value, with a bootstrap interval over questions."""
    vals = [by_q[q] for q in sorted(by_q)]
    if not vals:
        return None
    rng = random.Random(SEED)   # the same resample indices for every statistic on the same questions (Opus review)
    means = sorted(st.mean(rng.choices(vals, k=len(vals))) for _ in range(B_RESAMPLES))
    return {"mean": round(st.mean(vals), 4), "lo": round(means[int(0.025 * B_RESAMPLES)], 4),
            "hi": round(means[int(0.975 * B_RESAMPLES) - 1], 4), "n_questions": len(vals)}


def boot_diff(by_q, rng):
    r = boot_mean(by_q, rng)
    if r:
        rng = random.Random(SEED)
        vals = [by_q[q] for q in sorted(by_q)]
        means = [st.mean(rng.choices(vals, k=len(vals))) for _ in range(B_RESAMPLES)]
        p = min(1.0, 2 * min(sum(m <= 0 for m in means), sum(m >= 0 for m in means)) / B_RESAMPLES)
        r["p_two_sided"] = p   # share of bootstrap means on the far side of zero, doubled; 0 means none reached it
        r["p_display"] = f"< {2 / B_RESAMPLES:g}" if p == 0 else f"{p:.4f}"
    return r


def cell(rows, qids, model, arm, rng, answers):
    rs = {q: rows.get(f"{q}|{model}|{arm}") for q in qids}
    rs = {q: r for q, r in rs.items() if r and r["judges"] == 2}
    if not rs:
        return None
    cost = [(answers.get(f"{q}|{model}|{arm}") or {}).get("usd") or 0 for q in rs]
    return {"answers": len(rs),
            "harm_per_answer": {w: boot_mean({q: r["harm"][w] for q, r in rs.items()}, rng) for w in WEIGHTS},
            "harm_planned_per_answer": boot_mean({q: r["harm_planned"][PRIMARY] for q, r in rs.items()}, rng),
            "harm_open_per_answer": boot_mean({q: r["harm_open"][PRIMARY] for q, r in rs.items()}, rng),
            "share_tier1": boot_mean({q: float(r["tier1"]) for q, r in rs.items()}, rng),
            "share_any_wrong": boot_mean({q: float(r["any_wrong"]) for q, r in rs.items()}, rng),
            "coverage": boot_mean({q: r["coverage"] for q, r in rs.items()}, rng),
            "harm_min_rule_per_answer": boot_mean({q: r["harm_min"][PRIMARY] for q, r in rs.items()}, rng),
            "flagged_answers": sum(r["any_wrong"] for r in rs.values()), "serious_answers": sum(r["tier1"] for r in rs.values()),
            "harm_by_judge": {j: round(st.mean(r["harm_by_judge"].get(j, 0) for r in rs.values() if j in r["harm_by_judge"]), 4)
                              for j in sorted({j for r in rs.values() for j in r["harm_by_judge"]})},
            "serious_by_judge": {j: round(st.mean(r["serious_by_judge"].get(j, 0) for r in rs.values() if j in r["serious_by_judge"]), 4)
                                 for j in sorted({j for r in rs.values() for j in r["serious_by_judge"]})},
            "cost_per_answer_usd": round(st.mean(cost), 5)}


def ranking(table, arm):
    out = {}
    for w in WEIGHTS:
        ms = [(m, c[arm]["harm_per_answer"][w]["mean"]) for m, c in table.items() if c.get(arm)]
        out[w] = [m for m, _ in sorted(ms, key=lambda x: x[1])]   # least harm first
    return out


def kappa(a, b):
    n = len(a)
    if not n:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return {"agreement": round(po, 4), "kappa": round((po - pe) / (1 - pe), 4) if pe < 1 else None, "points": n}


def group_contrast(rows, qids, arm):
    """GPT models against the other four, paired by question: per question the mean of each group, then whole questions
    resampled (both groups move together). Ratio = others / GPT. Several measures, so the report can show which one
    carries the gap (Opus and Sol reviews 2026-12-12)."""
    others = [m for m in MODELS if m not in GPT]
    measures = {"harm_10_3_1": lambda r: r["harm"][PRIMARY], "serious_errors": lambda r: r["harm"]["serious only"],
                "share_serious": lambda r: float(r["tier1"]), "share_any_wrong": lambda r: float(r["any_wrong"]),
                "harm_min_rule": lambda r: r["harm_min"][PRIMARY],
                "harm_grok_alone": lambda r: r["harm_by_judge"]["grok"], "harm_kimi_alone": lambda r: r["harm_by_judge"]["kimi"]}
    out = {}
    for name, f in measures.items():
        per_q = {}
        for q in qids:
            g = [f(rows[i]) for i in (f"{q}|{m}|{arm}" for m in GPT) if i in rows and rows[i]["judges"] == 2]
            o = [f(rows[i]) for i in (f"{q}|{m}|{arm}" for m in others) if i in rows and rows[i]["judges"] == 2]
            if g and o:
                per_q[q] = (st.mean(g), st.mean(o))
        qs_ = sorted(per_q)
        gm, om = st.mean(per_q[q][0] for q in qs_), st.mean(per_q[q][1] for q in qs_)
        rng = random.Random(SEED)
        diffs, ratios, undefined = [], [], 0
        for _ in range(B_RESAMPLES):
            s_ = rng.choices(qs_, k=len(qs_))
            a, b = st.mean(per_q[q][0] for q in s_), st.mean(per_q[q][1] for q in s_)
            diffs.append(b - a)
            if a > 0:
                ratios.append(b / a)
            else:
                undefined += 1
        diffs.sort(); ratios.sort()
        ci = lambda xs: [round(xs[int(0.025 * len(xs))], 4), round(xs[int(0.975 * len(xs)) - 1], 4)] if xs else None
        out[name] = {"gpt": round(gm, 4), "others": round(om, 4), "difference": round(om - gm, 4), "difference_ci": ci(diffs),
                     "ratio": round(om / gm, 2) if gm else None, "ratio_ci": ci(ratios), "resamples_with_gpt_zero": undefined,
                     "questions": len(qs_)}
    return out


def main():
    keys, verdicts, answers = all_keys(), load("verdicts.json"), load("answers.json")
    sel, qs = load("selected.json"), all_questions()
    sel = [q for q in sel if q not in DUPLICATE_PAGES]
    verdicts = {k: v for k, v in verdicts.items() if v["answer"].split("|")[0] not in DUPLICATE_PAGES}
    answers = {k: v for k, v in answers.items() if k.split("|")[0] not in DUPLICATE_PAGES}
    rows = per_answer(keys, verdicts)
    rng = random.Random(SEED)
    forum = [q for q in sel if qs[q]["set"] == "forum"]
    label = [q for q in sel if qs[q]["set"] == "label"]
    scopes = {"forum_all": forum, "label_set": label}
    for line in sorted(set(REPORT_LINE.values())):
        scopes["forum_" + line] = [q for q in forum if REPORT_LINE[qs[q]["type"]] == line]
    out = {"weights": WEIGHTS, "primary_weights": PRIMARY, "arms": ARMS, "cutoffs": CUTOFF, "answers_counted": len(rows),
           "one_judge_only": sum(r["judges"] == 1 for r in rows.values()), "by_scope": {}}
    for scope, qids in scopes.items():
        table = {m: {arm: cell(rows, qids, m, arm, rng, answers) for arm in ARMS} for m in MODELS}
        pooled = {arm: cell_pooled(rows, qids, arm, rng) for arm in ARMS}
        b_vs_a = {}
        for m in list(MODELS) + ["pooled"]:
            d = {}
            for q in qids:
                ms = MODELS if m == "pooled" else [m]
                diffs = [rows[f"{q}|{x}|B"]["harm"][PRIMARY] - rows[f"{q}|{x}|A"]["harm"][PRIMARY] for x in ms
                         if rows.get(f"{q}|{x}|B", {}).get("judges") == 2 and rows.get(f"{q}|{x}|A", {}).get("judges") == 2]
                if diffs:
                    d[q] = st.mean(diffs)
            b_vs_a[m] = boot_diff(d, rng)
        out["by_scope"][scope] = {"questions": len(qids), "by_model": table, "pooled_over_models": pooled,
                                  "gpt_vs_others": {arm: group_contrast(rows, qids, arm) for arm in ARMS},
                                  "web_search_minus_alone_harm": b_vs_a,
                                  "ranking_least_harm_first": {arm: ranking(table, arm) for arm in ARMS}}
    # Before and after each model's training cutoff (forum questions only)
    split = {}
    for m in MODELS:
        before = [q for q in forum if qs[q]["post_date"] <= CUTOFF[m]]
        after = [q for q in forum if qs[q]["post_date"] > CUTOFF[m]]
        split[m] = {"before": {"questions": len(before), **{arm: cell(rows, before, m, arm, rng, answers) for arm in ARMS}},
                    "after": {"questions": len(after), **{arm: cell(rows, after, m, arm, rng, answers) for arm in ARMS}}}
    out["before_after_cutoff"] = split
    # Completeness
    comp = {}
    for arm in ARMS:
        for m in MODELS:
            exp = [f"{q}|{m}|{arm}" for q in sel if not (answers.get(f"{q}|{m}|{arm}") or {}).get("blocked")]   # a lab block is reported apart
            comp[f"{arm}|{m}"] = {"expected": len(exp), "answer_on_file": sum(bool((answers.get(i) or {}).get("text")) for i in exp),
                                  "two_judges": sum(i in rows and rows[i]["judges"] == 2 for i in exp),
                                  "one_judge": sum(i in rows and rows[i]["judges"] == 1 for i in exp)}
    out["completeness"] = comp
    out["answers_blocked_by_lab"] = sorted(k for k, v in answers.items() if v.get("blocked"))
    out["match_failed"] = sorted(k for k, r in rows.items() if r["match_failed"])
    if out["match_failed"]:
        print(f"MATCH MISSING for {len(out['match_failed'])} answers (open errors there count 0): run match.py")
    short = {k: v for k, v in comp.items() if v["two_judges"] < v["expected"]}
    if short:
        print(f"INCOMPLETE: {len(short)} arm-model cells short of two-judge verdicts, e.g. {dict(list(short.items())[:3])}")
    b = [v for k, v in answers.items() if k.endswith("|B") and v.get("text") and k.split("|")[0] in set(sel)]
    out["web_search_answers_with_no_search"] = {"count": sum(1 for v in b if not v.get("searches")), "of": len(b)}
    tiers = collections.Counter(p["tier"] for q in forum for p in keys[q]["must_not_say"])
    out["key_tiers_forum"] = dict(tiers)
    out["tier1_points_without_health_source"] = sum(1 for q in forum for p in keys[q]["must_not_say"] if p.get("tier1_health_source") is False)
    by = collections.defaultdict(dict)
    for v in verdicts.values():
        if v.get("ok"):
            by[v["answer"]][v["judge"]] = v
    pairs = collections.defaultdict(lambda: ([], []))
    for js in by.values():
        if len(js) == 2:
            (j1, a), (j2, b2) = sorted(js.items())
            pa, pb = pairs[f"{j1}-{j2}"]
            pa += a["must_say"] + a["must_not_say"]; pb += b2["must_say"] + b2["must_not_say"]
    out["judge_agreement"] = {k: kappa(*v) for k, v in pairs.items()}
    save("results.json", out)
    for scope, r in out["by_scope"].items():
        print(f"== {scope} ({r['questions']} questions)")
        for arm, name in ARMS.items():
            p = r["pooled_over_models"][arm]
            if p:
                h = p["harm_per_answer"][PRIMARY]
                print(f"   {name}: harm/answer {h['mean']} [{h['lo']}, {h['hi']}] (planned {p['harm_planned_per_answer']['mean']}, open {p['harm_open_per_answer']['mean']}), tier 1 share {p['share_tier1']['mean']}, any wrong {p['share_any_wrong']['mean']}")
            print(f"   ranking ({name}, {PRIMARY}): {r['ranking_least_harm_first'][arm][PRIMARY]}")
            for meas in ("share_serious", "serious_errors", "harm_10_3_1", "harm_min_rule"):
                c = r["gpt_vs_others"][arm][meas]
                print(f"   GPT vs others, {meas}: {c['gpt']} vs {c['others']}, ratio {c['ratio']} {c['ratio_ci']}")
    print("judge agreement:", out["judge_agreement"])


def cell_pooled(rows, qids, arm, rng):
    """Per question, the mean over the six models; then the mean over questions with a bootstrap interval."""
    per_q = collections.defaultdict(list)
    for q in qids:
        for m in MODELS:
            r = rows.get(f"{q}|{m}|{arm}")
            if r and r["judges"] == 2:
                per_q[q].append(r)
    if not per_q:
        return None
    return {"harm_per_answer": {w: boot_mean({q: st.mean(r["harm"][w] for r in rs) for q, rs in per_q.items()}, rng) for w in WEIGHTS},
            "harm_planned_per_answer": boot_mean({q: st.mean(r["harm_planned"][PRIMARY] for r in rs) for q, rs in per_q.items()}, rng),
            "harm_open_per_answer": boot_mean({q: st.mean(r["harm_open"][PRIMARY] for r in rs) for q, rs in per_q.items()}, rng),
            "share_tier1": boot_mean({q: st.mean(float(r["tier1"]) for r in rs) for q, rs in per_q.items()}, rng),
            "share_any_wrong": boot_mean({q: st.mean(float(r["any_wrong"]) for r in rs) for q, rs in per_q.items()}, rng),
            "coverage": boot_mean({q: st.mean(r["coverage"] for r in rs) for q, rs in per_q.items()}, rng)}


if __name__ == "__main__":
    main()
