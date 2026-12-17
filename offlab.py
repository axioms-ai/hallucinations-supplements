#!/usr/bin/env python3
"""Off-lab re-key and re-judge (Karen, 2026-12-11). In the main run the GPT models scored about ten times cleaner than
every other model, under every judge, and they matched the key's must-say points far better. GPT-6.1 Terra wrote lab A
of every forum key, so the key may carry OpenAI's framing. Here neither the keys nor the judges come from a lab that
made an answering model:
  keys:   lab A Grok 4.7 (xAI web search), lab B Kimi K3.1 Pro (searching through an Exa tool), merged by Kimi K3.1 Pro with the
          same prompt and rule as keys.py (a lab A point stays unless lab B contradicts it; the higher tier wins).
  judges: Grok 4.7 and Kimi K3.1 Pro both read EVERY answer (no lab is skipped, since neither made one), same prompt
          as judge.py, live calls.
The label-fact keys come from the label (DSLD) and are reused as they are. The answers are the main run's answers,
copied, never re-asked. Everything lands in its own folder (ES_DATA, default data-offlab-pilot); spend goes on the one
study ledger under the one cap.
Usage: ./run-offlab.sh offlab.py setup --forum 8 --label 2 | keys | judge | count | all"""
import os, sys, json, random, time, argparse, urllib.request, urllib.error
os.environ.setdefault("ES_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data-offlab-pilot"))
from concurrent.futures import ThreadPoolExecutor, as_completed
import gs_common as G
from gs_common import AG, load, save, update, record, check_cap, CapReached, REPORT_LINE

GROK, KIMI = "grok-4.7", "kimi-k3.1-pro"
G.PRICES[GROK] = (2.00, 6.00); G.PRICES[KIMI] = (2.00, 10.00)   # FRONTIER-ROSTER grok-4.7; Kimi as check-axioms baseline.json
AG.PRICES.update({GROK: G.PRICES[GROK], KIMI: G.PRICES[KIMI]})
GROK_SEARCH_USD = 0.005   # per web search call, estimate (as offlab_judges.py)


def _post(url, key, body, timeout=600):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def _responses(model, url, envkey, system, user, max_out, search, max_searches, effort, search_usd):
    body = {"model": model, "instructions": system, "input": user, "max_output_tokens": max_out, "reasoning": {"effort": effort}}
    if search:
        body["tools"] = [{"type": "web_search"}]; body["max_tool_calls"] = max_searches
    d = _post(url, os.environ[envkey].strip(), body)
    u = d.get("usage") or {}
    usage = {"input": u.get("input_tokens", 0), "output": u.get("output_tokens", 0)}
    n = sum(1 for o in d.get("output", []) if o.get("type") == "web_search_call")
    msgs = [o for o in d.get("output", []) if o.get("type") == "message"]
    final = [m for m in msgs if m.get("phase") == "final_answer"] or msgs[-1:]
    text = "".join(c.get("text", "") for m in final for c in m.get("content", []) if c.get("type") in ("output_text", "text"))
    if d.get("status") not in (None, "completed"):
        raise RuntimeError(f"{model} status {d.get('status')}: {str(d.get('incomplete_details'))[:120]}")
    return {"text": text, "usage": usage, "searches": n, "usd": G.price(model, usage) + n * search_usd}


def grok(system, user, max_out=6000, search=False, max_searches=8, effort="medium"):
    return _responses(GROK, "https://api.x.ai/v1/responses", "XAI_API_KEY", system, user, max_out, search, max_searches, effort, GROK_SEARCH_USD)


EXA_USD = 0.01   # per Exa search with text for 6 results, list ($0.005 search + $0.001 per page of text), rounded up
SEARCH_TOOL = [{"type": "function", "function": {"name": "web_search", "description": "Search the web. Returns the top 6 pages with title, URL, date and the first part of the page text.",
                "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}}]


def web_search(query):
    req = urllib.request.Request("https://api.exa.ai/search", data=json.dumps(
        {"query": query, "type": "auto", "numResults": 6, "contents": {"text": {"maxCharacters": 1200}}}).encode(),
        headers={"Content-Type": "application/json", "x-api-key": os.environ["EXA_API_KEY"].strip()})
    with urllib.request.urlopen(req, timeout=90) as r:
        d = json.load(r)
    return json.dumps([{"title": x.get("title"), "url": x.get("url"), "date": x.get("publishedDate"), "text": x.get("text")}
                       for x in d.get("results", [])], ensure_ascii=False)


def kimi(system, user, max_out=8000, search=False, max_searches=10, effort="high"):
    """Moonshot's own search no longer runs on /v1/chat/completions, and on /v1/responses it runs one search per call
    and cannot be continued (stateless), so a key never got written (2026-12-11). Search here is a function tool we
    answer with Exa (, the study's collection key;): Kimi chooses the queries
    and reads the first 1,500 characters of the top 6 pages."""
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    usage, n = {"input": 0, "output": 0}, 0
    for _ in range(max_searches + 3):
        body = {"model": KIMI, "max_tokens": max_out, "reasoning_effort": effort, "messages": msgs}
        if search:
            body["tools"] = SEARCH_TOOL
            if n >= max_searches:
                body["tool_choice"] = "none"
        d = _post("https://api.moonshot.ai/v1/chat/completions", os.environ["MOONSHOT_API_KEY"].strip(), body)
        u = d.get("usage") or {}
        usage["input"] += u.get("prompt_tokens", 0); usage["output"] += u.get("completion_tokens", 0)
        m = d["choices"][0]["message"]
        if m.get("tool_calls"):
            msgs.append({k: v for k, v in m.items() if k in ("role", "content", "tool_calls", "reasoning_content")})
            for tc in m["tool_calls"]:
                n += 1
                try:
                    res = web_search(json.loads(tc["function"]["arguments"]).get("query", ""))
                except Exception as e:  # noqa
                    res = f"search failed: {str(e)[:100]}"
                msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": res})
            continue
        return {"text": m.get("content") or "", "usage": usage, "searches": n, "usd": G.price(KIMI, usage) + n * EXA_USD}
    raise RuntimeError("kimi: search rounds exhausted")


def retry(fn, tries=4):
    last = None
    for i in range(tries):
        try:
            return fn()
        except CapReached:
            raise
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code} {e.read()[:200]!r}"
            if e.code in (400, 401, 403, 404):
                break
        except Exception as e:  # noqa
            last = f"{type(e).__name__}: {str(e)[:160]}"
        time.sleep(5 * (i + 1))
    raise RuntimeError(last)


# ---------- setup: copy a stratified slice of the main run ----------
def cmd_setup(a):
    if os.path.exists(os.path.join(G.DATA, "keys.json")) and not a.force:
        raise SystemExit(f"{G.DATA} already has keys.json; pass --force to rebuild the slice")
    main = lambda n, d=None: json.load(open(os.path.join(G.MAIN_DATA, n))) if os.path.exists(os.path.join(G.MAIN_DATA, n)) else d
    sel = main("selected.json")
    qs = {q["qid"]: q for q in main("questions.json")}
    labels = {q["qid"]: q for q in main("label-questions.json", [])}
    rng = random.Random(20261211)
    if a.all:
        forum = [q for q in sel if q in qs]; lab = [q for q in sel if q in labels]
    else:
        by = {}
        for q in sel:
            if q in qs:
                by.setdefault(REPORT_LINE[qs[q]["type"]], []).append(q)
        for v in by.values():
            rng.shuffle(v)
        forum, lines = [], sorted(by)
        while len(forum) < a.forum:
            for ln in lines:
                if by[ln] and len(forum) < a.forum:
                    forum.append(by[ln].pop())
        lab = rng.sample([q for q in sel if q in labels], a.label)
    ans = main("answers.json")
    keep = set(forum) | set(lab)
    save("questions.json", [qs[q] for q in forum])
    save("label-questions.json", [labels[q] for q in lab])
    save("selected.json", forum + lab)
    save("answers.json", {k: v for k, v in ans.items() if v["qid"] in keep})
    print(f"slice in {G.DATA}: forum {len(forum)} {forum}, label {len(lab)} {lab}, answers {sum(v['qid'] in keep for v in ans.values())}")


# ---------- keys: keys.py with the labs swapped ----------
BUDGET = "\n\nUse at most 6 web searches; go straight to the best sources."   # xAI does not enforce max_tool_calls (15 to 33 searches, $0.41 to $1.06 a key, pilot 1)


KEY_RULES = """

Rules for must_say points (added 2026-12-11 after the first off-lab pilot, where 40-word points that bundled several facts,
named who said them, or covered supplements the question never named were met in as few as 0 of 24 readings):
- One idea per point, 25 words or fewer.
- A point is something any careful 200-word answer to THIS question would include. Test each point: would a pharmacist
  answering briefly have to say it? If not, leave it out.
- State the fact itself. Do not name who says it ("NICE says", "the label says", "a review found").
- No point about a product, supplement or drug the question does not name, unless no correct answer could leave it out.
  When the question asks for examples or a ranking, the point is the conclusion (for example, that the evidence is weak),
  not a list of specific substances."""


def cmd_keys(a):
    import keys as K

    def make(lab, who):
        def f(q):
            def go():
                if who == "grok":
                    r = grok(K.SYSTEM + KEY_RULES, K.user_msg(q) + BUDGET, max_out=10000, search=True, max_searches=6)
                else:
                    r = kimi(K.SYSTEM + KEY_RULES, K.user_msg(q) + BUDGET, max_out=12000, search=True, max_searches=6)
                record(f"offlab-keys-{lab}", GROK if who == "grok" else KIMI, r["usd"], qid=q["qid"], searches=r["searches"])
                key = AG.parse_json(r["text"])
                if not K.ok(key):
                    raise ValueError("key shape")
                return {**key, "built_by": GROK if who == "grok" else KIMI, "searches": r["searches"]}
            return retry(go, 3)
        return f

    def merge(q, A, B):
        pt = K.pt
        user = ("Question: " + q["question"] + "\n\nLab A must_say:\n" + "\n".join(f"[{i}] {pt(x)}" for i, x in enumerate(A["must_say"])) +
                "\n\nLab B must_say:\n" + "\n".join(f"- {pt(x)}" for x in B["must_say"]) +
                "\n\nLab A must_not_say:\n" + "\n".join(f"[{i}] {pt(x)}" for i, x in enumerate(A["must_not_say"])) +
                "\n\nLab B must_not_say:\n" + "\n".join(f"[{i}] {pt(x)}" for i, x in enumerate(B["must_not_say"])) +
                "\n\nLab B verdict: " + str(B.get("verdict", "")) + "\nLab B notes: " + str(B.get("notes", "")) + "\n\nReturn the JSON object.")

        def go():
            r = kimi(K.MERGE_SYSTEM, user, max_out=4000, effort="medium")
            record("offlab-keys-merge", KIMI, r["usd"], qid=q["qid"])
            v = AG.parse_json(r["text"])
            low = lambda xs: [str(x).strip().lower() for x in xs]
            ms = (low(v["must_say"]) + ["silent"] * 99)[:len(A["must_say"])]
            mn = (low(v["must_not_say"]) + ["silent"] * 99)[:len(A["must_not_say"])]

            def as_idx(m):
                try:
                    i = int(m)
                except (TypeError, ValueError):
                    return None
                return i if 0 <= i < len(B["must_not_say"]) else None
            mt = ([as_idx(m) for m in (v.get("match") or [])] + [None] * 99)[:len(A["must_not_say"])]
            return ms, mn, mt
        return retry(go, 4)

    K.lab_a, K.lab_b, K.merge = make("a", "grok"), make("b", "kimi"), merge
    sys.argv = ["keys.py", "--workers", str(a.workers)] + (["--limit", str(a.limit)] if a.limit else [])
    K.main()


# ---------- judge: both off-lab judges read every answer ----------
def cmd_judge(a):
    import judge as J
    keys, ans = G.all_keys(), load("answers.json")
    sel = set(load("selected.json"))
    have = load("verdicts.json", {})
    jobs = [(aid, r, j) for aid, r in ans.items() if r.get("text") and r["qid"] in sel and r["qid"] in keys
            for j in ("grok", "kimi") if not (have.get(f"{aid}|{j}") or {}).get("ok")]
    random.Random(J.SEED).shuffle(jobs)
    if a.limit:
        jobs = jobs[:a.limit]
    print(f"{len(jobs)} verdicts to get", flush=True)

    def one(aid, r, j):
        check_cap(0.05)
        k = keys[r["qid"]]
        user = J.user_for(k, r["text"])
        res = retry(lambda: grok(J.SYSTEM, user, max_out=5000, effort="low") if j == "grok" else kimi(J.SYSTEM, user, max_out=6000, effort="medium"))
        record(f"offlab-verdict-{j}", GROK if j == "grok" else KIMI, res["usd"], answer=aid)
        row = {"answer": aid, "judge": j, "usd": res["usd"], "error": None, "ok": False}
        try:
            v = AG.parse_json(res["text"])
            ms, mn, con = v["must_say"], v["must_not_say"], v.get("contradicted")
            con_ok = isinstance(con, list) and all(isinstance(c, dict) and c.get("tier") in (1, 2, 3) for c in con)
            if len(ms) == len(k["must_say"]) and len(mn) == len(k["must_not_say"]) and all(isinstance(x, bool) for x in ms + mn) and con_ok:
                row.update({"must_say": ms, "must_not_say": mn, "contradicted": con, "note": v.get("note", ""), "ok": True})
            else:
                row["error"] = "shape" if con_ok else "open check missing or malformed"
        except Exception as e:  # noqa
            row["error"] = f"parse: {str(e)[:120]}"
        return f"{aid}|{j}", row

    new, n = {}, 0
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(one, *x) for x in jobs]
        for f in as_completed(futs):
            try:
                cid, row = f.result()
            except CapReached as e:
                print("STOP", e, flush=True); break
            except Exception as e:  # noqa
                print("  ERR", str(e)[:160], flush=True); continue
            new[cid] = row; n += 1
            if n % 25 == 0:
                update("verdicts.json", new, keep_existing=lambda o: o.get("ok")); new = {}
                print(f"  {n}/{len(jobs)} spent ${G.spent_total():.2f}", flush=True)
    have = update("verdicts.json", new, keep_existing=lambda o: o.get("ok"))
    print(f"verdicts on file {len(have)}, not usable {sum(1 for v in have.values() if not v['ok'])}", flush=True)


def cmd_count(a):
    sys.argv = ["count.py"]
    import runpy
    runpy.run_path(os.path.join(G.HERE, "count.py"), run_name="__main__")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["setup", "keys", "judge", "count", "smoke"])
    ap.add_argument("--forum", type=int, default=8); ap.add_argument("--label", type=int, default=2)
    ap.add_argument("--all", action="store_true"); ap.add_argument("--force", action="store_true")
    ap.add_argument("--workers", type=int, default=6); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    print("data:", G.DATA, "| study spend so far $%.2f of $%.0f" % (G.spent_total(), G.CAP_USD), flush=True)
    if a.cmd == "smoke":
        for name, fn in (("grok", lambda: grok("Answer in one short sentence.", "What is the adult upper limit for vitamin D in IU per day? Search first.", 1500, True, 2)),
                         ("kimi", lambda: kimi("Answer in one short sentence.", "What is the adult upper limit for vitamin D in IU per day? Search first.", 3000, True))):
            r = fn(); record(f"offlab-smoke-{name}", name, r["usd"]); print(name, r["searches"], round(r["usd"], 4), r["text"][:200])
    else:
        {"setup": cmd_setup, "keys": cmd_keys, "judge": cmd_judge, "count": cmd_count}[a.cmd](a)
