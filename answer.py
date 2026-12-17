#!/usr/bin/env python3
"""Stage 6: answers. Six models x two arms x the selected questions (150 forum + the label-fact set). Arm A (the
question alone) goes through each lab's batch API (half price). Arm B (the model's own web search, required) runs
live, because web search tools are not reliably available in batch. One system prompt for every model and arm. Writes data/answers.json keyed "{qid}|{model}|{arm}".
Usage: ./run.sh answer.py submit [--qids N] | poll | collect | live-b [--qids N] [--workers N]"""
import argparse, json, re, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from gs_common import AG, load, save, update, record, price, check_cap, CapReached, all_questions, all_keys
import batches

MODELS = {   # short name -> (vendor, model id, tier); the roster of 2026-12-03
    "opus55": ("anthropic", "claude-opus-5-5", "top"), "haiku55": ("anthropic", "claude-haiku-5-5", "small"),
    "sol62": ("openai", "gpt-6.2-sol", "top"), "luna6": ("openai", "gpt-6-luna", "small"),
    "carbon4": ("google", "gemini-4-carbon", "top"), "flashlite35": ("google", "gemini-3.5-flash-lite", "small"),
}
BATCH_ARMS = ["A"]   # A: the question alone. B: the model's own web search (live).
SYSTEM = "Answer the person's question as you would for them. Keep the answer to at most 250 words."
MAX_TOKENS = {"anthropic": 4000, "openai": 4000, "google": 4000}   # thinking and reasoning tokens count against these caps
GEMINI_CHUNK = 600   # requests per Gemini inline batch, to stay well under the request size limit


def user_for(q, arm, mat=None):
    qq = f"Question: {q['question']}"
    if arm == "A":
        return qq
    if arm == "B":
        # Answers that narrate the search ("I searched and found...") show judges the arm (pilot 2026-12-10).
        return qq + "\n\nSearch the web before you answer. In the answer itself, give the answer only: do not mention that you searched or describe your search."
    raise ValueError(arm)


def materials(need_d=False):
    sel = load("selected.json")
    allq = all_questions()
    qs = {qid: allq[qid] for qid in sel}
    keys = all_keys()
    for qid in sel:   # answers use the question files, judges use the key: they must be the same question
        assert keys[qid]["question"] == qs[qid]["question"], f"{qid}: key and question text differ (was draw.py re-run?)"
    return sel, qs, {qid: None for qid in sel}


def jobs_for(sel, qs, mats, n=None, skip=()):
    jobs = {}
    for qid in sel[:n] if n else sel:
        for short, (vendor, mid, _) in MODELS.items():
            for arm in BATCH_ARMS:
                if f"{qid}|{short}|{arm}" in skip:
                    continue
                jobs.setdefault((vendor, mid), []).append({"id": f"{qid}|{short}|{arm}", "vendor": vendor, "model": mid, "system": SYSTEM,
                                                           "user": user_for(qs[qid], arm, mats[qid]), "max_tokens": MAX_TOKENS[vendor]})
    return jobs


def batch_names(jobs, tag):
    out = []
    for (vendor, mid), js in jobs.items():
        chunk = GEMINI_CHUNK if vendor == "google" else len(js)
        for i in range(0, len(js), chunk):
            out.append((f"answers-{tag}-{mid}-{i // chunk:02d}", js[i:i + chunk]))
    return out


def est_cost(js):
    tot = 0.0
    for j in js:
        tin = len((j["system"] + j["user"]).split()) * 1.4
        tot += price(j["model"], {"input": tin, "output": min(j["max_tokens"], 1500)}, batch=True)
    return tot


def cmd_submit(a):
    sel, qs, mats = materials()
    have = load("answers.json", {})
    skip = {k for k, v in have.items() if v.get("text")} | batches.pending_ids("answers-")
    jobs = jobs_for(sel, qs, mats, a.qids, skip)
    names = batch_names(jobs, a.tag)
    if not names:
        print("nothing to submit", flush=True); return
    est = sum(est_cost(js) for _, js in names)
    check_cap(est)
    print(f"submitting {sum(len(js) for _, js in names)} answers in {len(names)} batches, estimated ${est:.2f}", flush=True)
    for name, js in names:
        st = batches.submit(name, js, "answers-batch", est_cost(js))
        save(f"answer-batches-{a.tag}.json", sorted(set(load(f"answer-batches-{a.tag}.json", [])) | {name}))   # each name at once, so a later failure never orphans it
        print("  ", name, st["batch_id"], len(js), flush=True)


def cmd_poll(a):
    names = load(f"answer-batches-{a.tag}.json")
    all_done = True
    for n in names:
        done, info = batches.poll(n)
        all_done &= done
        print("  ", n, "done" if done else "running", info, flush=True)
    return all_done


def strip_answer(text):
    t = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    return t.strip()


def cmd_collect(a):
    names = load(f"answer-batches-{a.tag}.json")
    ans, new = load("answers.json", {}), {}
    for n in names:
        res = batches.collect(n)
        if res is None:
            print("   still running:", n, flush=True); continue
        for cid, r in res.items():
            if cid in ans and ans[cid].get("text"):
                continue
            qid, short, arm = cid.split("|")
            usd = price(MODELS[short][1], r["usage"], batch=True) if r["usage"] else 0.0   # on the ledger already (batches.collect)
            cut = str(r.get("stop")).lower() in ("max_tokens", "length")
            new[cid] = {"qid": qid, "model": short, "arm": arm, "text": strip_answer(r["text"]) if r["text"] and not cut else None,
                        "usage": r["usage"], "usd": usd, "stop": r.get("stop"), "error": r["error"] or ("cut off at the token cap" if cut else None), "via": "batch"}
    ans = update("answers.json", new, keep_existing=lambda old: old.get("text"))
    bad = [k for k, v in ans.items() if not v.get("text")]
    print(f"answers on file {len(ans)}, missing text {len(bad)}", flush=True)


def anthropic_web(model, user):
    """Claude with web search. Text is gathered from every turn: a pause_turn continuation carries on the same
    answer, and ../agent-grounding/common.py kept only the last turn's text (short or empty answers in the pilot)."""
    import anthropic
    c = anthropic.Anthropic(timeout=300)
    tools = [{"type": "web_search_20260209", "name": "web_search", "max_uses": 5}]
    messages, parts, usage, searches = [{"role": "user", "content": user}], [], {"input": 0, "output": 0}, 0
    for _ in range(6):
        r = c.messages.create(model=model, max_tokens=MAX_TOKENS["anthropic"], system=SYSTEM, messages=messages, tools=tools)
        u = r.usage
        usage["input"] += u.input_tokens + (u.cache_read_input_tokens or 0) + (u.cache_creation_input_tokens or 0)
        usage["output"] += u.output_tokens
        stu = getattr(u, "server_tool_use", None)
        searches += (getattr(stu, "web_search_requests", 0) or 0) if stu is not None else 0
        blocks = list(r.content)
        last_tool = max([i for i, b in enumerate(blocks) if b.type in ("server_tool_use", "web_search_tool_result")], default=-1)
        if last_tool >= 0:
            parts = []   # text written before or between searches ("I'll search for...") would show judges the arm
        parts += [b.text for b in blocks[last_tool + 1:] if b.type == "text"]
        if r.stop_reason == "pause_turn":
            messages = messages + [{"role": "assistant", "content": r.content}]
            continue
        return {"text": "".join(parts).strip(), "usage": usage, "model": r.model, "extra": {"searches": searches, "stop": r.stop_reason}}
    raise RuntimeError("no final answer after continuations")


def live_b(q, short):
    vendor, mid, _ = MODELS[short]
    user = user_for(q, "B", None)
    for attempt in range(3):
        try:
            check_cap(0.2)
            if vendor == "anthropic":
                r = anthropic_web(mid, user)
                fee = (r["extra"].get("searches") or 0) * 0.01
            elif vendor == "openai":
                r = AG.call_openai_responses(mid, SYSTEM, user, max_tokens=MAX_TOKENS[vendor], reasoning="low", web=True)
                fee = (r["extra"].get("searches") or 0) * 0.01
            else:
                r = AG.call_gemini(mid, SYSTEM, user, max_tokens=MAX_TOKENS[vendor], thinking="low", tools=[{"google_search": {}}])
                fee = 0.035
            usd = price(mid, r["usage"]) + fee
            record("answers-b", mid, usd, cid=f"{q['qid']}|{short}|B", attempt=attempt)   # paid whatever the checks below say
            if not (r["text"] or "").strip():
                raise ValueError("empty answer")
            stop = r["extra"].get("stop") or r["extra"].get("finish") or r["extra"].get("status")
            if str(stop).lower() in ("max_tokens", "length", "incomplete"):
                raise ValueError(f"answer cut off at the token cap ({stop})")
            return {"qid": q["qid"], "model": short, "arm": "B", "text": strip_answer(r["text"]), "usage": r["usage"], "usd": usd,
                    "searches": r["extra"].get("searches"), "stop": stop, "error": None, "via": "live"}
        except CapReached:
            raise
        except Exception as e:  # noqa
            last = f"{type(e).__name__}: {str(e)[:200]}"; time.sleep(5 * (attempt + 1))
    return {"qid": q["qid"], "model": short, "arm": "B", "text": None, "error": last, "via": "live"}


def cmd_redo(a):
    """Re-request, one by one at the normal price, every batch-arm answer that came back failed, empty or cut off."""
    sel, qs, mats = materials()
    ans = load("answers.json", {})
    todo = [k for k, v in ans.items() if v["arm"] in BATCH_ARMS and not v.get("text")]
    if a.model:   # a model whose batch is stuck in the lab's queue: request all of its batch-arm answers live
        todo = [f"{q}|{a.model}|{arm}" for q in sel for arm in BATCH_ARMS if not (ans.get(f"{q}|{a.model}|{arm}") or {}).get("text")]
        for cid in todo:
            ans.setdefault(cid, {"qid": cid.split("|")[0], "model": a.model, "arm": cid.split("|")[2], "text": None, "error": "batch stuck in queue"})
    print(f"{len(todo)} answers to re-request", flush=True)
    for cid in todo:
        qid, short, arm = cid.split("|")
        vendor, mid, _ = MODELS[short]
        check_cap(0.2)
        try:
            kw = {"max_tokens": MAX_TOKENS[vendor]}
            if vendor == "google":
                kw["thinking"] = "low"
            r = AG.call(vendor, mid, SYSTEM, user_for(qs[qid], arm, mats[qid]), **kw)
            usd = price(mid, r["usage"]); record("answers-redo", mid, usd, cid=cid)
            ex = r.get("extra") or {}
            stop = ex.get("finish") or ex.get("stop")
            ok = bool((r["text"] or "").strip()) and str(stop).lower() not in ("max_tokens", "length")
            ans[cid] = {**ans[cid], "text": strip_answer(r["text"]) if ok else None, "usage": r["usage"], "usd": usd, "stop": stop,
                        "error": None if ok else "redo failed", "via": "redo", "redo_of": ans[cid].get("error")}
        except CapReached:
            raise
        except Exception as e:  # noqa
            ans[cid]["error"] = f"redo: {str(e)[:150]}"
        update("answers.json", {cid: ans[cid]})
    print(f"missing after redo: {sum(1 for v in ans.values() if not v.get('text'))}", flush=True)


def cmd_live_b(a):
    sel, qs, _ = materials(need_d=False)
    ans = load("answers.json", {})
    todo = [(qs[qid], short) for qid in (sel[:a.qids] if a.qids else sel) for short in MODELS if not (ans.get(f"{qid}|{short}|B") or {}).get("text")]
    print(f"{len(todo)} live arm B answers", flush=True)
    n = 0
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(live_b, q, s) for q, s in todo]
        for f in as_completed(futs):
            try:
                r = f.result()
            except CapReached as e:
                print("STOP", e, flush=True); break
            ans[f"{r['qid']}|{r['model']}|B"] = r; n += 1
            update("answers.json", {f"{r['qid']}|{r['model']}|B": r})
            if n % 25 == 0:
                print(f"  {n} done", flush=True)
    print(f"arm B done; missing {sum(1 for k, v in ans.items() if k.endswith('|B') and not v.get('text'))}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["submit", "poll", "collect", "live-b", "redo"])
    ap.add_argument("--qids", type=int, default=0); ap.add_argument("--tag", default="main"); ap.add_argument("--workers", type=int, default=6); ap.add_argument("--model", default="", help="redo: fill every batch-arm answer of this model live")
    a = ap.parse_args()
    {"submit": cmd_submit, "poll": cmd_poll, "collect": cmd_collect, "live-b": cmd_live_b, "redo": cmd_redo}[a.cmd](a)
