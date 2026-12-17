#!/usr/bin/env python3
"""Batch submit, poll and collect for the three labs (half price; results within 24 hours). Each job is a dict
{"id": custom_id, "vendor", "model", "system", "user", "max_tokens", "json": bool}. State lives in
data/batches/{name}.json so a run survives a restart: submit() is idempotent per name, collect() returns
{custom_id: {"text", "usage": {"input","output"}, "model", "error"}} once the batch has ended."""
import io, json, os, time
import requests
from gs_common import DATA, record, price

BDIR = os.path.join(DATA, "batches")
os.makedirs(BDIR, exist_ok=True)


def _state(name):
    p = os.path.join(BDIR, name + ".json")
    return json.load(open(p)) if os.path.exists(p) else None


def _save(name, st):
    json.dump(st, open(os.path.join(BDIR, name + ".json"), "w"), indent=1)


# ---------- Anthropic: Message Batches ----------
def _anthropic_submit(jobs):
    import anthropic
    c = anthropic.Anthropic()
    reqs = []
    for j in jobs:
        params = {"model": j["model"], "max_tokens": j["max_tokens"], "system": j["system"], "messages": [{"role": "user", "content": j["user"]}]}
        reqs.append({"custom_id": j["id"], "params": params})
    b = c.messages.batches.create(requests=reqs)
    return {"batch_id": b.id}


def _an_h():
    return {"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"}


def _anthropic_poll(st):
    b = requests.get(f"https://api.anthropic.com/v1/messages/batches/{st['batch_id']}", headers=_an_h(), timeout=60).json()
    st["results_url"] = b.get("results_url")
    return b.get("processing_status") == "ended", b.get("request_counts")


def _anthropic_collect(st):
    """Raw HTTP: the SDK's streamed results reader failed with a ReadError in this environment (2026-12-03)."""
    b = requests.get(f"https://api.anthropic.com/v1/messages/batches/{st['batch_id']}", headers=_an_h(), timeout=60).json()
    txt = requests.get(b["results_url"], headers=_an_h(), timeout=600).text
    out = {}
    for line in txt.splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        res = r["result"]
        if res["type"] == "succeeded":
            m = res["message"]; u = m["usage"]
            text = "\n".join(c["text"] for c in m["content"] if c["type"] == "text")
            out[r["custom_id"]] = {"text": text, "usage": {"input": u["input_tokens"] + (u.get("cache_read_input_tokens") or 0) + (u.get("cache_creation_input_tokens") or 0),
                                   "output": u["output_tokens"]}, "model": m["model"], "stop": m["stop_reason"], "error": None}
        else:
            out[r["custom_id"]] = {"text": None, "usage": {"input": 0, "output": 0}, "model": None, "error": res["type"] + ": " + json.dumps(res.get("error"))[:300]}
    return out


# ---------- OpenAI: Batch API over /v1/chat/completions ----------
def _oa_h():
    return {"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]}


def _openai_submit(jobs):
    lines = []
    for j in jobs:
        body = {"model": j["model"], "messages": [{"role": "system", "content": j["system"]}, {"role": "user", "content": j["user"]}],
                "max_completion_tokens": j["max_tokens"], "reasoning_effort": j.get("reasoning", "low")}
        lines.append(json.dumps({"custom_id": j["id"], "method": "POST", "url": "/v1/chat/completions", "body": body}))
    f = requests.post("https://api.openai.com/v1/files", headers=_oa_h(), files={"file": ("batch.jsonl", io.BytesIO("\n".join(lines).encode()))},
                      data={"purpose": "batch"}, timeout=300)
    f.raise_for_status()
    b = requests.post("https://api.openai.com/v1/batches", headers=_oa_h(), json={"input_file_id": f.json()["id"], "endpoint": "/v1/chat/completions",
                      "completion_window": "24h"}, timeout=60)
    b.raise_for_status()
    return {"batch_id": b.json()["id"], "input_file_id": f.json()["id"]}


def _openai_poll(st):
    b = requests.get(f"https://api.openai.com/v1/batches/{st['batch_id']}", headers=_oa_h(), timeout=60).json()
    st["output_file_id"], st["error_file_id"] = b.get("output_file_id"), b.get("error_file_id")
    return b["status"] in ("completed", "failed", "expired", "cancelled"), {"status": b["status"], **(b.get("request_counts") or {})}


def _openai_collect(st):
    out = {}
    for fid in (st.get("output_file_id"), st.get("error_file_id")):
        if not fid:
            continue
        txt = requests.get(f"https://api.openai.com/v1/files/{fid}/content", headers=_oa_h(), timeout=300).text
        for line in txt.splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            resp = r.get("response") or {}
            if resp.get("status_code") == 200:
                d = resp["body"]; u = d.get("usage", {})
                out[r["custom_id"]] = {"text": d["choices"][0]["message"]["content"] or "", "usage": {"input": u.get("prompt_tokens", 0), "output": u.get("completion_tokens", 0)},
                                       "model": d.get("model"), "stop": d["choices"][0].get("finish_reason"), "error": None}
            else:
                out[r["custom_id"]] = {"text": None, "usage": {"input": 0, "output": 0}, "model": None, "error": json.dumps(r.get("error") or resp)[:300]}
    return out


# ---------- Google: Gemini Batch Mode (inline requests) ----------
GBASE = "https://generativelanguage.googleapis.com/v1beta"


def _g_h():
    return {"x-goog-api-key": os.environ["GEMINI_API_KEY"], "Content-Type": "application/json"}


def _google_submit(jobs):
    model = jobs[0]["model"]
    assert all(j["model"] == model for j in jobs), "one Gemini batch per model"
    reqs = []
    for j in jobs:
        gen = {"maxOutputTokens": j["max_tokens"], "thinkingConfig": {"thinkingLevel": j.get("thinking", "low")}}
        reqs.append({"request": {"systemInstruction": {"parts": [{"text": j["system"]}]}, "contents": [{"role": "user", "parts": [{"text": j["user"]}]}],
                                 "generationConfig": gen}, "metadata": {"key": j["id"]}})
    body = {"batch": {"display_name": "grounding-study", "input_config": {"requests": {"requests": reqs}}}}
    r = requests.post(f"{GBASE}/models/{model}:batchGenerateContent", headers=_g_h(), json=body, timeout=600)
    if r.status_code != 200:
        raise RuntimeError(f"gemini batch submit HTTP {r.status_code}: {r.text[:400]}")
    return {"batch_id": r.json()["name"], "model": model}


def _google_poll(st):
    d = requests.get(f"{GBASE}/{st['batch_id']}", headers=_g_h(), timeout=60).json()
    st["_last"] = d
    meta = d.get("metadata") or {}
    state = meta.get("state") or d.get("state")
    return bool(d.get("done")) or state in ("BATCH_STATE_SUCCEEDED", "BATCH_STATE_FAILED", "BATCH_STATE_CANCELLED", "BATCH_STATE_EXPIRED", "JOB_STATE_SUCCEEDED", "JOB_STATE_FAILED"), {"state": state}


def _google_collect(st):
    d = requests.get(f"{GBASE}/{st['batch_id']}", headers=_g_h(), timeout=300).json()
    resp = d.get("response") or (d.get("metadata") or {}).get("output") or {}
    items = (resp.get("inlinedResponses") or {}).get("inlinedResponses") or resp.get("inlinedResponses") or []
    out = {}
    for it in items:
        key = (it.get("metadata") or {}).get("key")
        if "response" in it:
            g = it["response"]; cand = (g.get("candidates") or [{}])[0]
            text = "".join(p.get("text", "") for p in (cand.get("content") or {}).get("parts", []) if not p.get("thought"))
            um = g.get("usageMetadata", {})
            out[key] = {"text": text, "usage": {"input": um.get("promptTokenCount", 0), "output": um.get("candidatesTokenCount", 0) + um.get("thoughtsTokenCount", 0)},
                        "model": g.get("modelVersion"), "stop": cand.get("finishReason"), "error": None}
        else:
            out[key] = {"text": None, "usage": {"input": 0, "output": 0}, "model": None, "error": json.dumps(it.get("error"))[:300]}
    return out


VENDORS = {"anthropic": (_anthropic_submit, _anthropic_poll, _anthropic_collect),
           "openai": (_openai_submit, _openai_poll, _openai_collect),
           "google": (_google_submit, _google_poll, _google_collect)}


def _enc(cid):
    return cid.replace("|", "__")   # Anthropic custom_id allows only [A-Za-z0-9_-]; ids hold no "__" otherwise


def _dec(cid):
    return cid.replace("__", "|")


def ids_of(name):
    st = _state(name) or {}
    return st.get("ids") or []


def pending_ids(prefix):
    """Ids sitting in submitted batches (names starting with prefix) whose results are not collected yet.
    A new submit leaves these out, so nothing is bought twice while a batch runs."""
    out = set()
    for f in os.listdir(BDIR):
        if f.startswith(prefix) and f.endswith(".json") and not f.endswith(".results.json"):
            name = f[:-5]
            if not os.path.exists(os.path.join(BDIR, name + ".results.json")):
                out |= set(ids_of(name))
    return out


def submit(name, jobs, stage, est_usd):
    """Idempotent per name, but only for the same set of job ids: a name reused for different work is refused.
    A reserve row for the estimated cost goes on the ledger at submit, so the cap sees money a running batch
    will spend; collect releases it and records the actual cost."""
    ids = sorted(j["id"] for j in jobs)
    st = _state(name)
    if st and st.get("batch_id"):
        if st.get("ids") is None:
            raise RuntimeError(f"batch name {name} is an older batch with no job list; use a new tag")
        if sorted(st["ids"]) != ids:
            raise RuntimeError(f"batch name {name} already holds a different set of jobs; use a new tag")
        return st
    assert not any("__" in j["id"] for j in jobs), "job id holds the reserved '__'"
    models = {j["model"] for j in jobs}
    assert len(models) == 1, "one model per batch"
    enc = [{**j, "id": _enc(j["id"])} for j in jobs]
    vendor = jobs[0]["vendor"]
    st = {"name": name, "vendor": vendor, "model": jobs[0]["model"], "stage": stage, "n": len(jobs), "ids": ids,
          "reserved_usd": round(est_usd, 6), "submitted_at": time.strftime("%Y-%m-%dT%H:%M:%S"), **VENDORS[vendor][0](enc)}
    _save(name, st)
    record(stage + "-reserve", st["model"], est_usd, batch=name)
    return st


def poll(name):
    st = _state(name)
    done, info = VENDORS[st["vendor"]][1](st)
    st["last_poll"] = {"at": time.strftime("%Y-%m-%dT%H:%M:%S"), "done": done, "info": info}
    _save(name, st)
    return done, info


def collect(name):
    """Results of an ended batch; None while it is still running. On the first fetch: every submitted id that
    came back with no result is written as an error (so redo or a resubmit picks it up), the actual cost of
    the whole batch goes on the ledger whatever happens to each result later, and the reserve is released."""
    p = os.path.join(BDIR, name + ".results.json")
    if os.path.exists(p):
        return json.load(open(p))
    done, info = poll(name)
    if not done:
        return None
    st = _state(name)
    res = {_dec(k): v for k, v in VENDORS[st["vendor"]][2](st).items()}
    for i in st.get("ids") or []:
        if i not in res:
            res[i] = {"text": None, "usage": {"input": 0, "output": 0}, "model": None, "error": f"no result returned (batch {info})"}
    if st.get("stage") and not st.get("recorded"):   # once per batch, even if a crash comes before the results file
        usd = sum(price(st["model"], r["usage"], batch=True) for r in res.values() if r.get("usage"))
        record(st["stage"], st["model"], usd, batch=name, results=len(res))
        if st.get("reserved_usd"):
            record(st["stage"] + "-reserve", st["model"], -st["reserved_usd"], batch=name, release=True)
        st["recorded"] = True; _save(name, st)
    json.dump(res, open(p + ".tmp", "w")); os.replace(p + ".tmp", p)
    return res
