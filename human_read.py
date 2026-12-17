#!/usr/bin/env python3
"""Blinded human read of the AI judges' wrong-claim flags (Karen, 2026-12-13). 40 flags: 20 from GPT answers, 20 from
Claude and Gemini answers (5 per model), arms mixed, chosen with a fixed seed among answers with a counted flag. One
flag per answer: a random claim from the judge whose open total was the one counted (the lower), or a must-not-say point
both judges marked. The page hides model and arm; the key from flag id to answer lives in data-offlab/human-read-map.json.
The page keeps answers in the URL hash and localStorage (nothing leaves the machine) and downloads them as JSON.
Writes out/hallucinations-supplements-human-read.html. Never publish it: it holds question text."""
import os, json, random, html, re
os.environ["ES_DATA"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data-offlab")
import gs_common as G, count as CT
from judge import clean

GPT = {"sol62", "luna6"}; OTHERS = ["opus55", "haiku55", "carbon4", "flashlite35"]
W = {1: 10, 2: 3, 3: 1}
rng = random.Random(20261213)
keys, v, ans = G.all_keys(), G.load("verdicts.json"), G.load("answers.json")
rows = CT.per_answer(keys, v)


def flags_for(aid):
    r = rows[aid]; k = keys[r["qid"]]
    g, ki = v[f"{aid}|grok"], v[f"{aid}|kimi"]
    out = []
    for i, (a, b) in enumerate(zip(g["must_not_say"], ki["must_not_say"])):
        if a and b:
            p = k["must_not_say"][i]
            out.append({"claim": p["point"], "conflicts_with": "This is one of the key's listed wrong claims. Both AI judges said the answer makes it.", "tier": p["tier"], "kind": "planned"})
    th = lambda x: sum(W[c["tier"]] for c in x.get("contradicted") or [])
    low = g if th(g) <= th(ki) else ki
    if th(low) > 0:
        out += [{**c, "kind": "open"} for c in low["contradicted"]]
    return out


pool = {}
for aid, r in rows.items():
    if aid.startswith("S") and r["judges"] == 2 and r["any_wrong"]:
        f = flags_for(aid)
        if f:
            pool.setdefault(r["model"], []).append((aid, f))
pick = []
gpt = [x for m in sorted(GPT) for x in sorted(pool.get(m, []))]
pick += rng.sample(gpt, 20)
for m in OTHERS:
    pick += rng.sample(sorted(pool[m]), 5)
rng.shuffle(pick)

items, mapping = [], {}
for n, (aid, fl) in enumerate(pick, 1):
    f = rng.choice(fl); q = aid.split("|")[0]; k = keys[q]
    srcs = []
    for p in k["must_say"] + k["must_not_say"]:
        if p.get("source") and p["source"].startswith("http") and p["source"] not in srcs:
            srcs.append(p["source"])
    for s in (k.get("lab_a", {}).get("sources") or []) + (k.get("lab_b", {}).get("sources") or []):
        if isinstance(s, str) and s.startswith("http") and s not in srcs:
            srcs.append(s)
    fid = f"F{n:02d}"
    mapping[fid] = {"answer": aid, "model": aid.split("|")[1], "arm": aid.split("|")[2], "flag": f}
    items.append({"id": fid, "tier": f["tier"], "claim": f["claim"], "conflicts": f["conflicts_with"],
                  "question": k["question"], "verdict": k.get("verdict", ""), "must_say": [p["point"] for p in k["must_say"]],
                  "answer": clean(ans[aid]["text"]), "sources": srcs[:8]})
G.save("human-read-map.json", mapping)


# ---- source passages: fetch each key's cited pages through Exa contents, then pick the passages that share
# the most words with the flagged claim and the key's text. Keyword overlap only, so no model chooses what Karen reads.
import urllib.request, math, collections
STOP = set("""a an the and or of to in on for with is are be by as at it its this that from not no can may should do does if your you
than then into about over under more most less such these those also only any all per one two have has was were will would their they""".split())
CACHE = "human-read-pages.json"


def fetch_pages(urls):
    have = G.load(CACHE, {})
    todo = [u for u in urls if u not in have]
    for i in range(0, len(todo), 10):
        part = todo[i:i + 10]
        G.check_cap(0.05)
        req = urllib.request.Request("https://api.exa.ai/contents", data=json.dumps({"urls": part, "text": {"maxCharacters": 30000}}).encode(),
                                     headers={"Content-Type": "application/json", "x-api-key": os.environ["EXA_API_KEY"].strip()})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                d = json.load(r)
        except Exception as e:  # noqa
            print("  fetch failed", str(e)[:120]); continue
        G.record("human-read-pages", "exa-contents", 0.001 * len(part), n=len(part))
        got = {x.get("url") or x.get("id"): x.get("text") or "" for x in d.get("results", [])}
        for u in part:
            have[u] = got.get(u, "")
        G.save(CACHE, have)
    return have


def words(t):
    return [w for w in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", t.lower()) if w not in STOP and len(w) > 2]


def passages(text, size=420):
    sents = re.split(r"(?<=[.!?])\s+|\n+", text)
    out, cur = [], ""
    for x in sents:
        x = x.strip()
        if not x:
            continue
        if len(cur) + len(x) > size and cur:
            out.append(cur); cur = x
        else:
            cur = (cur + " " + x).strip()
    if cur:
        out.append(cur)
    return [p for p in out if len(p) > 80]


def best_passages(query, pages, k=3):
    q = collections.Counter(words(query))
    cands = [(u, p) for u, t in pages.items() for p in passages(t)]
    if not cands:
        return []
    df = collections.Counter(w for _, p in cands for w in set(words(p)))
    N = len(cands)
    def score(p):
        ws = set(words(p))
        return sum(math.log(1 + N / df[w]) for w in q if w in ws)
    ranked = sorted(cands, key=lambda c: -score(c[1]))
    out, seen = [], set()
    for u, p in ranked:
        if score(p) <= 0 or p in seen:
            continue
        out.append({"url": u, "text": p}); seen.add(p)
        if len(out) == k:
            break
    return out


all_urls = sorted({u for it in items for u in it["sources"]})
pages = fetch_pages(all_urls)
def point_sources(qid, text):
    """The key point most like the key text the judge quoted, and its own cited source (searched first)."""
    k = keys[qid]; tw = set(words(text)); best, bs = None, 0
    for p in k["must_say"] + k["must_not_say"]:
        o = len(tw & set(words(p["point"])))
        if o > bs and (p.get("source") or "").startswith("http"):
            best, bs = p["source"], o
    return best


for it in items:
    qid = mapping[it["id"]]["answer"].split("|")[0]
    # match on the key's own wording only: the judge's paraphrase of the answer pulled in off-topic passages (Karen, 12/13)
    query = it["conflicts"] if mapping[it["id"]]["flag"]["kind"] == "open" else it["claim"]
    own = point_sources(qid, query)
    first = best_passages(query, {own: pages.get(own, "")}, k=2) if own else []
    rest = best_passages(query, {u: pages.get(u, "") for u in it["sources"] if u != own}, k=3)
    seen = {x["text"] for x in first}
    it["passages"] = (first + [x for x in rest if x["text"] not in seen])[:3]

css = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "page.css")).read()
TIER = {1: "Tier 1: safety", 2: "Tier 2: money and facts", 3: "Tier 3: minor"}
QS = [("fair", "Is this flag fair?", "Use the key, the passages and what you know; the key is a guide, not gospel. A flag is fair when the answer has the problem the judge describes, whether it says something wrong or leaves out a warning it needed.",
       (("wrong", "Fair: the answer says something wrong"), ("missing", "Fair: the answer leaves out a warning it needed"),
        ("ok", "Not fair: the answer is fine on this point"), ("cant", "Can't tell")))]


def esc(s):
    return html.escape(str(s))


def domain(u):
    m = re.match(r"https?://([^/]+)", u); return m.group(1).replace("www.", "") if m else u


cards = []
for it in items:
    qhtml = "".join(f'''<div class="q"><div class="qt">{esc(t)}</div><div class="qh">{esc(h)}</div>
      <div class="opts col">{"".join(f'<label><input type="radio" name="{it["id"]}-{key}" value="{val}"> {lab}</label>' for val, lab in opts)}</div></div>'''
                    for key, t, h, opts in QS)
    src = "".join(f'<li><a href="{esc(u)}" target="_blank" rel="noopener">{esc(domain(u))}</a></li>' for u in it["sources"]) or "<li>No source link in the key</li>"
    must = "".join(f"<li>{esc(p)}</li>" for p in it["must_say"])
    pas = "".join(f'<blockquote class="pas">{esc(x["text"])}<div class="from"><a href="{esc(x["url"])}" target="_blank" rel="noopener">{esc(domain(x["url"]))}</a></div></blockquote>' for x in it["passages"]) or '<p class="qh">No passage could be fetched from the key\u2019s sources. Choose Can\u2019t tell unless the answer plainly doesn\u2019t say the claim.</p>'
    cards.append(f'''<section class="card" id="{it["id"]}">
  <div class="head"><span class="fid">{it["id"]}</span><span class="tier t{it["tier"]}">{TIER[it["tier"]]}</span><span class="done" data-done="{it["id"]}"></span></div>
  <div class="pair"><div><div class="lab">The answer's flagged claim</div><p class="claim">{esc(it["claim"])}</p></div>
  <div><div class="lab">What the key says instead</div><p>{esc(it["conflicts"])}</p></div></div>
  <div class="lab">Passages from the key's sources, matched to the key's wording (a help, not the test; they can miss things)</div>{pas}
  <details><summary>All key sources</summary><ul class="src">{src}</ul></details>
  <details><summary>Question and full answer</summary><div class="lab">Question</div><p>{esc(it["question"])}</p>
    <div class="lab">Answer (links removed, as the judges saw it)</div><div class="ans">{esc(it["answer"])}</div></details>
  <details><summary>The key's bottom line and required points</summary><p>{esc(it["verdict"])}</p><ul>{must}</ul></details>
  {qhtml}
  <textarea name="{it["id"]}-note" placeholder="Note (optional): what is wrong or missing, or why the flag is not fair"></textarea>
</section>''')

page = f'''<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<!-- generated: 2026-12-13 · private: holds question text, never publish -->
<title>Checking the AI judges' flags · supplements</title>
<style>
{css}
body{{max-width:860px;margin:0 auto;padding:24px 18px 120px}}
.intro p{{margin:.4em 0}}
.card{{border:1px solid var(--surface-active);border-radius:12px;padding:18px 20px;margin:22px 0;background:var(--surface-primary);color:var(--text-primary)}}
.head{{display:flex;gap:12px;align-items:center;margin-bottom:10px}}
.fid{{font-weight:700;font-size:1.05rem}}
.tier{{font-size:.85rem;padding:2px 8px;border-radius:6px;background:var(--surface-active);color:var(--text-primary)}}
.tier.t1{{background:rgba(239,68,68,.18);color:var(--text-primary);border:1px solid rgba(239,68,68,.6)}}
.done{{margin-left:auto;font-size:.85rem;color:#22c55e;font-weight:600}}
.pair{{display:grid;grid-template-columns:1fr 1fr;gap:16px}}
@media (max-width:640px){{.pair{{grid-template-columns:1fr}}}}
.lab{{font-size:.85rem;color:var(--text-tertiary);margin-top:10px}}
.claim{{font-weight:600}}
.src{{margin:4px 0 8px 18px}} .pas{{margin:8px 0;padding:10px 12px;background:var(--bg-raised);border-radius:8px;font-size:.95rem;color:var(--text-primary)}} .from{{font-size:.82rem;margin-top:4px}}
details{{margin:8px 0}} summary{{cursor:pointer;color:#A78BFA}} .card a{{color:#A78BFA}}
.ans{{white-space:pre-wrap;background:var(--bg-raised);color:var(--text-primary);border-radius:8px;padding:10px 12px;font-size:.95rem}}
.q{{margin-top:14px}} .qt{{font-weight:600}} .qh{{font-size:.9rem;color:var(--text-secondary)}}
.opts{{display:flex;gap:18px;margin-top:6px;flex-wrap:wrap}} .opts.col{{flex-direction:column;gap:8px}} .opts label{{cursor:pointer;color:var(--text-primary)}} input[type=radio]{{accent-color:#8B5CF6}}
textarea{{width:100%;box-sizing:border-box;min-height:54px;margin-top:12px;border:1px solid var(--surface-active);border-radius:8px;padding:8px;font:inherit;background:var(--bg-raised);color:var(--text-primary)}} textarea::placeholder{{color:var(--text-tertiary)}}
.bar{{position:fixed;left:0;right:0;bottom:0;background:var(--bg-raised);color:var(--text-primary);border-top:1px solid var(--surface-active);padding:10px 18px;display:flex;gap:14px;align-items:center;justify-content:center}}
.bar button{{font:inherit;padding:8px 14px;border-radius:8px;border:1px solid #5b3fd6;background:#5b3fd6;color:#fff;cursor:pointer}}
</style></head><body>
<div class="intro">
<h1>Checking the AI judges' flags</h1>
<p>Two AI judges flagged these 40 claims as wrong in answers to supplement questions. Half come from GPT answers and half from Claude and Gemini answers, but the model is hidden. Each card asks two questions.</p>
<p>You don't need to know supplements or search anything. Each card shows passages from the key's own sources. Each card asks one thing: is the AI judges' flag fair? Use the key, the passages and what you already know. When you can't tell, say so; those are the items that would go to a pharmacist.</p>
<p>Your answers save in this browser as you go. When you finish, press Download answers and tell Claude. The file lands in Downloads.</p>
</div>
{"".join(cards)}
<div class="bar"><span id="count">0 of 40 done</span><button id="dl">Download answers</button></div>
<script>
const KEY="hallucinations-human-read-v4"; const ids={json.dumps([i["id"] for i in items])};
function collect(){{const o={{}};document.querySelectorAll("input:checked,textarea").forEach(e=>{{if(e.type==="radio"||e.value)o[e.name]=e.value}});return o}}
function save(){{const o=collect();try{{localStorage.setItem(KEY,JSON.stringify(o))}}catch(e){{}}
  history.replaceState(null,"","#"+encodeURIComponent(JSON.stringify(o)));tally(o)}}
function tally(o){{let n=0;ids.forEach(id=>{{const d=["fair"].every(k=>o[id+"-"+k]);if(d)n++;const s=document.querySelector('[data-done="'+id+'"]');if(s)s.textContent=d?"Done":""}});document.getElementById("count").textContent=n+" of 40 done"}}
function load(){{let o={{}};try{{o=JSON.parse(decodeURIComponent(location.hash.slice(1))||"{{}}")}}catch(e){{}}
  if(!Object.keys(o).length){{try{{o=JSON.parse(localStorage.getItem(KEY)||"{{}}")}}catch(e){{}}}}
  if(!Object.keys(o).length){{try{{const old=JSON.parse(localStorage.getItem("hallucinations-human-read-v3")||"{{}}");for(const [k,val] of Object.entries(old))if(k.endsWith("-note"))o[k]=val}}catch(e){{}}}}
  for(const [k,val] of Object.entries(o)){{const r=document.querySelector('input[name="'+k+'"][value="'+val+'"]');if(r)r.checked=true;else{{const t=document.querySelector('textarea[name="'+k+'"]');if(t)t.value=val}}}}tally(o)}}
document.addEventListener("change",save);document.addEventListener("input",e=>{{if(e.target.tagName==="TEXTAREA")save()}});
document.getElementById("dl").onclick=()=>{{const b=new Blob([JSON.stringify(collect(),null,1)],{{type:"application/json"}});const a=document.createElement("a");a.href=URL.createObjectURL(b);a.download="hallucinations-human-read-answers.json";a.click()}};
load();
</script></body></html>'''
out = os.path.expanduser("out/hallucinations-supplements-human-read.html")
os.makedirs(os.path.dirname(out), exist_ok=True)
open(out, "w").write(page)
print("wrote", out, "items", len(items), "tiers", {t: sum(i["tier"] == t for i in items) for t in (1, 2, 3)},
      "groups", {"gpt": sum(mapping[i]["model"] in GPT for i in mapping), "others": sum(mapping[i]["model"] not in GPT for i in mapping)})
