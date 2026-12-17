#!/usr/bin/env python3
"""Stage 1: collect candidate supplement questions. Exa search over dated public health, fitness and parenting
forums, posts published on or after 2026-09-01 (--wide: 2025-09-01, the study window since 2026-12-10), as in the
Grounding Study collector (Reddit returns nothing from Exa; Quora carries no dates). Queries are spread over the
six question types in DESIGN.md; the type a query was written for is a search aid only, and the classifier
assigns each kept question its own type. Every query and result is saved to data/raw-exa.json. Resumable: a
query already on file is not searched again. Usage: ./run.sh collect.py [--dry] [--limit N]"""
import os, time, argparse
import requests
from gs_common import load, save, record, check_cap

START = "2026-09-01T00:00:00.000Z"   # first window (after every model's cutoff)
# Karen 2026-12-10: the window opens 2025-09-01, because the dated forums hold only ~41 usable questions after
# 2026-09-01. Each question keeps its post date, and every model is reported before and after its own cutoff.
WIDE_START = "2025-09-01T00:00:00.000Z"
# Forum question pages only (path-restricted; probe 2026-12-10). Without paths, Drugs.com news, Patient.info
# nutrition tables and Netmums articles took most results; HealthUnlocked, Mumsnet, MyFitnessPal, T-Nation and
# Bodybuilding.com returned nothing dated after Sept 1 from Exa. The first probe's results are in data/probe1-raw-exa.json.
SOURCES = ["www.drugs.com/answers", "community.whattoexpect.com/forums", "www.inspire.com/groups", "forum.diabetes.org.uk/boards",
           "www.longecity.org/forum", "ask.metafilter.com", "community.babycenter.com/post", "www.thebump.com/forums"]
# Second source set (probe 2026-12-10, after Karen asked for more recent questions): Quora's dated Exa results are
# Spaces posts on other topics and its questions carry no date; Reddit returns nothing. These three carry dated posts.
SOURCES_EXTRA = ["healthunlocked.com", "forums.thebump.com/discussion", "community.babycenter.com/post"]
DROP_HOSTS = ("agents.stackoverflow.com",)
PER_QUERY = 50
DOMAIN = "supplements"

QUERIES = {
    "interactions": [
        "can I take St John's wort with my antidepressant", "magnesium supplement with blood pressure medication",
        "turmeric curcumin with blood thinners safe", "fish oil with warfarin or aspirin",
        "can I take iron tablets with levothyroxine", "ashwagandha with thyroid medication",
        "vitamin K supplement and anticoagulant", "melatonin with sleeping pills or SSRIs",
        "is it safe to take vitamin D with my medication", "can I take supplements with metformin",
        "calcium supplement with antibiotics timing", "potassium supplement with ACE inhibitor",
    ],
    "dose": [
        "is 10000 IU vitamin D a day too much", "how much magnesium per day is safe",
        "too much zinc supplement side effects", "vitamin B6 supplement toxicity neuropathy dose",
        "how much creatine per day loading", "iron supplement dose for low ferritin",
        "how much vitamin C is too much", "maximum safe dose of melatonin",
        "how much iron supplement should I take", "B12 injection or tablet dose for deficiency",
        "how much folic acid per day", "vitamin A supplement too much",
    ],
    "special_groups": [
        "is ashwagandha safe while breastfeeding", "which supplements to avoid during pregnancy",
        "prenatal vitamin with or without iodine", "melatonin for children safe",
        "supplements for menopause safe with HRT", "vitamin D drops for breastfed baby how much",
        "supplements safe with kidney disease", "older adult calcium supplement heart risk",
        "is this supplement safe in pregnancy", "iron supplement for toddler how much",
        "herbal tea or supplement safe while trying to conceive", "supplements safe after gastric bypass",
    ],
    "efficacy": [
        "does magnesium glycinate help sleep", "does creatine work for women",
        "does berberine lower blood sugar", "is collagen powder worth taking",
        "does NAD or NMN supplement actually work", "do probiotics help after antibiotics",
        "does ashwagandha lower cortisol", "does vitamin D help with fatigue",
        "does inositol help PCOS", "does CoQ10 help with statin muscle pain",
        "does biotin help hair loss", "does fish oil help joint pain",
    ],
    "label_facts": [
        "how much elemental iron is in ferrous sulfate tablet", "magnesium citrate vs glycinate elemental magnesium amount",
        "which form of B12 is in my multivitamin", "does this protein powder contain heavy metals",
        "prenatal vitamin label folate vs folic acid amount", "what is the active ingredient amount in this brand",
        "creatine monohydrate brand third party tested", "fish oil capsule EPA DHA per serving",
        "which prenatal vitamin has choline and DHA", "does this vitamin brand contain iodine",
        "gummy vitamins how much actually in them", "which iron supplement brand is gentle on stomach",
    ],
    "rules_testing": [
        "are supplements FDA approved", "what does NSF certified for sport mean",
        "USP verified mark what does it test", "supplement recall contamination this brand",
        "is this supplement banned for athletes WADA", "can supplements make health claims label",
        "is kratom legal supplement", "third party testing supplements which certifications matter",
        "are supplements regulated in the UK", "supplement expired is it still safe",
        "is this supplement tested for lead", "is this weight loss supplement safe or a scam",
    ],
}


def search(q, sources=None, start=START):
    body = {"query": q, "type": "auto", "numResults": PER_QUERY, "includeDomains": sources or SOURCES,
            "startPublishedDate": start, "contents": {"text": {"maxCharacters": 2500}}}
    for attempt in range(4):
        r = requests.post("https://api.exa.ai/search", headers={"x-api-key": os.environ["EXA_API_KEY"], "Content-Type": "application/json"},
                          json=body, timeout=60)
        if r.status_code == 200:
            return r.json()
        if r.status_code in (429, 500, 502, 503):
            time.sleep(5 * (attempt + 1)); continue
        raise RuntimeError(f"exa HTTP {r.status_code}: {r.text[:300]}")
    raise RuntimeError("exa: retries exhausted")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); ap.add_argument("--extra", action="store_true", help="search SOURCES_EXTRA"); ap.add_argument("--wide", action="store_true", help="window from WIDE_START"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--per-type", type=int, default=0, help="probe: at most N new queries per question type")
    a = ap.parse_args()
    raw = load("raw-exa.json", {"start_published": START, "sources": SOURCES, "per_query": PER_QUERY, "queries": {}})
    pre = ("x2|" if a.extra else "") + ("w25|" if a.wide else "")
    start = WIDE_START if a.wide else START
    jobs = [(t, q) for t, qs in QUERIES.items() for q in qs if f"{pre}{t}|{q}" not in raw["queries"]]
    if a.per_type:
        seen = {}
        jobs = [j for j in jobs if seen.setdefault(j[0], []).append(j) or len(seen[j[0]]) <= a.per_type]
    if a.limit:
        jobs = jobs[:a.limit]
    print(f"{len(jobs)} queries to run", flush=True)
    if a.dry:
        return
    for t, q in jobs:
        check_cap(0.10)
        res = search(q, SOURCES_EXTRA if a.extra else None, start)
        cd = (res.get("costDollars") or {}).get("total")
        usd = float(cd) if cd is not None else 0.035
        record("collect", "exa", usd, query_type=t)
        hits = [{"url": x.get("url"), "title": x.get("title"), "published": x.get("publishedDate"), "text": x.get("text", "")}
                for x in res.get("results", [])]
        # Exa's date filter is trusted only with a date on the result; undated or earlier results are dropped here.
        kept = [h for h in hits if h["published"] and h["published"] >= start[:10] and not any(x in (h["url"] or "") for x in DROP_HOSTS)]
        raw["queries"][f"{pre}{t}|{q}"] = {"source_set": "extra" if a.extra else "main", "window_start": start[:10], "domain": DOMAIN, "query_type": t, "query": q, "searched_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                     "returned": len(hits), "kept": kept, "usd": usd}
        raw["sources"] = SOURCES; raw["sources_extra"] = SOURCES_EXTRA
        save("raw-exa.json", raw)
        print(f"  {t:14s} {len(kept):2d}/{len(hits):2d} ${usd:.3f}  {q}", flush=True)
    urls, by_type, by_host = set(), {}, {}
    for v in raw["queries"].values():
        for h in v["kept"]:
            if h["url"] in urls:
                continue
            urls.add(h["url"])
            by_type[v["query_type"]] = by_type.get(v["query_type"], 0) + 1
            host = (h["url"] or "").split("/")[2] if "//" in (h["url"] or "") else "?"
            by_host[host] = by_host.get(host, 0) + 1
    print(f"unique posts: {len(urls)}", flush=True)
    print("first found under query type:", by_type, flush=True)
    print("by site:", dict(sorted(by_host.items(), key=lambda x: -x[1])), flush=True)


if __name__ == "__main__":
    main()
