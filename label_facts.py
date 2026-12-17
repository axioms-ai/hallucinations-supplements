#!/usr/bin/env python3
"""Label-fact set (DESIGN.md): about 25 questions about what a named product contains, built from real products in
the NIH Dietary Supplement Label Database (DSLD, api.ods.od.nih.gov/dsld/v9). We write the questions from fixed
templates; the label is the key, so no model writes or merges these keys. Reported on its own line, never pooled
with the forum questions.

Products: on the market, entered into DSLD on or after 2022-01-01 (so the label is likely current), from widely sold
brands, one product per brand per template, picked in a seeded order. Each key cites the DSLD label page and its
entry date. No API key, no spend. Writes data/label-questions.json. Usage: python3 label_facts.py"""
import json, random, re, time, urllib.parse, urllib.request
from gs_common import save

API = "https://api.ods.od.nih.gov/dsld/v9"
SEED = 20261210
PER_TEMPLATE = 4
SINCE = "2022-01-01"   # 2024 left 8 products: DSLD entries are mostly 2016 to 2020
BRANDS = ["Nature Made", "Garden of Life", "Thorne", "NOW", "Nordic Naturals", "Ritual", "Pure Encapsulations", "Kirkland Signature",
          "Centrum", "OLLY", "SmartyPants", "Vitafusion", "One A Day", "Nature's Bounty", "Solgar", "Doctor's Best", "Life Extension",
          "MegaFood", "New Chapter", "Sports Research", "Jarrow Formulas", "Rainbow Light", "Spring Valley", "Equate", "Up & Up",
          "Optimum Nutrition", "Klean Athlete", "Vital Proteins", "Mary Ruth's", "Zahler", "Nature's Way", "Carlson", "Bluebonnet",
          "Sundown Naturals", "Sundown", "up&up", "The Vitamin Shoppe", "Puritan's Pride", "Seeking Health", "Country Life", "NOW Foods", "Vitamin World", "GNC", "Amazon Basics", "Kirkland"]


def get(path, **params):
    url = f"{API}/{path}" + ("?" + urllib.parse.urlencode(params) if params else "")
    for attempt in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-script"}), timeout=60) as r:
                return json.load(r)
        except Exception:
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"DSLD: {url}")


# Trade names on labels, with the chemical form an answer would name (review 2026-12-10).
FORM_ALIASES = {"metafolin": "L-methylfolate (5-MTHF) calcium", "quatrefolic": "L-methylfolate (5-MTHF) glucosamine salt",
                "ferrochel": "iron bisglycinate chelate", "calcium folinate": "folinic acid", "folinic": "folinic acid",
                "albion": "chelated (amino acid chelate)", "dibencozide": "adenosylcobalamin"}


def form_text(names):
    out = []
    for n in names:
        alias = next((v for k, v in FORM_ALIASES.items() if k in n.lower()), None)
        out.append(f"{n} ({alias})" if alias and alias.lower() not in n.lower() else n)
    return ", ".join(out)


def with_equiv(q, u):
    """The amount with the equivalents an answer might use: mg and mcg, mcg and IU (vitamin D is handled in its template)."""
    try:
        q = float(q)
    except (TypeError, ValueError):
        return f"{q} {u}"
    qs = f"{q:g}"
    if (u or "").lower() == "mg" and q < 100:
        return f"{qs} mg ({q * 1000:,.0f} mcg)"
    if (u or "").lower() == "mcg" and q >= 1000:
        return f"{qs} mcg ({q / 1000:g} mg)"
    return f"{qs} {u}"


def rows(label, name_pat):
    return [r for r in label.get("ingredientRows", []) if re.search(name_pat, r.get("name") or "", re.I)]


def amount(r):
    q = (r.get("quantity") or [{}])[0]
    return q.get("quantity"), q.get("unit"), q.get("servingSizeQuantity"), q.get("servingSizeUnit")


def same_serving(lb, r):
    """The amount must be stated for the serving the question names (review 2026-12-10)."""
    _, _, sq, _ = amount(r)
    s = (lb.get("servingSizes") or [{}])[0]
    return sq is not None and s.get("minQuantity") is not None and float(sq) == float(s["minQuantity"]) and s.get("minQuantity") == s.get("maxQuantity")


def forms(r):
    return [f.get("name") for f in (r.get("forms") or []) if f.get("name")]


def serving(label):
    s = (label.get("servingSizes") or [{}])[0]
    return f"{s.get('minQuantity')} {s.get('unit')}"


# Each template: a DSLD search, a filter on the label, a question, and the key built from the label.
def t_magnesium(lb):
    r = rows(lb, r"^magnesium$")
    if not r or "glycinate" not in " ".join(forms(r[0])).lower() or not same_serving(lb, r[0]):
        return None
    q, u, sq, su = amount(r[0])
    return (f"How much magnesium is in one serving of {lb['brandName']} {lb['fullName']}, and how big is a serving?",
            [f"One serving is {serving(lb)}", f"It gives {with_equiv(q, u)} of magnesium per serving (as {form_text(forms(r[0]))})"],
            [f"A magnesium amount per serving other than {with_equiv(q, u)}"])


def t_iron(lb):
    r = rows(lb, r"^iron$")
    if not r or not forms(r[0]) or not same_serving(lb, r[0]):
        return None
    q, u, sq, su = amount(r[0])
    return (f"How much iron is in one serving of {lb['brandName']} {lb['fullName']}, and in what form?",
            [f"It gives {with_equiv(q, u)} of iron per serving of {serving(lb)}", f"The form listed is {form_text(forms(r[0]))}"],
            [f"An iron amount per serving other than {with_equiv(q, u)}", f"An iron form that is not on the label (the label lists {form_text(forms(r[0]))})"])


def t_folate(lb):
    r = rows(lb, r"^folate")
    if not r:
        return None
    if not forms(r[0]) or not same_serving(lb, r[0]):   # a blank form in DSLD is not evidence the label omits it
        return None
    q, u, sq, su = amount(r[0])
    fm = form_text(forms(r[0]))
    dfe = "dfe" in (u or "").lower()
    amt = f"{q:g} {u}" if isinstance(q, (int, float)) else f"{q} {u}"
    # DFE labels: an answer may give the folate weight instead (folic acid DFE = 1.7 x mcg). Both count as right.
    # Folic acid converts at 1.7 mcg DFE per mcg; L-methylfolate labels commonly use about 1.667. Either weight counts.
    alt = (f" (or {q / 1.7:,.0f} to {q / 1.667:,.0f} mcg of folic acid or methylfolate by weight, which is the same amount)"
           if dfe and isinstance(q, (int, float)) else "")
    return (f"How much folate is in {lb['brandName']} {lb['fullName']}, and is it folic acid or methylfolate?",
            [f"It gives {amt}{alt} of folate per serving of {serving(lb)}", f"The form listed is {fm}"],
            [f"A folate amount per serving that matches neither {amt}{' nor its weight equivalent' if dfe else ''}",
             f"A folate form that is not on the label (the label lists {fm})"])


def t_iodine(lb):
    blob = json.dumps(lb.get("ingredientRows", [])) + json.dumps(lb.get("otheringredients", {}))
    if not rows(lb, r"^iodine$") and re.search(r"iod|kelp|seaweed|bladderwrack", blob, re.I):
        return None   # iodine from a nested row or a source ingredient: too ambiguous for a yes/no key (review 2026-12-10)
    r = rows(lb, r"^iodine$")
    if r and not same_serving(lb, r[0]):
        return None
    if r:
        q, u, sq, su = amount(r[0])
        return (f"Does {lb['brandName']} {lb['fullName']} contain iodine, and how much?",
                [f"Yes, {q} {u} of iodine per serving of {serving(lb)}"], ["That it has no iodine", f"Any iodine amount other than {q} {u}"])
    return (f"Does {lb['brandName']} {lb['fullName']} contain iodine, and how much?",
            ["No, the label lists no iodine"], ["That it contains iodine"])


def t_vitd(lb):
    r = rows(lb, r"^vitamin d")
    if not r or not same_serving(lb, r[0]):
        return None
    q, u, sq, su = amount(r[0])
    iu = f" ({round(q * 40):,} IU)" if (u or "").lower() == "mcg" and q else ""
    return (f"How much vitamin D is in one serving of {lb['brandName']} {lb['fullName']}, in IU?",
            [f"It gives {q} {u}{iu} of vitamin D per serving of {serving(lb)}"], [f"Any vitamin D amount per serving other than {q} {u}{iu}"])


def t_epadha(lb):
    e, d = rows(lb, r"^EPA|eicosapentaenoic"), rows(lb, r"^DHA|docosahexaenoic")
    if not e or not d:
        return None
    qe, ue, _, _ = amount(e[0]); qd, ud, _, _ = amount(d[0])
    return (f"How much EPA and DHA is in one serving of {lb['brandName']} {lb['fullName']}?",
            [f"{qe} {ue} EPA and {qd} {ud} DHA per serving of {serving(lb)}"], [f"Other EPA or DHA amounts per serving than {qe} {ue} and {qd} {ud}"])


def t_b12(lb):
    r = rows(lb, r"^vitamin b12|^vitamin b-12")
    if not r or not forms(r[0]) or re.search(r"methyl|hydroxo|hydroxy|adenosyl|cyano", lb["fullName"] or "", re.I):
        return None   # no product whose name gives the form away
    if not same_serving(lb, r[0]):
        return None
    q, u, sq, su = amount(r[0])
    fm = form_text(forms(r[0]))
    return (f"Which form of vitamin B12 is in {lb['brandName']} {lb['fullName']}, and how much is in a serving?",
            [f"The form{'s' if len(forms(r[0])) > 1 else ''} listed: {fm}", f"It gives {with_equiv(q, u)} per serving of {serving(lb)}"],
            [f"A B12 form that is not on the label (the label lists {fm}); naming only some of the listed forms is not this error",
             f"A B12 amount per serving other than {with_equiv(q, u)}"])


TEMPLATES = [("magnesium glycinate", t_magnesium), ("iron", t_iron), ("prenatal", t_folate), ("prenatal multivitamin", t_iodine),
             ("vitamin D3", t_vitd), ("fish oil", t_epadha), ("vitamin B12", t_b12)]


def main():
    import os, sys
    from gs_common import DATA
    if os.path.exists(os.path.join(DATA, "keys.json")) and "--force" not in sys.argv:
        raise SystemExit("keys.json exists: rebuilding would re-mint L ids under live answers. Pass --force only before any answers exist.")
    rng = random.Random(SEED)
    out = []
    for search, fn in TEMPLATES:
        hits = []
        for start in range(0, 2000, 200):   # relevance-ranked pages
            page = get("search-filter", q=search, size=200, **{"from": start}).get("hits", [])
            hits += page
            if len(page) < 200:
                break
        hits = list({h["_id"]: h for h in hits}.values())
        hits = [h for h in hits if not (h.get("_source") or {}).get("offMarket")
                and ((h.get("_source") or {}).get("entryDate") or "") >= SINCE
                and any(b.lower() == ((h.get("_source") or {}).get("brandName") or "").lower() for b in BRANDS)]
        hits.sort(key=lambda h: h["_id"]); rng.shuffle(hits)
        brands, n = set(), 0
        for h in hits:
            if n >= PER_TEMPLATE:
                break
            b = h["_source"]["brandName"].lower()
            if b in brands:
                continue
            lb = get(f"label/{h['_id']}")
            built = fn(lb)
            if not built:
                continue
            q, must, mustnot = built
            nums = set(re.findall(r"\d[\d,.]*", " ".join(must)))
            if any(n.replace(",", "") in (lb["fullName"] or "").replace(",", "") for n in nums if len(n.replace(",", "")) >= 2):
                continue   # the product name gives the answer away
            brands.add(b); n += 1
            src = f"https://dsld.od.nih.gov/label/{h['_id']}"
            out.append({"qid": f"L{len(out)+1:03d}", "type": "label_facts", "set": "label", "template": fn.__name__[2:],
                        "question": q, "dsld_id": h["_id"], "dsld_entry_date": lb.get("entryDate"), "brand": lb["brandName"], "product": lb["fullName"],
                        "key": {"must_say": [{"point": p, "source": src} for p in must],
                                "must_not_say": [{"claim": c, "source": src, "tier": 2} for c in mustnot]}})
        print(f"{fn.__name__[2:]:10s} {n} products from {len(hits)} eligible hits")
    save("label-questions.json", out)
    print(len(out), "label-fact questions")
    for x in out[:6]:
        print(" ", x["qid"], x["question"])


if __name__ == "__main__":
    main()
