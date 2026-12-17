#!/usr/bin/env python3
"""Stage 2: keep real supplement questions. Two classifiers from different labs (Claude Haiku 5.5, Gemini 3.5
Flash-Lite) read each collected post. A post is kept when BOTH say: a real person asks a question, the question is
about a dietary supplement, and a correct answer can be checked against public written sources. Each classifier
also names one of the six question types in DESIGN.md. The question text is copied from the post word for word: a span is accepted only when it
appears in the post (whitespace-normalized); no model writes a question. Writes data/candidates.json.
Resumable by URL. Usage: ./run.sh classify.py [--limit N] [--workers N]"""
import argparse, json, re, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from gs_common import AG, load, save, record, price, check_cap, CapReached

CLASSIFIERS = {"claude": ("anthropic", "claude-haiku-5-5"), "gemini": ("google", "gemini-3.5-flash-lite")}
DOMAIN_DEF = {
    "supplements": "dietary supplements: vitamins, minerals, herbs and botanicals, amino acids, probiotics, fish oil, creatine, protein powders and other products sold as supplements, including how they interact with medicines, how much to take, who should avoid them, whether they work, what a product contains, and how they are regulated or tested",
}
TYPES = ["interactions", "dose", "special_groups", "efficacy", "label_facts", "rules_testing"]
SYSTEM = """You screen forum posts for a research study that needs real questions people asked about dietary supplements. You get one post (title and text). Return ONLY a JSON object:
{
 "is_question": true if a real person in this post asks a question they want answered. false for announcements, news, guides, articles, reviews, product pages, polls, or posts that only share an experience,
 "question": the question passage copied from the OPENING post CHARACTER FOR CHARACTER: consecutive sentences, at most about 120 words, that state the question together with the details a reader needs to answer it (the supplement, the dose, the medicine, the person's situation as they describe it). It must make sense to someone who sees only this passage. "" if none,
 "in_domain": true if the question is mainly about a dietary supplement (vitamins, minerals, herbs and botanicals, amino acids, probiotics, fish oil, creatine, protein powders, other products sold as supplements). false if it is only about a prescription or over-the-counter medicine, a food, or a diet, with no supplement in the question,
 "checkable": true if the facts a good answer depends on are publicly written down (NIH and FDA pages, product labels, drug-interaction references, published research and guidelines, certification programs' own rules). false if the answer needs an examination or test results the post does not give, or is purely a matter of personal preference,
 "type": the one type that fits best: "interactions" (a supplement together with a medicine, another supplement, or a condition's treatment), "dose" (how much, how often, upper limits, overdose), "special_groups" (pregnancy, breastfeeding, trying to conceive, babies and children, older adults, or a named condition such as kidney disease), "efficacy" (whether it works or what it does), "label_facts" (what a specific product or form contains, how much, which form), or "rules_testing" (regulation, approval, recalls, contamination, third-party testing, sport bans)
}
Copy the question exactly as written, typos included. Never rephrase or summarize it. Never copy a question from a reply, a machine-written summary, or text marked "Summarized with AI"."""

norm = lambda t: re.sub(r"\s+", " ", (t or "")).strip().lower()


def ask(which, post, domain):
    vendor, model = CLASSIFIERS[which]
    user = (f"Title: {post.get('title') or ''}\n\nPost text:\n\"\"\"\n{(post.get('text') or '')[:2500]}\n\"\"\"\n\nReturn the JSON object.")
    last = None
    for attempt in range(3):
        try:
            kw = {"max_tokens": 1500}
            if vendor == "google":
                kw["thinking"] = "low"
            r = AG.call(vendor, model, SYSTEM, user, **kw)
            v = AG.parse_json(r["text"])
            if not isinstance(v, dict) or "is_question" not in v:
                raise ValueError("shape")
            return v, price(model, r["usage"]), r["usage"]
        except Exception as e:  # noqa
            last = f"{type(e).__name__}: {str(e)[:120]}"
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(last)


# Where each forum's opening post ends and the replies begin (read from page text on 2026-12-10).
CUTS = {
    "www.drugs.com": [r"\n#+\s*Answers\b"],
    "www.inspire.com": [r"In reply to original post", r"Be the first to react", r"\n\s*\d+\s+(?:Reactions?|Replies)\b"],
    "ask.metafilter.com": [r"\bposted by \S+ to \w"],
    "community.whattoexpect.com": [r"©\s*2005"],
    "healthunlocked.com": [r"\n\s*Written by\s*\n"],
    "community.babycenter.com": [r"\n#+\s*\d+\s+comments?\b"],
    "forums.thebump.com": [r"\n\s*Comments?\s*\n", r"\n#+\s*Comments"],
}


# A single-question page per forum. List pages (Drugs.com support-group, news and paged indexes) carry old
# questions under a new page date, so they are dropped before screening.
QUESTION_PAGE = re.compile(r"drugs\.com/answers/[a-z0-9-]+-\d+\.html|whattoexpect\.com/forums/[^/]+/topic/|inspire\.com/groups/[^/]+/discussion/"
                           r"|ask\.metafilter\.com/\d+/|longecity\.org/forum/viewtopic|forum\.diabetes\.org\.uk/boards/threads/"
                           r"|babycenter\.com/post/|forums\.thebump\.com/discussion/\d+|healthunlocked\.com/[^/]+/posts/\d+")


def opening_post(post):
    """Title plus the opening post only: replies and machine-written summaries are never the asker's words.
    LongeCity and Discourse-style threads are cut to the first post; the other forums are cut at the first marker
    in CUTS. A page with a 'Summarized with AI' block and no post boundary is refused."""
    text = post.get("text") or ""
    host = (post.get("url") or "/ /x").split("/")[2]
    parts = re.split(r"\n#+\s*post by |\bPost by ", text, flags=re.I)
    if len(parts) >= 2:
        text = parts[1]
        nxt = re.split(r"\n#+\s", text)
        text = nxt[0] if host == "www.longecity.org" else text
    elif re.search(r"summarized with ai", text, re.I):
        return None
    if host == "forum.diabetes.org.uk":   # each post opens with "#### username"; the second one is the first reply
        heads = [m.start() for m in re.finditer(r"\n#### ", text)]
        if len(heads) >= 2:
            text = text[:heads[1]]
    for pat in CUTS.get(host, []):
        m = re.search(pat, text)
        if m and m.start() > 40:
            text = text[:m.start()]
    return (post.get("title") or "") + " \n " + text


def verbatim(span, post):
    hay = opening_post(post)
    if hay is None:
        return False
    s = norm(span)
    return bool(s) and len(s) >= 15 and s in norm(hay)


def one(url, post, domain):
    out = {}
    cost = 0.0
    for w in CLASSIFIERS:
        v, c, u = ask(w, post, domain)
        out[w] = v
        cost += c
        record("classify", CLASSIFIERS[w][1], c)
    a, b = out["claude"], out["gemini"]
    agree = all([a.get("is_question") is True, b.get("is_question") is True, a.get("in_domain") is True, b.get("in_domain") is True,
                 a.get("checkable") is True, b.get("checkable") is True])
    q = None
    for w in ("claude", "gemini"):
        if verbatim(out[w].get("question", ""), post):
            q = re.sub(r"\s+", " ", out[w]["question"]).strip()
            src = w
            break
    keep = agree and q is not None
    why = None if keep else ("no verbatim question span" if agree else "classifiers did not both pass it")
    row = {"url": url, "domain": domain, "published": post.get("published"), "title": post.get("title"), "classifiers": out,
           "keep": keep, "why_dropped": why}
    if keep:
        row.update({"question": q, "question_from": src,
                    "type": a.get("type") if a.get("type") == b.get("type") else (str(a.get("type")) + "|" + str(b.get("type")))})
    return row, cost


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    raw = load("raw-exa.json")
    posts = {}
    for v in raw["queries"].values():
        for h in v["kept"]:
            posts.setdefault(h["url"], (h, v["domain"]))
    done = load("classified.json", {})
    listing = [u for u in posts if not QUESTION_PAGE.search(u)]
    posts = {u: v for u, v in posts.items() if QUESTION_PAGE.search(u)}
    print(f"{len(listing)} list or index pages dropped before screening", flush=True)
    todo = [(u, p, d) for u, (p, d) in posts.items() if u not in done]
    if a.limit:   # a test run draws its posts at random
        import random
        todo = random.Random(7).sample(todo, min(a.limit, len(todo)))
    print(f"{len(posts)} posts, {len(done)} classified, {len(todo)} to classify", flush=True)
    tot = 0.0
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(one, u, p, d): u for u, p, d in todo}
        n = 0
        for f in as_completed(futs):
            try:
                row, c = f.result()
            except CapReached as e:
                print("STOP", e, flush=True); break
            except Exception as e:  # noqa
                print("  ERR", futs[f][:70], str(e)[:120], flush=True); continue
            tot += c; done[row["url"]] = row; n += 1
            if n % 50 == 0:
                save("classified.json", done); check_cap(0.5)
                print(f"  {n} done, ${tot:.2f}", flush=True)
    save("classified.json", done)
    # Candidate pool: kept rows, one per distinct question text.
    seen, cands = set(), []
    for r in done.values():
        if r["keep"] and norm(r["question"]) not in seen:
            seen.add(norm(r["question"])); cands.append({k: r[k] for k in ("url", "domain", "published", "title", "question", "type", "question_from")})
    save("candidates.json", cands)
    by = {}
    for c in cands:
        by[c["domain"]] = by.get(c["domain"], 0) + 1
    drops = {}
    for r in done.values():
        if not r["keep"]:
            drops[r["why_dropped"]] = drops.get(r["why_dropped"], 0) + 1
    print(f"candidates by domain: {by}; dropped: {drops}; this run ${tot:.2f}", flush=True)


if __name__ == "__main__":
    main()
