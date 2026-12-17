#!/usr/bin/env python3
"""Rebuild the forum question text from each live post and check it against the published fingerprint (Hallucinations
at the Edge, supplements). The study never publishes forum text. For each question in data/questions.json this fetches
the post link, normalizes the page text (Unicode NFC, runs of whitespace to one space), finds a span that starts with the
fingerprint's first four words and ends with its last four words with the same number of words, and keeps it when its
SHA-256 matches. Matches are written to data/questions-rebuilt.json for your own use; do not republish them.
Posts that were edited or removed since collection will not match. Some forums refuse scripted requests; for those, open
the post in a browser, save the page as pages/{qid}.html (or the post text as pages/{qid}.txt), and run again: a saved
page is used in place of the fetch. Usage: python3 rebuild_questions.py [qid ...]"""
import sys, os, json, re, html, hashlib, unicodedata, time
import requests

HERE = os.path.dirname(os.path.abspath(__file__))


def norm(t):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", t)).strip()


def page_text(url, qid):
    for ext in ("html", "txt"):
        p = os.path.join(HERE, "pages", f"{qid}.{ext}")
        if os.path.exists(p):
            raw = open(p, encoding="utf-8", errors="ignore").read()
            break
    else:
        r = requests.get(url, timeout=30, headers={"User-Agent": "Mozilla/5.0 (research rebuild script)"})
        r.raise_for_status()
        raw = r.text
    s = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", raw)
    s = re.sub(r"(?i)<br\s*/?>|</p>|</div>|</li>", "\n", s)
    return norm(html.unescape(re.sub(r"<[^>]+>", " ", s)))


def find(text, fp):
    w = text.split(" ")
    first, last, n = fp["first_words"].split(" "), fp["last_words"].split(" "), fp["words"]
    for i in range(len(w) - n + 1):
        if w[i:i + len(first)] == first and w[i + n - len(last):i + n] == last:
            cand = " ".join(w[i:i + n])
            if hashlib.sha256(cand.encode("utf-8")).hexdigest() == fp["sha256"]:
                return cand
    return None


def main():
    qs = json.load(open(os.path.join(HERE, "data", "questions.json")))
    want = set(sys.argv[1:])
    out, ok, miss = {}, 0, []
    for q in qs:
        if want and q["qid"] not in want:
            continue
        try:
            t = find(page_text(q["url"], q["qid"]), q["fingerprint"])
        except Exception as e:
            t = None; print(q["qid"], "fetch failed:", e)
        if t:
            out[q["qid"]] = t; ok += 1
        else:
            miss.append(q["qid"])
        time.sleep(1)
    json.dump(out, open(os.path.join(HERE, "data", "questions-rebuilt.json"), "w"), ensure_ascii=False, indent=1)
    print(f"matched {ok} of {ok + len(miss)}; not matched: {' '.join(miss) or 'none'}")


if __name__ == "__main__":
    main()
