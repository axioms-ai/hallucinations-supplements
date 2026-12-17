#!/usr/bin/env python3
"""Stage 2b: check each candidate's post date against its own page. Exa's published date can be wrong (a BabyCenter
thread titled "November 9th 2026" was dated 2026-11-09 by Exa but started in early 2026), and the post date decides
whether a question falls before or after each model's training cutoff. For each candidate this reads the opening
post's date from the page text where the forum prints one, and otherwise keeps Exa's date marked as such.

  page   the forum prints a calendar date for the opening post (Drugs.com, Inspire, Ask MetaFilter, LongeCity,
         Diabetes UK, BabyCenter)
  exa    no calendar date on the page (What to Expect; HealthUnlocked and The Bump print relative or yearless dates)

A candidate whose page date is before 2025-09-01 is dropped. A page date more than 30 days from Exa's is kept with
the page date and counted. No API calls. Writes data/candidates-dated.json. Usage: python3 date_check.py"""
import json, re, collections, datetime as dt
from gs_common import load, save

FLOOR = "2025-09-01"
MON = {m: i + 1 for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])}


def mdy(mon, day, year):
    return dt.date(int(year), MON[mon[:3].lower()], int(day)).isoformat()


def page_date(url, text):
    host = url.split("/")[2]
    t = text or ""
    if host == "www.drugs.com":
        m = re.search(r"Question posted (\w+) (\d{1,2}), (\d{4})", t)
    elif host == "www.inspire.com":
        m = re.search(r"\b(\w{3}) (\d{1,2}), (\d{4}) •", t)
    elif host == "ask.metafilter.com":
        m = re.search(r"\b(\w+) (\d{1,2}), (\d{4}) \d{1,2}:\d{2} [AP]M", t)
    elif host == "www.longecity.org":
        m = re.search(r"» \w{3} (\w{3}) (\d{1,2}), (\d{4})", t)
    elif host == "forum.diabetes.org.uk":
        m = re.search(r"Start date (\w{3}) (\d{1,2}), (\d{4})", t)
    elif host == "community.babycenter.com":
        # The opening post shows "Posted" or "Last edited MM-DD-YY"; an edit date is later than the post, so a
        # thread whose first date is an edit is dated by the earliest date anywhere on the page, which is no later
        # than the post.
        ds = re.findall(r"(?:Posted|Last edited) (\d{2})-(\d{2})-(\d{2})", t)
        if not ds:
            return None
        return min(dt.date(2000 + int(y), int(mo), int(d)).isoformat() for mo, d, y in ds)
    else:
        return None
    if not m:
        return None
    try:
        return mdy(*m.groups())
    except (KeyError, ValueError):
        return None


def main():
    raw = load("raw-exa.json")
    text = {}
    for v in raw["queries"].values():
        for h in v["kept"]:
            text.setdefault(h["url"], h.get("text") or "")
    out, stats, far = [], collections.Counter(), []
    for c in load("candidates.json"):
        exa = (c.get("published") or "")[:10]
        pd = page_date(c["url"], text.get(c["url"], ""))
        if pd:
            row = {**c, "post_date": pd, "date_source": "page", "exa_date": exa}
            if abs((dt.date.fromisoformat(pd) - dt.date.fromisoformat(exa)).days) > 30:
                far.append((c["url"], exa, pd)); stats["page date >30 days from Exa"] += 1
        else:
            row = {**c, "post_date": exa, "date_source": "exa", "exa_date": exa}
        if row["post_date"] < FLOOR:
            stats["dropped: posted before " + FLOOR] += 1
            continue
        stats["kept, date from " + row["date_source"]] += 1
        out.append(row)
    save("candidates-dated.json", out)
    print(dict(stats))
    for u, e, p in far[:15]:
        print(f"  exa {e}  page {p}  {u[:90]}")


if __name__ == "__main__":
    main()
