"""Append consecutive, already-posted Michigan Daily 3 results without Streamlit."""
from __future__ import annotations

import csv
import logging
import re
import shutil
from datetime import date, datetime, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile

import requests
from bs4 import BeautifulSoup

from .common import draw_time_utc

LOG = logging.getLogger(__name__)
PAGES = {"midday": "midday-3", "evening": "daily-3"}


def _fetch(session: str) -> dict[str, str]:
    url = f"https://www.lotteryusa.com/michigan/{PAGES[session]}/year"
    response = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
    response.raise_for_status()
    results = {}
    for row in BeautifulSoup(response.text, "html.parser").select("tr.c-draw-card"):
        stamp = row.select_one(".c-draw-card__draw-date-sub")
        balls = [li.get_text(strip=True) for li in row.select("li.c-ball")]
        if stamp is None or len(balls) != 3 or not all(re.fullmatch("[0-9]", b) for b in balls):
            raise ValueError(f"Malformed Daily 3 {session} draw card")
        day = datetime.strptime(stamp.get_text(strip=True), "%b %d, %Y").date().isoformat()
        if day in results:
            raise ValueError(f"Duplicate Daily 3 {session} result on {day}")
        results[day] = "".join(balls)
    if not results:
        raise ValueError(f"No Daily 3 {session} results found")
    return results


def refresh(path: Path, now: datetime) -> int:
    """Return the number of newly saved draws. An invalid page aborts both feeds."""
    if now.utcoffset() is None:
        raise ValueError("An aware timestamp is required")
    pages = {session: _fetch(session) for session in PAGES}
    original = path.read_bytes()
    lines = original.decode("utf-8-sig").splitlines()
    rows = csv.reader(lines, strict=True)
    if next(rows, None) != ["date", "midday", "evening"]:
        raise ValueError("Unexpected Daily 3 CSV header")
    last = ""
    for day, midday, evening in rows:
        if day <= last or day != date.fromisoformat(day).isoformat() or not (midday or evening):
            raise ValueError(f"Invalid or unordered Daily 3 history at {day}")
        last = day
        for session, value in (("midday", midday), ("evening", evening)):
            if value and not re.fullmatch("[0-9]{3}", value):
                raise ValueError(f"Invalid Daily 3 result at {day} {session}")
            posted = pages[session].get(day)
            if value and posted and value != posted:
                LOG.info("Keeping saved %s %s result %s despite feed value %s", day, session, value, posted)
    if not last:
        raise ValueError("Daily 3 CSV has no history")

    # Only a trailing missing evening can be filled in place. A delayed result
    # holds back every subsequent session until that first gap is resolved.
    added = 0
    while True:
        session = "midday" if evening else "evening"
        if session == "midday":
            day = (date.fromisoformat(day) + timedelta(days=1)).isoformat()
        value = pages[session].get(day)
        if not value or draw_time_utc(day, session) >= now:
            break
        if session == "midday":
            midday, evening = value, ""
            lines.append(f"{day},{midday},")
        else:
            evening = value
            lines[-1] = f"{day},{midday},{evening}"
        added += 1
    if not added:
        return 0

    newline = "\r\n" if b"\r\n" in original else "\n"
    encoding = "utf-8-sig" if original.startswith(b"\xef\xbb\xbf") else "utf-8"
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        staged.write_bytes((newline.join(lines) + newline).encode(encoding))
        shutil.copymode(path, staged)
        if path.read_bytes() != original:
            raise OSError("Daily 3 CSV changed during refresh")
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)
    return added
