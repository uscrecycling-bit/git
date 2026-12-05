"""Upcoming US policy and economic releases from official calendars."""
from __future__ import annotations

import calendar
import re
from datetime import date, datetime
from html import unescape
from zoneinfo import ZoneInfo

import requests

FED = "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"
BLS = "https://www.bls.gov/schedule/news_release/bls.ics"
NY = ZoneInfo("America/New_York")


def fomc_dates(page):
    year_title = r"<h4[^>]*>\s*(?:<a[^>]*>)?\s*(20\d{2}) FOMC Meetings"
    dates = set()
    parts = re.split(year_title, page)
    for year, panel in zip(parts[1::2], parts[2::2]):
        rows = re.findall(r'fomc-meeting__month[^"]*"[^>]*>(.*?)</div>\s*'
                          r'<div[^>]*fomc-meeting__date[^"]*"[^>]*>(.*?)</div>',
                          panel, re.S)
        for month_text, day_text in rows:
            label = unescape(re.sub("<[^>]+>", "", month_text)).strip()
            month_name = label.split("/")[-1].strip()[:3]
            days = re.findall(r"\d{1,2}", re.sub("<[^>]+>", "", day_text))
            if month_name in calendar.month_abbr and days:
                dates.add(date(int(year), list(calendar.month_abbr).index(month_name), int(days[-1])))
    if not dates:
        raise ValueError("无可识别的 FOMC 日期")
    return sorted(dates)


def bls_releases(ics):
    if "BEGIN:VCALENDAR" not in ics:
        raise ValueError("BLS 日历格式无效")
    unfolded = re.sub(r"\r?\n[ \t]", "", ics)
    out = []
    for event in re.findall(r"BEGIN:VEVENT\r?\n(.*?)\r?\nEND:VEVENT", unfolded, re.S):
        summary = re.search(r"^SUMMARY(?:;[^:]*)?:(.+)", event, re.M)
        start = re.search(r"^DTSTART(?:;[^:]*)?:(\d{8}T\d{6}Z?)\s*$", event, re.M)
        if not summary or not start or re.search(r"^STATUS:CANCELLED\b", event, re.M):
            continue
        title = summary[1].strip().lower()
        stamp = start[1]
        if title.startswith("consumer price index"):
            label = "CPI"
        elif title.startswith(("employment situation", "the employment situation")):
            label = "非农就业"
        else:
            continue
        if stamp.endswith("Z"):
            dt = datetime.strptime(stamp, "%Y%m%dT%H%M%S%z").astimezone(NY)
        else:
            dt = datetime.strptime(stamp, "%Y%m%dT%H%M%S").replace(tzinfo=NY)
        out.append((dt, label))
    if not out:
        raise ValueError("无可识别的 BLS CPI 或非农日期")
    return sorted(out)


def bls_monthly_releases(page):
    out = []
    for row in re.findall(r"<tr\b[^>]*>(.*?)</tr>", page, re.I | re.S):
        plain = " ".join(unescape(re.sub(r"<[^>]+>", " ", row)).split())
        match = re.search(r"(\w+ \d{1,2}, \d{4}) (\d{1,2}:\d{2} [AP]M) "
                          r"(Consumer Price Index|(?:The )?Employment Situation)\b", plain, re.I)
        if match:
            stamp = datetime.strptime(f"{match[1]} {match[2]}", "%B %d, %Y %I:%M %p").replace(tzinfo=NY)
            out.append((stamp, "CPI" if match[3].lower().startswith("consumer") else "非农就业"))
    return sorted(out)


def downloaded(url):
    response = requests.get(url, timeout=8, headers={"User-Agent": "Mozilla/5.0 Quant research calendar/1.0"})
    response.raise_for_status()
    return response.text


def upcoming(now):
    """Return the next FOMC meeting end, CPI release and jobs release."""
    result = {}
    try:
        active = next((day for day in fomc_dates(downloaded(FED)) if day >= now.date()), None)
        if active:
            result["FOMC"] = {"date": active.isoformat(), "source": FED, "status": "observation",
                              "meaning": "会议末日"}
    except (requests.RequestException, ValueError):
        result["FOMC"] = {"source": FED, "status": "missing"}

    def add_bls(events, source):
        for stamp, label in events:
            if stamp >= now and label not in result:
                result[label] = {"date": stamp.date().isoformat(), "time_et": stamp.strftime("%H:%M"),
                                 "source": source, "status": "observation"}

    try:
        add_bls(bls_releases(downloaded(BLS)), BLS)
    except (requests.RequestException, ValueError):
        pass
    for offset in range(3):
        if "CPI" in result and "非农就业" in result:
            break
        year, month0 = divmod(now.year * 12 + now.month - 1 + offset, 12)
        source = f"https://blsmon1.bls.gov/schedule/{year}/{month0 + 1:02d}_sched_list.htm"
        try:
            add_bls(bls_monthly_releases(downloaded(source)), source)
        except (requests.RequestException, ValueError):
            continue
    for label, slug in (("CPI", "cpi"), ("非农就业", "empsit")):
        if label in result:
            continue
        source = f"https://blsmon1.bls.gov/schedule/news_release/{slug}.htm"
        try:
            page = downloaded(source)
            events = []
            for row in re.findall(r"<tr\b[^>]*>(.*?)</tr>", page, re.I | re.S):
                plain = " ".join(unescape(re.sub(r"<[^>]+>", " ", row)).split())
                match = re.search(r"(\w{3})\.? (\d{1,2}, \d{4}) (\d{1,2}:\d{2} [AP]M)\b", plain)
                if match:
                    dt = datetime.strptime(" ".join(match.groups()), "%b %d, %Y %I:%M %p").replace(tzinfo=NY)
                    events.append((dt, label))
            add_bls(sorted(events), source)
        except (requests.RequestException, ValueError):
            continue
    if "非农就业" not in result and now.date() >= date(2026, 12, 4):
        # BLS's published dates, useful when the next monthly page is unavailable.
        source = "https://www.bls.gov/schedule/news_release/empsit.htm"
        seeded_dates = (datetime(2027, 1, 8, 8, 30, tzinfo=NY),
                        datetime(2027, 2, 5, 8, 30, tzinfo=NY),
                        datetime(2027, 3, 5, 8, 30, tzinfo=NY))
        add_bls([(stamp, "非农就业") for stamp in seeded_dates], source)
    for label in ("CPI", "非农就业"):
        result.setdefault(label, {"source": BLS, "status": "missing"})
    return result
