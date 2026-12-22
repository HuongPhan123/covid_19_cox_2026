"""Compare, for every country of the study, the RED day of the project's OWID file with the RED
day computed from JHU CSSE daily confirmed cases (7-day mean of new cases per million >= 250,
same population as OWID).

Sources (downloaded into <download dir>, not stored in the repository):
  jhu.csv      CSSEGISandData/COVID-19 .../time_series_covid19_confirmed_global.csv
  jhu_us.csv   CSSEGISandData/COVID-19 .../time_series_covid19_confirmed_US.csv
  owid_cd.csv  owid/covid-19-data public/data/cases_deaths/full_data.csv (WHO-based)

usage: python -I scripts/check_red_dates_jhu.py <download dir> data/owid.csv \
         results/early_warning/threshold_selection_label_dec2022/labels.csv \
         results/data_check/red_date_owid_vs_jhu.csv results/data_check/red_date_discordant.csv
"""
import csv
import sys
from collections import defaultdict
from datetime import date, datetime, timedelta

DL, OWID, LABELS, OUT = sys.argv[1:5]
THR = 250
END = date(2022, 12, 31)

# ---------------- project OWID file (first case .. RED or end of follow-up)
proj = defaultdict(list)
meta = {}
for r in csv.DictReader(open(OWID)):
    d = datetime.strptime(r["date"], "%Y-%m-%d").date()
    v = float(r["new_cases_smoothed_per_million"]) if r["new_cases_smoothed_per_million"] else None
    proj[r["iso_code"]].append((d, v))
    meta[r["iso_code"]] = (r["location"], float(r["population"]))
labels = {r["iso_code"]: r for r in csv.DictReader(open(LABELS))}

# ---------------- current OWID cases (WHO-based weekly), full series
who = defaultdict(dict)
for r in csv.DictReader(open(f"{DL}/owid_cd.csv")):
    if r["weekly_cases"]:
        who[r["location"]][datetime.strptime(r["date"], "%Y-%m-%d").date()] = float(r["weekly_cases"])

# ---------------- JHU
rows = list(csv.reader(open(f"{DL}/jhu.csv")))
head, rows = rows[0], rows[1:]
jdates = [datetime.strptime(x, "%m/%d/%y").date() for x in head[4:]]
by_country = defaultdict(list)
by_province = {}
for r in rows:
    vals = [int(float(x or 0)) for x in r[4:]]
    by_country[r[1]].append((r[0], vals))
    if r[0]:
        by_province[r[0]] = vals

ALIAS = {"United States": "US", "South Korea": "Korea, South", "Taiwan": "Taiwan*",
         "Cape Verde": "Cabo Verde", "Democratic Republic of Congo": "Congo (Kinshasa)",
         "Congo": "Congo (Brazzaville)", "Myanmar": "Burma", "Timor": "Timor-Leste",
         "Micronesia (country)": "Micronesia", "Vatican": "Holy See",
         "Palestine": "West Bank and Gaza", "Cote d'Ivoire": "Cote d'Ivoire",
         "Faeroe Islands": "Faroe Islands", "Curacao": "Curacao", "Czechia": "Czechia",
         "Sint Maarten (Dutch part)": "Sint Maarten", "Saint Martin (French part)": "St Martin",
         "Bonaire Sint Eustatius and Saba": "Bonaire, Sint Eustatius and Saba",
         "Wallis and Futuna": "Wallis and Futuna", "Reunion": "Reunion",
         "Falkland Islands": "Falkland Islands (Malvinas)"}
US_TERR = {"United States Virgin Islands": "Virgin Islands", "American Samoa": "American Samoa",
           "Guam": "Guam", "Northern Mariana Islands": "Northern Mariana Islands",
           "Puerto Rico": "Puerto Rico"}
us_rows = list(csv.reader(open(f"{DL}/jhu_us.csv")))
us_head, us_rows = us_rows[0], us_rows[1:]
us_off = us_head.index("1/22/20")
us = defaultdict(lambda: None)
for r in us_rows:
    v = [int(float(x or 0)) for x in r[us_off:]]
    us[r[6]] = v if us[r[6]] is None else [a + b for a, b in zip(us[r[6]], v)]
CHINA_EXCL = {"Hong Kong", "Macau"}


def jhu_series(name):
    if name in US_TERR:
        return us[US_TERR[name]], f"JHU US file '{US_TERR[name]}'"
    n = ALIAS.get(name, name)
    if n in by_province:
        return by_province[n], f"JHU province '{n}'"
    if n in by_country:
        parts = by_country[n]
        main = [v for p, v in parts if p == ""]
        if main:
            return main[0], f"JHU country '{n}'"
        excl = CHINA_EXCL if n == "China" else set()
        vals = [v for p, v in parts if p not in excl and p != "Unknown"]
        return [sum(x) for x in zip(*vals)], f"JHU sum of {len(vals)} provinces of '{n}'"
    return None, "no match in JHU"


def red_day(cum, pop):
    daily = [cum[0]] + [max(cum[i] - cum[i - 1], 0) for i in range(1, len(cum))]
    first = next((jdates[i] for i, c in enumerate(cum) if c > 0), None)
    for i in range(len(cum)):
        if jdates[i] > END:
            break
        m = sum(daily[max(0, i - 6):i + 1]) / 7 / pop * 1e6
        if m >= THR:
            return first, jdates[i], m
    return first, None, None


out = []
for iso, lab in labels.items():
    loc, pop = meta[iso]
    s = sorted(proj[iso])
    o_first = s[0][0]
    o_red = next((d for d, v in s if v is not None and v >= THR and d <= END), None)
    o_val = next((v for d, v in s if d == o_red), None)
    # spike check on the WHO weekly series: weeks around the OWID RED week
    w = who.get(loc, {})
    nxt = [w.get(o_red + timedelta(days=7 * k)) for k in (1, 2)] if o_red else []
    nxt_m = [round(x / 7 / pop * 1e6, 1) if x is not None else None for x in nxt]
    isolated = bool(o_red) and all(x is not None and x < THR for x in nxt_m)
    cum, how = jhu_series(loc)
    j_first = j_red = j_val = None
    if cum is not None:
        j_first, j_red, j_val = red_day(cum, pop)
    diff = (j_red - o_red).days if (o_red and j_red) else None
    out.append({"iso_code": iso, "location": loc, "population": int(pop),
                "status_label": lab["status"], "owid_first_case": o_first, "owid_RED": o_red,
                "owid_value": o_val, "who_next_2_weeks_per_million": nxt_m,
                "owid_RED_isolated_spike": isolated, "jhu_match": how,
                "jhu_first_case": j_first, "jhu_RED": j_red,
                "jhu_value": round(j_val, 1) if j_val else None, "diff_days_jhu_minus_owid": diff})

with open(OUT, "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=list(out[0]))
    wr.writeheader()
    wr.writerows(out)
print("written", len(out))


# ---------------- details for the discordant countries
def jhu7(cum, pop):
    daily = [cum[0]] + [max(cum[i] - cum[i - 1], 0) for i in range(1, len(cum))]
    return {jdates[i]: sum(daily[max(0, i - 6):i + 1]) / 7 / pop * 1e6 for i in range(len(cum))}


def at(series, d, tol=6):
    for k in range(tol + 1):
        if d - timedelta(days=k) in series:
            return series[d - timedelta(days=k)]
    return None


if len(sys.argv) > 5:
    lines = []
    for o in out:
        diff = o["diff_days_jhu_minus_owid"]
        disc = (diff is not None and abs(diff) > 30) or (bool(o["owid_RED"]) != bool(o["jhu_RED"]))
        if not disc:
            continue
        loc, pop = meta[o["iso_code"]]
        cum, _ = jhu_series(loc)
        j = jhu7(cum, pop) if cum else {}
        w = {d: v / 7 / pop * 1e6 for d, v in who.get(loc, {}).items()}
        jm = max((v for d, v in j.items() if d <= END), default=None)
        wm = max((v for d, v in w.items() if d <= END), default=None)
        row = {"iso_code": o["iso_code"], "location": loc, "pop": int(pop),
               "owid_RED": o["owid_RED"], "jhu_RED": o["jhu_RED"], "diff": diff,
               "jhu_at_owidRED": round(at(j, o["owid_RED"]), 1) if o["owid_RED"] and j else None,
               "who_at_jhuRED": round(at(w, o["jhu_RED"]), 1) if o["jhu_RED"] and at(w, o["jhu_RED"]) is not None else None,
               "jhu_max": round(jm, 1) if jm else None, "who_max": round(wm, 1) if wm else None}
        if o["jhu_RED"] and j:
            row["jhu_next_2w"] = [round(at(j, o["jhu_RED"] + timedelta(days=7 * k)), 1) for k in (1, 2)]
            # cases in the week that triggered RED
            row["jhu_cases_RED_week"] = round(at(j, o["jhu_RED"]) * 7 * pop / 1e6)
        if o["owid_RED"]:
            row["who_cases_RED_week"] = round((o["owid_value"] or 0) * 7 * pop / 1e6)
            row["who_next_2w"] = o["who_next_2_weeks_per_million"]
        lines.append(row)
    keys = sorted({k for r in lines for k in r}, key=lambda k: list(lines[0]).index(k) if k in lines[0] else 99)
    with open(sys.argv[5], "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(lines)
