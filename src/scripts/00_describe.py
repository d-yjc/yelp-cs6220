"""Describe the restaurant subset: splits, star drift, constant baselines, cold start, volume
and data reduction. Writes results/describe.json, report/figures/fig_*.pdf, report/records.tex."""
import json, pathlib
import duckdb, numpy as np, pandas as pd, matplotlib.pyplot as plt, matplotlib.colors as mc
from matplotlib.offsetbox import AnnotationBbox, TextArea, VPacker
from matplotlib.patheffects import withStroke
from matplotlib.ticker import FuncFormatter, PercentFormatter
from style import INK, INK2, CAT, SPLIT, STAGE, FULL, HALF  # importing style applies the rcParams

ROOT = pathlib.Path(__file__).resolve().parents[2]
D, P, FIG = ROOT / "data", ROOT / "data/parquet", ROOT / "report/figures"
VAL, TEST = "2019-09-15", "2020-11-14"  # first day of val / test; train is everything before VAL
SPLITS = ["train", "val", "test"]
FIG.mkdir(parents=True, exist_ok=True)
con = duckdb.connect()
con.execute(f"""CREATE TABLE r AS SELECT stars, date,
  CASE WHEN date < '{VAL}' THEN 'train' WHEN date < '{TEST}' THEN 'val' ELSE 'test' END split,
  rank() OVER (PARTITION BY user_id ORDER BY date) - 1 AS prior,  -- user's strictly earlier reviews
  min(date) OVER (PARTITION BY user_id) AS first_date FROM '{P}/reviews.parquet'""")

cnt = con.sql("SELECT split, stars, count(*) n FROM r GROUP BY ALL").df() \
    .pivot(index="split", columns="stars", values="n").loc[SPLITS]
share = cnt.div(cnt.sum(axis=1), axis=0)
ce = lambda n: float(-(share.loc["test"] * np.log(n / n.sum())).sum())  # constant guess, test log loss
unseen, *bins = con.sql(f"""SELECT avg((first_date >= '{TEST}')::INT), avg((prior = 0)::INT),
  avg((prior BETWEEN 1 AND 4)::INT), avg((prior >= 5)::INT) FROM r WHERE split = 'test'""").fetchall()[0]
month = con.sql("SELECT date_trunc('month', date) m, count(*) n FROM r GROUP BY 1 ORDER BY 1").df().set_index("m").n
year = month.groupby(month.index.year).sum()
first, last = con.sql("SELECT min(date)::DATE::VARCHAR, max(date)::DATE::VARCHAR FROM r").fetchall()[0]


# Raw JSON, streamed once: JSON objects, their bytes, top-level keys, and the objects the restaurant selection
# keeps (all columns). Objects, not lines: the official release has one object per line, but the local copy used
# here (checkin, review, tip and user rewritten 2026-11-05) also holds one pretty-printed object near the top of
# each of those four files; objects() reads both layouts.
def objects(name):
    buf = b""
    with open(D / f"yelp_academic_dataset_{name}.json", "rb") as fh:
        for line in fh:
            if not buf and line.startswith(b"{") and line.rstrip().endswith(b"}"):
                yield line
                continue
            buf += line
            if line.rstrip() == b"}":
                yield buf
                buf = b""
    assert not buf.strip(), name


rest = {b for b, in con.sql(f"SELECT business_id FROM '{P}/business.parquet'").fetchall()}
reviewers = {u for u, in con.sql(f"SELECT DISTINCT user_id FROM '{P}/reviews.parquet'").fetchall()}
raw = {}
for name, key, keep in [("business", "business_id", rest), ("checkin", "business_id", rest),
                        ("review", "business_id", rest), ("tip", None, None), ("user", "user_id", reviewers)]:
    n = b = ns = bs = 0
    kb = f'"{key}":"'.encode() if key else b""
    for o in objects(name):
        if not n: keys = len(json.loads(o))
        n += 1; b += len(o)
        if keep is not None:
            i = o.index(kb) + len(kb)  # ids are 22 characters
            if o[i:i + 22].decode() in keep: ns += 1; bs += len(o)
    assert b == (D / f"yelp_academic_dataset_{name}.json").stat().st_size, name
    raw[name] = dict(records=n, bytes=b, columns=keys)
    if keep is not None: raw[name] |= dict(selected_records=ns, selected_bytes=bs)
used = ["business", "checkin", "review", "user"]  # the tip file is not used

# What 01_ingest keeps (Parquet), cross-checked against the raw selection above
kept = {k: con.sql(f"SELECT {e} FROM '{P}/{f}.parquet'").fetchall()[0][0] for k, f, e in [
    ("restaurants", "business", "count(*)"), ("reviews", "reviews", "count(*)"), ("users", "users", "count(*)"),
    ("checkin_restaurants", "checkin", "count(DISTINCT business_id)"), ("checkin_rows", "checkin", "count(*)"),
    ("reviewers", "reviews", "count(DISTINCT user_id)")]}
assert [raw[k]["selected_records"] for k in used] == [kept[k] for k in
                                                      ["restaurants", "checkin_restaurants", "reviews", "users"]]
ing = json.loads((ROOT / "results/ingest.json").read_text())
assert cnt.to_numpy().sum() == kept["reviews"] == ing["restaurant_reviews"] and raw["review"]["records"] == \
    ing["all_reviews"] and len(list(D.glob("yelp_academic_dataset_*.json"))) == len(raw)
side = ["business.parquet", "users.parquet", "checkin.parquet"]
pq = {f: (P / f).stat().st_size for f in ["reviews_full.parquet", "reviews.parquet", *side]}  # 01_ingest outputs
pq_cols = {f: len(con.sql(f"SELECT * FROM '{P}/{f}' LIMIT 0").columns) for f in pq}
of = lambda f, r: f"{pq_cols[f]} of {raw[r]['columns']}"  # Parquet columns of f / top-level keys of raw file r
js = lambda ks: [f"yelp_academic_dataset_{k}.json" for k in ks]
full, lean = ["reviews_full.parquet", *side], ["reviews.parquet", *side]
cols = [f"review {of('reviews_full.parquet', 'review')}", f"business {of('business.parquet', 'business')}",
        f"user {of('users.parquet', 'user')}"]
# Four stages; rows = reviews, bytes = the stage's files (Selection: raw bytes of the kept JSON objects);
# label = the figure's row label, note = the longer description kept in describe.json
funnel = [dict(stage=s, label=lb, note=nt, rows=r, bytes=bb, files=fs) for s, lb, nt, r, bb, fs in [
    ("Raw JSON", "all 5 files", "all 5 raw files", raw["review"]["records"], sum(f["bytes"] for f in raw.values()),
     js(raw)),
    ("Selection", "restaurant rows; the 4 files used\n(tips unused); still JSON",
     "restaurant rows only, all columns, still JSON, the 4 files used (tips unused); bytes = raw JSON bytes of the "
     "kept objects", raw["review"]["selected_records"], sum(raw[k]["selected_bytes"] for k in used), js(used)),
    ("Projection + Parquet", f"columns kept: {cols[0]},\n{cols[1]}, {cols[2]}",
     f"kept columns only: {', '.join(cols)} (review incl. text), check-in {of('checkin.parquet', 'checkin')} "
     "(one row per check-in); JSON -> Parquet", kept["reviews"], sum(pq[f] for f in full), full),
    ("Review text moved out", f"review: {of('reviews.parquet', 'review')} columns",
     "review text set aside in reviews_full.parquet, read back only to inspect errors", kept["reviews"],
     sum(pq[f] for f in lean), lean)]]
apr, feb = month["2020-04-01"], month["2020-02-01"]

out = {
    "notes": {"prior": "the user's restaurant reviews with a strictly earlier timestamp (point-in-time); "
                       "test has no same-timestamp ties, so first-review share = prior-0 bin",
              "unseen": "the user's first restaurant review is on or after the test start",
              "logloss": "natural log; constant prediction = star frequencies of the named split(s)",
              "reviews_per_year": "2022 is partial (data ends at last_review)",
              "raw_files": "records = JSON objects, not lines (the official release has one object per line; in "
                           "the local copy used here, rewritten 2026-11-05, checkin, review, tip and user also hold "
                           "one pretty-printed object each); columns = top-level keys; selected = objects of "
                           "restaurants, their reviews and check-ins, and users with a restaurant review (tips "
                           "unused)",
              "precision": "shares, ratios and log losses are stored unrounded; the report rounds them once",
              "kept_records": "rows of the Parquet files 01_ingest writes; reviewers - users = reviewers missing "
                              "from user.json; checkin_rows = one row per check-in timestamp",
              "funnel": "rows = reviews; bytes = size of the listed files, except Selection = raw JSON bytes of "
                        "the selected objects (no such file is written); x_smaller_than_prev = that stage's own "
                        "reduction"},
    "split_starts": {"val": VAL, "test": TEST}, "first_review": first, "last_review": last,
    "split_sizes": {s: int(n) for s, n in cnt.sum(axis=1).items()},
    "star_share": {s: {str(k): float(v) for k, v in share.loc[s].items()} for s in SPLITS},
    "logloss_const_on_test": {"train_freq": ce(cnt.loc["train"]), "trainval_freq": ce(cnt.loc[["train", "val"]].sum()),
                              "test_freq_entropy_lower_bound": ce(cnt.loc["test"])},
    "test_share_user_unseen_before_test": float(unseen),
    "test_share_user_first_review_pointintime": float(bins[0]),
    "test_share_by_prior_reviews_pointintime": {b: float(v) for b, v in zip(["0", "1-4", "5+"], bins)},
    "reviews_per_year": {str(y): int(n) for y, n in year.items()},
    "reviews_pct_change_2019_2020": float(year[2020] / year[2019] - 1),
    "covid_month_reviews": {"2020-02": int(feb), "2020-04": int(apr), "pct_change": float(apr / feb - 1)},
    "raw_records": {k: f["records"] for k, f in raw.items()}, "raw_files": raw,
    "raw_json_bytes_total": funnel[0]["bytes"], "kept_records": kept, "parquet_bytes": pq, "parquet_columns": pq_cols,
    "funnel": [{k: v for k, v in f.items() if k != "label"} | {
        "x_smaller_than_prev": funnel[max(i - 1, 0)]["bytes"] / f["bytes"],
        "x_smaller_than_raw": funnel[0]["bytes"] / f["bytes"]} for i, f in enumerate(funnel)],
}
(ROOT / "results/describe.json").write_text(json.dumps(out, indent=1))

# Star shares per split: ordinal blue ramp (time order), 5 stars on top, only the 5-star row labelled
halo = [withStroke(linewidth=2.5, foreground="white")]  # keeps gridlines out of the glyphs
fig, ax = plt.subplots(figsize=(HALF, 2.9))
h, gap = 0.24, 0.044  # bar thickness and surface gap between touching bars, in star rows (8.2 pt, 1.5 pt)
for i, s in enumerate(SPLITS):
    lab = f"{s}: before {VAL}" if s == "train" else f"{s}: from {VAL if s == 'val' else TEST}"
    bars = ax.barh(np.arange(1, 6) + (1 - i) * (h + gap), share.loc[s] * 100, h, color=SPLIT[s], label=lab)
    ax.bar_label(bars, ["", "", "", "", f"{share.loc[s, 5]:.1%}"], padding=3, color=INK, path_effects=halo)
ax.set_yticks(range(1, 6), ["1 star"] + [f"{k} stars" for k in range(2, 6)])
ax.set(xlim=(0, 66), xlabel="Share of the split's reviews")
ax.xaxis.set_major_formatter(PercentFormatter(decimals=0))
ax.grid(False), ax.grid(True, axis="x"), ax.tick_params(axis="x", length=0)
ax.spines.left.set_visible(True), ax.spines.bottom.set_visible(False)
ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="none", framealpha=1, borderpad=0.2)
fig.savefig(FIG / "fig_stars_by_split.pdf")

# Restaurant reviews per month, split boundaries as reference lines (under the data line)
end = month.index[-1]
partial = pd.Timestamp(last).day < end.days_in_month  # data stop inside the last month
m = month.iloc[:-1] if partial else month
mid = pd.Timedelta(days=14)  # plot each month at its middle
fill = mc.to_hex([0.9 + 0.1 * c for c in mc.to_rgb(CAT[0])])  # the 10% wash flattened on white: label box only
fig, ax = plt.subplots(figsize=(FULL, 2.2))
ax.fill_between(m.index + mid, m, color=CAT[0], alpha=0.1, lw=0)  # translucent: the gridlines show through
ax.plot(m.index + mid, m, color=CAT[0])
lo = m.loc["2020"].idxmin()
ax.plot(lo + mid, m[lo], "o", ms=6, color=CAT[0], mec="white", mew=1.5)
# label right next to the dot; its box, in the fill's colour, cuts the train/val line behind the text
ax.annotate(f"COVID-19: {m[lo] / 1e3:.1f}K reviews in {lo:%b %Y}", (lo + mid, m[lo]), xytext=(-6, 0),
            textcoords="offset points", ha="right", va="center",
            bbox=dict(fc=fill, ec="none", pad=1))
for d in (VAL, TEST):
    ax.axvline(pd.Timestamp(d), color=INK2, lw=1.1, ls=(0, (4, 2.7)), zorder=1.5)
for d, s, dx, ha in [(VAL, "train", -4, "right"), (VAL, "val", 4, "left"), (TEST, "test", 4, "left")]:
    ax.annotate(s, (pd.Timestamp(d), 1), xycoords=("data", "axes fraction"), xytext=(dx, -1),
                textcoords="offset points", ha=ha, va="top", color=INK2)
ticks = [pd.Timestamp(f"{y}-01-01") for y in range(2006, 2019, 2)] + [pd.Timestamp(VAL), pd.Timestamp(TEST)]
ax.set_xticks(ticks, [f"{t.year}" if t.day == 1 else f"{t:%b} {t.day}\n{t.year}" for t in ticks])
ax.set(xlim=(pd.Timestamp("2005-01-01"), pd.Timestamp(last)), ylim=(0, 7e4), ylabel="Reviews per month")
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1e3:.0f}K" if v else "0"))
if partial:
    ax.text(0.005, 0.97, f"{end:%b %Y} not shown: partial month (data end {last})", transform=ax.transAxes,
            va="top", size=7, color=INK2)
fig.savefig(FIG / "fig_reviews_per_month.pdf")

# Data-reduction funnel, 4 stages: rows and bytes as two panels (one scale each), every bar labelled;
# stage names (ink) over what the stage does (secondary ink) as row labels
fig, axs = plt.subplots(1, 2, figsize=(FULL, 2.3), sharey=True)
y = np.arange(len(funnel))[::-1]
for ax, key, div, fmt, title in [(axs[0], "rows", 1e6, "{:.2f}M", "Reviews"),
                                 (axs[1], "bytes", 1e9, "{:.2f} GB", "Data size")]:
    v = [f[key] / div for f in funnel]
    ax.bar_label(ax.barh(y, v, 0.42, color=STAGE), [fmt.format(b) for b in v], padding=3, color=INK)
    ax.set(title=title, xlim=(0, max(v) * 1.25)), ax.xaxis.set_visible(False), ax.grid(False)
    ax.spines.left.set_visible(True), ax.spines.bottom.set_visible(False)
axs[0].set_yticks(y, [""] * len(y))
for yy, f in zip(y, funnel):
    lab = VPacker(children=[TextArea(f["stage"], textprops=dict(color=INK, size=7.5)),
                            TextArea(f["label"], textprops=dict(color=INK2, size=7, ma="right"))],
                  align="right", pad=0, sep=1.5)
    axs[0].add_artist(AnnotationBbox(lab, (0, yy), xybox=(-6, 0), boxcoords="offset points", box_alignment=(1, 0.5),
                                     frameon=False, annotation_clip=False))
fig.savefig(FIG / "fig_reduction_funnel.pdf")


# Sample records (raw JSON, truncated): the first restaurant review, its business and its user
def find(name, test):  # first raw JSON object that passes `test`
    return json.loads(next(o for o in objects(name) if test(o)))


def record(d, keys, sub):  # chosen keys (dict values: only the `sub` keys), long strings cut, < 90 chars
    cut = lambda s, w: s if len(s) <= w else s[:s.rfind(" ", 0, w)] + " ..."  # at a word break; review text longer
    val = lambda k: ("{" + ", ".join(f'"{a}":{json.dumps(d[k][a])}' for a in sub[k]) + ", ...}" if k in sub
                     else json.dumps(cut(d[k], 75 if k == "text" else 70) if isinstance(d[k], str) else d[k]))
    lines = ["{"]
    for it in [f'"{k}":{val(k)}' for k in keys] + ["..."] * (len(keys) < len(d)):
        if len(lines[-1]) + len(it) > 86: lines[-1] += ","; lines.append(" " + it)
        else: lines[-1] += (", " if len(lines[-1]) > 1 else "") + it
    return "\n".join(lines) + "}"


rv = find("review", lambda o: json.loads(o)["business_id"] in rest)
bz = find("business", lambda o: b'"business_id":"%s"' % rv["business_id"].encode() in o[:60])  # the first key
us = find("user", lambda o: b'"user_id":"%s"' % rv["user_id"].encode() in o[:60])
tex = ["% Generated by src/scripts/00_describe.py. Uses the `record` env defined in report.tex."]
for name, d, keys, sub in [
        ("review", rv, ["review_id", "user_id", "business_id", "stars", "useful", "funny", "cool", "text", "date"], {}),
        ("business", bz, ["business_id", "name", "city", "state", "latitude", "longitude", "stars", "review_count",
                          "is_open", "attributes", "categories", "hours"],
         {"attributes": ["RestaurantsPriceRange2", "NoiseLevel"], "hours": ["Monday"]}),
        ("user", us, ["user_id", "name", "review_count", "yelping_since", "useful", "funny", "cool", "elite",
                      "friends", "fans", "average_stars", "compliment_hot"], {})]:
    tex += [("\\smallskip" if name == "review" else "") + f"\\noindent\\texttt{{{name}}}",
            "\\begin{record}", record(d, keys, sub), "\\end{record}"]
assert max(len(line) for t in tex for line in t.splitlines()) < 90
(ROOT / "report/records.tex").write_text("\n".join(tex) + "\n")

print(json.dumps({k: out[k] for k in ["split_sizes", "logloss_const_on_test", "test_share_user_unseen_before_test",
                                      "test_share_by_prior_reviews_pointintime", "reviews_pct_change_2019_2020"]}))
print({s: f"{share.loc[s, 5]:.1%}" for s in SPLITS}, "\nraw", out["raw_records"], "\nkept", kept)
for f in out["funnel"]:
    print(f"{f['stage']:<22} {f['rows']:>9,} reviews {f['bytes']:>14,} B  /{f['x_smaller_than_prev']:.2f} (step)  "
          f"/{f['x_smaller_than_raw']:.2f} (vs raw)")
