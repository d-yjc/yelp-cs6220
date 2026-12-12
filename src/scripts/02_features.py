"""Leak-free features for predicting the stars (1-5) user u gives restaurant r at time t.

Every history feature of a review at time t uses only reviews / check-ins strictly before t
(rows with the same timestamp are excluded). Counts are log1p'd; nothing is standardized here.
Writes data/parquet/features_{train,val,test}.parquet and results/feature_groups.json.
"""
import duckdb, json, pathlib, re, time
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
P = ROOT / "data/parquet"
TRAIN_END, VAL_END = "2019-09-15", "2020-11-14"
SIZES = {"train": 3778168, "val": 473691, "test": 472612}
K = 3                          # pseudo-count shrinking user x restaurant means toward the user's mean
MIN_TAG, MIN_STATE = 500, 100  # restaurants needed for a tag column / for an own state column
ATTRS = {"NoiseLevel": ["quiet", "average", "loud", "very_loud"], "Alcohol": ["none", "beer_and_wine", "full_bar"],
         "RestaurantsTakeOut": None, "RestaurantsDelivery": None, "OutdoorSeating": None,  # None = boolean
         "GoodForKids": None, "RestaurantsReservations": None}
T0 = time.time()
def lap(msg): print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)

con = duckdb.connect()
con.execute(f"SET memory_limit='10GB'; SET threads=8; SET preserve_insertion_order=false; "
            f"SET temp_directory='{ROOT}/data/duckdb_tmp'")

# Restaurants. Tags: split on ',' (re-joining the two category names that contain a comma) and drop
# 'Restaurants', which every business has (it would make "shares a category" always true).
# Attributes: "u'average'" / "'average'" -> 'average'; 'None' -> NULL.
con.execute(r"CREATE MACRO attr(x) AS nullif(regexp_replace(x, '^u?''(.*)''$', '\1'), 'None')")
con.execute(f"""CREATE TABLE biz AS SELECT business_id, state, latitude lat, longitude lon,
  list_filter(list_distinct(list_transform(string_split(replace(replace(categories, 'Beer, Wine', 'Beer & Wine'),
    'Books, Mags, Music', 'Books & Mags & Music'), ','), lambda x: trim(x))), lambda x: x <> 'Restaurants') tags,
  nullif(regexp_extract(attributes.RestaurantsPriceRange2, '[1-4]'), '')::INT price,
  {', '.join(f'attr(attributes.{a}) {a}' for a in ATTRS)}
  FROM '{P}/business.parquet'""")
con.execute(f"""CREATE TABLE ev AS SELECT row_number() OVER () rid, r.review_id, r.user_id, r.date, r.stars::INT stars, b.*
  FROM '{P}/reviews.parquet' r JOIN biz b USING (business_id)""")
assert con.execute("SELECT count(*) FROM ev").fetchone()[0] == sum(SIZES.values())
lap("restaurants parsed, reviews joined")

# User history: self-join each review with the same user's strictly earlier reviews (81M pairs).
# Category match = past restaurant shares at least one tag with r (each past review counted once).
con.execute("""CREATE TABLE uh AS SELECT i.rid, count(*) u_n, sum(j.stars) u_sum, sum(j.stars * j.stars) u_sq,
  count(*) FILTER (WHERE j.stars = 1) u_n1, count(*) FILTER (WHERE j.stars = 5) u_n5, avg(j.lat) u_lat, avg(j.lon) u_lon,
  count(*) FILTER (WHERE list_has_any(i.tags, j.tags)) c_n, sum(j.stars) FILTER (WHERE list_has_any(i.tags, j.tags)) c_sum,
  count(*) FILTER (WHERE i.price = j.price) p_n, sum(j.stars) FILTER (WHERE i.price = j.price) p_sum
  FROM ev i JOIN ev j ON i.user_id = j.user_id AND j.date < i.date GROUP BY i.rid""")
lap("user + user x restaurant history (self-join)")

# Restaurant history: running sums over earlier timestamps (EXCLUDE GROUP drops same-timestamp peers).
con.execute("""CREATE TABLE rh AS SELECT rid, count(*) OVER w r_n, sum(stars) OVER w r_sum, sum(stars * stars) OVER w r_sq
  FROM ev WINDOW w AS (PARTITION BY business_id ORDER BY date RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW EXCLUDE GROUP)""")
# Check-ins: cumulative count (peers included) at the last check-in strictly before t.
con.execute(f"""CREATE TABLE ck AS SELECT e.rid, coalesce(c.n, 0) r_ck FROM ev e ASOF LEFT JOIN
  (SELECT business_id, ts, count(*) OVER (PARTITION BY business_id ORDER BY ts) n FROM '{P}/checkin.parquet') c
  ON e.business_id = c.business_id AND e.date > c.ts""")
lap("restaurant history (windows) + check-ins (asof)")

# One row per review with raw history aggregates; the raw elite string stores 2020 as '20,20'.
con.execute(f"""CREATE TABLE raw AS SELECT e.* EXCLUDE (rid, lat, lon),
  coalesce(u_n, 0) u_n, coalesce(u_sum, 0) u_sum, coalesce(u_sq, 0) u_sq, coalesce(u_n1, 0) u_n1, coalesce(u_n5, 0) u_n5,
  coalesce(c_n, 0) c_n, coalesce(c_sum, 0) c_sum, coalesce(p_n, 0) p_n, coalesce(p_sum, 0) p_sum,
  r_n, coalesce(r_sum, 0) r_sum, coalesce(r_sq, 0) r_sq, r_ck,
  2 * 6371 * asin(sqrt(pow(sin(radians(u_lat - e.lat) / 2), 2)
    + cos(radians(e.lat)) * cos(radians(u_lat)) * pow(sin(radians(u_lon - e.lon) / 2), 2))) dist_km,
  greatest(0, coalesce(epoch(e.date) - epoch(us.yelping_since), 0) / 31557600) u_years,
  coalesce(len(list_filter(us.elite, lambda y: y < year(e.date))), 0) u_elite_n
  FROM ev e LEFT JOIN uh USING (rid) JOIN rh USING (rid) JOIN ck USING (rid)
  LEFT JOIN (SELECT user_id, yelping_since, list_distinct(list_transform(list_filter(string_split(elite, ','),
    lambda x: x <> ''), lambda x: if(x = '20', 2020, x::INT))) elite FROM '{P}/users.parquet') us USING (user_id)""")
# Imputation constants from train only.
con.execute(f"""CREATE TABLE g AS SELECT avg(stars) gm, avg((stars = 1)::INT) g1, avg((stars = 5)::INT) g5,
  avg(ln(1 + dist_km)) gd FROM raw WHERE date < '{TRAIN_END}'""")
lap("raw table + train imputation constants")

tags = [t for t, in con.execute(f"SELECT t FROM (SELECT unnest(tags) t FROM biz) GROUP BY t HAVING count(*) >= {MIN_TAG} ORDER BY count(*) DESC, t").fetchall()]
states = [s for s, in con.execute(f"SELECT state FROM biz GROUP BY state HAVING count(*) >= {MIN_STATE} ORDER BY count(*) DESC, state").fetchall()]
slug = lambda t: re.sub(r"[^a-z0-9]+", "_", t.lower()).strip("_")
q = lambda s: "'" + s.replace("'", "''") + "'"
mean = lambda s, n, imp: f"coalesce({s} / nullif({n}, 0), {imp})"        # x/0 is inf in duckdb, so nullif
std = lambda s, sq, n: f"coalesce(sqrt({n} * {sq} - {s} * {s}) / nullif({n}, 0), 0)"  # population std, exact ints
UM = mean("u_sum", "u_n", "gm")
F = {"user": {"u_log_n": "ln(1 + u_n)", "u_mean": UM, "u_std": std("u_sum", "u_sq", "u_n"),
              "u_p1": mean("u_n1", "u_n", "g1"), "u_p5": mean("u_n5", "u_n", "g5"),
              "u_years": "u_years", "u_elite_n": "u_elite_n", "u_no_hist": "(u_n = 0)::TINYINT"},
     "restaurant": {"r_log_n": "ln(1 + r_n)", "r_mean": mean("r_sum", "r_n", "gm"), "r_std": std("r_sum", "r_sq", "r_n"),
                    "r_log_checkins": "ln(1 + r_ck)", "r_no_hist": "(r_n = 0)::TINYINT",
                    **{f"r_price_{k}": f"coalesce(price = {k}, false)::TINYINT" for k in range(1, 5)},
                    "r_price_na": "(price IS NULL)::TINYINT"},
     "user_x_restaurant": {"ux_cat_mean": f"(c_sum + {K} * {UM}) / (c_n + {K})", "ux_cat_log_n": "ln(1 + c_n)",
                           "ux_price_mean": f"(p_sum + {K} * {UM}) / (p_n + {K})", "ux_price_log_n": "ln(1 + p_n)",
                           # no-history distance flag omitted: identical to u_no_hist
                           "ux_log_dist": "coalesce(ln(1 + dist_km), gd)"}}
for a, levels in ATTRS.items():
    for v in levels or ["True"]:
        F["restaurant"][f"r_{a}_{v}" if levels else f"r_{a}"] = f"coalesce({a} = {q(v)}, false)::TINYINT"
    F["restaurant"][f"r_{a}_na"] = f"({a} IS NULL)::TINYINT"
F["restaurant"].update({f"r_state_{s}": f"(state = {q(s)})::TINYINT" for s in states})
F["restaurant"]["r_state_OTHER"] = f"(state NOT IN ({', '.join(map(q, states))}))::TINYINT"
F["restaurant"].update({f"r_tag_{slug(t)}": f"list_contains(tags, {q(t)})::TINYINT" for t in tags})
assert len({c for g in F.values() for c in g}) == sum(map(len, F.values()))

cols = ",\n  ".join(f"{e} AS {c}" for g in F.values() for c, e in g.items())
for split, cond in [("train", f"date < '{TRAIN_END}'"), ("val", f"date >= '{TRAIN_END}' AND date < '{VAL_END}'"),
                    ("test", f"date >= '{VAL_END}'")]:
    con.execute(f"""COPY (SELECT review_id, user_id, business_id, date, stars, u_n AS user_prior_count, tags,
      {cols} FROM raw, g WHERE {cond} ORDER BY date, review_id) TO '{P}/features_{split}.parquet'""")
    n = con.execute(f"SELECT count(*) FROM '{P}/features_{split}.parquet'").fetchone()[0]
    assert n == SIZES[split], (split, n, SIZES[split])
    lap(f"wrote features_{split}.parquet: {n:,} rows")
json.dump({g: list(c) for g, c in F.items()}, open(ROOT / "results/feature_groups.json", "w"), indent=1)
print({g: len(c) for g, c in F.items()}, "total features:", sum(map(len, F.values())))
print("train constants (mean stars, share 1, share 5, mean log1p km):", con.execute("SELECT * FROM g").fetchone())
nulls = con.execute(f"SELECT {' + '.join(f'count(*) - count({c})' for g in F.values() for c in g)} FROM '{P}/features_*.parquet'").fetchone()[0]
assert nulls == 0, nulls

# Self-check: recompute history features naively in pandas for 200 random val reviews, plus val
# reviews whose user or restaurant has another review at the exact same timestamp (tie handling).
CHK = ["u_log_n", "u_mean", "r_log_n", "r_mean", "ux_cat_log_n", "ux_cat_mean", "r_log_checkins"]
V = f"(SELECT review_id, user_id, business_id, date, user_prior_count, {', '.join(CHK)} FROM '{P}/features_val.parquet')"
s = con.execute(f"""(SELECT * FROM {V} ORDER BY hash(review_id) LIMIT 200)
  UNION ALL (SELECT * FROM {V} SEMI JOIN (SELECT user_id, date FROM ev GROUP BY ALL HAVING count(*) > 1) USING (user_id, date) LIMIT 10)
  UNION ALL (SELECT * FROM {V} SEMI JOIN (SELECT business_id, date FROM ev GROUP BY ALL HAVING count(*) > 1) USING (business_id, date) LIMIT 10)""").df()
con.register("s", s)
h = con.execute(f"""SELECT r.user_id, r.business_id, r.date, r.stars, b.categories FROM '{P}/reviews.parquet' r
  JOIN '{P}/business.parquet' b USING (business_id) WHERE r.user_id IN (SELECT user_id FROM s) OR r.business_id IN (SELECT business_id FROM s)""").df()
ck = con.execute(f"SELECT business_id, ts FROM '{P}/checkin.parquet' WHERE business_id IN (SELECT business_id FROM s)").df()
cats = dict(con.execute(f"SELECT business_id, categories FROM '{P}/business.parquet'").fetchall())
gm = con.execute("SELECT gm FROM g").fetchone()[0]
tagset = lambda c: {t.strip() for t in c.replace("Beer, Wine", "Beer & Wine").replace("Books, Mags, Music", "Books & Mags & Music").split(",")} - {"Restaurants"}
for x in s.itertuples(index=False):
    u = h[(h.user_id == x.user_id) & (h.date < x.date)]
    r = h[(h.business_id == x.business_id) & (h.date < x.date)]
    um = u.stars.mean() if len(u) else gm
    m = np.array([bool(tagset(c) & tagset(cats[x.business_id])) for c in u["categories"]], dtype=bool)
    want = {"user_prior_count": len(u), "u_log_n": np.log1p(len(u)), "u_mean": um,
            "r_log_n": np.log1p(len(r)), "r_mean": r.stars.mean() if len(r) else gm,
            "ux_cat_log_n": np.log1p(m.sum()), "ux_cat_mean": (u.stars.to_numpy()[m].sum() + K * um) / (m.sum() + K),
            "r_log_checkins": np.log1p(((ck.business_id == x.business_id) & (ck.ts < x.date)).sum())}
    for k, v in want.items():
        assert abs(getattr(x, k) - v) < 1e-6, (x.review_id, k, getattr(x, k), v)
lap(f"self-check passed on {len(s)} val reviews ({(s.user_prior_count > 0).sum()} with user history)")
