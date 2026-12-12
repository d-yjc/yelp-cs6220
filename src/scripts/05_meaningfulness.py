"""Are the predictions meaningful? Evidence on the test set (proposal 4(c)). Run after 04_model.py.
1. Confusion matrix (row %), predicted vs true star shares, and why argmax rarely says 2-4 stars.
2. Quality per group of test reviews, model vs the user x restaurant mean (combination) baseline.
3. One-vs-rest calibration per star (10 equal-count bins) and expected calibration error (ECE).
4. Confidently wrong reviews (max P >= 0.6 and |argmax - true| >= 3): count, share, 6 random examples.
5. Drift: val vs test metrics and star shares.
Writes results/{meaningfulness.json, groups.csv, confident_wrong.json}, report/examples.tex and
report/figures/fig_{confusion, groups, calibration}.pdf."""
import json, pickle, re, sys, unicodedata
import duckdb, numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from common import FIG, GROUPS, P, RES, ROOT, SEED, STARS, TEST, metrics
from style import AXIS, BLUE, CAT, FULL, HALF, INK, INK2  # importing style applies the rcParams

PC, S = [f"p{k}" for k in STARS], np.array(STARS)
CONF, FAR, N_EX, SNIP, BINS, TOP_STATES = 0.6, 3, 6, 220, 10, 8
PRICE = ["r_price_1", "r_price_2", "r_price_3", "r_price_4", "r_price_na"]

# One note per sampled review: (phrase the excerpt starts at, or None for the start; what the model
# could not know). Written by reading each full text. Keyed by review_id, so a re-run that draws other
# reviews prints their full texts, marks the missing notes and exits non-zero instead of attaching wrong
# ones. {field}s are filled from the example's computed fields, so no number in a note is typed by hand.
# "User before" / "no earlier review" = none in this dataset; the Yelp profile (user.json) is not a model
# input and can count this review, later reviews and reviews outside the data, so it is quoted only as context
# the model could not see.
NOTES = {
    "dJClh1-3GqfDKQJiSAPhXA": ("Our main course", "One overcrowded night. Restaurant history gives no hint; the "
                                                  "user's only a weak one ({user_prior_1star_count} of "
                                                  "{user_prior_count} past reviews 1-star)."),
    "D6OI5mObwe16rRcQOjF4Rg": (None, "A regular with no earlier review in the data. Unseen Yelp profile, incl. this "
                                     "review and reviews outside the data: {user_profile_review_count} reviews, mean "
                                     "{user_profile_average_stars:.2f}."),
    "CektGJTWXRRbNweS-nZFgA": ("The server then", "The server refused a fourth glass of champagne at a highly rated "
                                                  "restaurant; the meal itself was enjoyed."),
    "rGaLeo464za6Om9VeaHH-Q": (None, "Partly knowable ({user_prior_1star_count} of {user_prior_count} past reviews "
                                     "1-star), but the model under-reacts to user history. The overcharge is unseen."),
    "twseOratXq9oP2aq0rwdew": (None, "An order mix-up at pickup (wrong name, wrong pizza): a single service failure."),
    "kPDGEVPMHJn2f7FvcrMsYw": (None, "The {true_stars} stars are for a counter worker's manner and foam cups; food and "
                                     "decor are praised."),
}


def probs(df):
    """p1..p5 as float64 with rows renormalized (float32 rows miss summing to 1 by ~1e-7)."""
    p = df[PC].to_numpy(np.float64)
    return p / p.sum(1, keepdims=True)


def entropy(share):
    """Entropy (nats) of a star mix = log loss of predicting that mix for every review of it."""
    s = np.asarray(share, np.float64)
    return float(-(s[s > 0] * np.log(s[s > 0])).sum())


def reliability(p, hit):
    """BINS equal-count bins of p (ties broken by row order): mean p, observed share, rows per bin, ECE."""
    b = np.empty(len(p), np.int64)
    b[np.argsort(p, kind="stable")] = np.arange(len(p)) * BINS // len(p)
    cnt = np.bincount(b, minlength=BINS)
    mp, obs = np.bincount(b, p) / cnt, np.bincount(b, hit) / cnt
    return mp, obs, cnt, float(cnt @ np.abs(mp - obs) / len(p))


def snippet(text, anchor=None):
    """At most SNIP characters of the whitespace-normalized text, from `anchor` on, cut at a word.
    A line break after a line without end punctuation becomes ' / ' so list-like reviews stay readable."""
    t = " ".join(re.sub(r"(?<=[^.!?\s])[ \t]*\n\s*", " / ", text).split())
    i = t.find(anchor) if anchor else 0
    assert i >= 0, anchor
    s = ("… " if i else "") + t[i:]
    return s if len(s) <= SNIP else s[:SNIP - 1].rsplit(" ", 1)[0].rstrip(",;:") + "…"


TEX = {"&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
       "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "\\": r"\textbackslash{}",
       "<": r"\textless{}", ">": r"\textgreater{}", "|": r"\textbar{}",  # OT1 has no < > | glyphs
       "‘": "`", "’": "'", "“": "``", "”": "''", "–": "--", "—": "---", "…": r"\ldots{}", "\u00a0": " "}


def tex(s):
    """Plain text -> LaTeX-safe ASCII: specials escaped, typographic quotes/dashes mapped, accents
    dropped (é -> e), anything else non-ASCII (emoji) removed; straight double quotes alternate `` ''."""
    out, opened = [], False
    for c in s:
        if c == '"':
            out.append("''" if opened else "``")
            opened = not opened
        elif c in TEX:
            out.append(TEX[c])
        elif c.isascii():
            out.append(c)
        else:
            out.append("".join(d for d in unicodedata.normalize("NFKD", c) if d.isascii()))
    return "".join(out)


# Load: predictions and features share the features_test row order -------------------------------
ft = pd.read_parquet(P / "features_test.parquet", columns=["review_id", "business_id", "date", "stars",
                     "user_prior_count", "u_mean", "u_p1", "u_years", "r_log_n", "r_mean", "r_no_hist", *PRICE])
pred, base = pd.read_parquet(RES / "test_pred.parquet"), pd.read_parquet(RES / "test_pred_baseline.parquet")
assert (pred.review_id.to_numpy() == ft.review_id.to_numpy()).all()
assert (base.review_id.to_numpy() == ft.review_id.to_numpy()).all()
assert (pred.stars.to_numpy() == ft.stars.to_numpy()).all()
y, Pm, Pb, n = ft.stars.to_numpy(), probs(pred), probs(base), len(ft)
del pred, base
mj = json.loads((RES / "model.json").read_text())
bj = json.loads((RES / "baselines.json").read_text())["combination"]
out = {"notes": {
    "split": f"test = reviews from {TEST} on (n = {n:,}); model = final softmax regression (fit on train + val)",
    "baseline": "combination baseline = star frequencies per user-mean bin x restaurant-mean bin (fit on train + val)",
    "metrics": "log loss in nats; accuracy of argmax; MAE of the median star of P (as in model.json)",
    "expected_stars": "sum_k k * P(k) per review",
    "prior_counts": "point-in-time: reviews strictly before the review's timestamp (user: restaurant reviews only)",
    "ece": f"one-vs-rest per star; {BINS} equal-count bins of P(star); "
           "sum over bins of (rows/n) * |mean P - observed share|",
    "star_mix_entropy": "entropy of the group's own true-star mix = log loss of predicting that mix for every "
                        "review of the group (an oracle constant; lower = easier group)"}}

# 1. Confusion matrix and the argmax effect ---------------------------------------------------------
mm, mb = metrics(y, Pm), metrics(y, Pb)
assert abs(mm["logloss"] - mj["final"]["test"]["logloss"]) < 1e-9  # same predictions as 03 / 04 scored
assert abs(mb["logloss"] - bj["test"]["logloss"]) < 1e-9
cm = np.array(mm["confusion"])
row_pct = cm / cm.sum(1, keepdims=True)
true_share, argmax_share = cm.sum(1) / n, cm.sum(0) / n
E_m, E_b = Pm @ S, Pb @ S
soft = np.array([Pm[y == k].mean(0) for k in STARS])  # mean predicted distribution per true star
by_true = {str(k): {"n": int(cm[i].sum()), "share_of_test": true_share[i], "recall_model": mm["recall"][str(k)],
                    "mean_p_of_true_star_model": soft[i, i],
                    "mean_p_of_true_star_baseline": Pb[y == k, i].mean(),
                    "mean_p_of_this_star_over_all_reviews_model": Pm[:, i].mean(),
                    "lift_mean_p_true_star_vs_all_reviews_model": soft[i, i] / Pm[:, i].mean(),
                    "mean_p5_model": soft[i, 4], "mean_expected_stars_model": E_m[y == k].mean(),
                    "mean_expected_stars_baseline": E_b[y == k].mean()} for i, k in enumerate(STARS)}
out["confusion"] = {
    "rows": "true stars 1..5", "columns": "argmax predicted stars 1..5", "counts": cm.tolist(),
    "row_share": row_pct.tolist(), "recall_by_true_stars": mm["recall"], "accuracy": mm["accuracy"],
    "true_star_share": dict(zip(map(str, STARS), true_share)),
    "argmax_predicted_share": dict(zip(map(str, STARS), argmax_share)),
    "mean_predicted_probability_model": dict(zip(map(str, STARS), Pm.mean(0))),
    "mean_predicted_probability_baseline": dict(zip(map(str, STARS), Pb.mean(0))),
    "mean_predicted_distribution_by_true_stars": soft.tolist(),
    "by_true_stars": by_true,
    "expected_stars_spread_5_minus_1_model": E_m[y == 5].mean() - E_m[y == 1].mean(),
    "expected_stars_spread_5_minus_1_baseline": E_b[y == 5].mean() - E_b[y == 1].mean(),
    "argmax_effect": f"5 stars is the majority ({true_share[4]:.1%} of test) and the model puts on average "
                     f"{Pm[:, 4].mean():.3f} on it. On true 2/3/4-star reviews the mean P of the true star is "
                     f"{soft[1, 1]:.3f}/{soft[2, 2]:.3f}/{soft[3, 3]:.3f} ({soft[1, 1] / Pm[:, 1].mean():.2f}/"
                     f"{soft[2, 2] / Pm[:, 2].mean():.2f}/{soft[3, 3] / Pm[:, 3].mean():.2f} x its mean over all "
                     f"reviews) while mean P(5) is {soft[1, 4]:.3f}/{soft[2, 4]:.3f}/{soft[3, 4]:.3f}: the right "
                     "stars gain probability but rarely become the largest. Log loss scores the whole distribution, "
                     "argmax only its mode."}

# 2. Per-group quality --------------------------------------------------------------------------------
u = ft.user_prior_count.to_numpy()
r_n = np.rint(np.expm1(ft.r_log_n.to_numpy())).astype(np.int64)  # raw restaurant prior count
assert ((r_n == 0) == (ft.r_no_hist.to_numpy() == 1)).all()
price = ft[PRICE].to_numpy()
assert (price.sum(1) == 1).all()
state = ft.business_id.map(pd.read_parquet(P / "business.parquet", columns=["business_id", "state"])
                           .set_index("business_id").state)
top = list(state.value_counts().index[:TOP_STATES])  # value_counts sorts by count, descending
GROUPINGS = {  # name -> (group label per review, groups in display order)
    "user_prior_reviews": (np.select([u == 0, u <= 4], ["0", "1-4"], "5+"), ["0", "1-4", "5+"]),
    "true_stars": (y.astype(str), [str(k) for k in STARS]),
    "restaurant_prior_reviews": (np.select([r_n == 0, r_n <= 9, r_n <= 99], ["0", "1-9", "10-99"], "100+"),
                                 ["0", "1-9", "10-99", "100+"]),
    "price_range": (np.array(["1", "2", "3", "4", "unknown"])[price.argmax(1)], ["1", "2", "3", "4", "unknown"]),
    "state": (np.where(state.isin(top), state, "Other"), [*top, "Other"])}
rows, gjson = [], {}
for g, (lab, order) in GROUPINGS.items():
    gjson[g] = {}
    for v in order:
        m = lab == v
        a, b = metrics(y[m], Pm[m]), metrics(y[m], Pb[m])
        rows.append(dict(grouping=g, group=v, n=int(m.sum()), share=m.mean(), model_logloss=a["logloss"],
                         base_logloss=b["logloss"], model_acc=a["accuracy"], base_acc=b["accuracy"],
                         model_mae=a["mae"], base_mae=b["mae"]))
        gjson[g][v] = {**{c: x for c, x in rows[-1].items() if c not in ("grouping", "group")},
                       "model_minus_base_logloss": a["logloss"] - b["logloss"],
                       "model_minus_base_mae": a["mae"] - b["mae"],
                       "star_mix_entropy": entropy(np.bincount(y[m], minlength=6)[1:] / m.sum())}
groups = pd.DataFrame(rows)
assert (groups.groupby("grouping").n.sum() == n).all()
groups.to_csv(RES / "groups.csv", index=False, float_format="%.6g")
d_ll, d_mae = groups.model_logloss - groups.base_logloss, groups.model_mae - groups.base_mae
cov = groups.grouping != "true_stars"
out["groups"] = gjson
out["groups_summary"] = {
    "n_groups": len(groups), "model_lower_logloss_in_groups": int((d_ll < 0).sum()),
    "model_lower_mae_in_groups": int((d_mae < 0).sum()), "model_equal_mae_in_groups": int((d_mae == 0).sum()),
    "groups_where_model_logloss_is_higher": groups.loc[d_ll > 0, ["grouping", "group"]].values.tolist(),
    "groups_where_model_mae_is_higher": groups.loc[d_mae > 0, ["grouping", "group"]].values.tolist(),
    # groups defined by inputs only (not by the true stars, which condition on the outcome)
    "n_input_groups": int(cov.sum()), "model_lower_logloss_in_input_groups": int((d_ll[cov] < 0).sum()),
    "model_lower_mae_in_input_groups": int((d_mae[cov] < 0).sum()),
    "min_model_minus_base_logloss": groups.loc[d_ll.idxmin(), ["grouping", "group"]].tolist() + [d_ll.min()],
    "max_model_minus_base_logloss": groups.loc[d_ll.idxmax(), ["grouping", "group"]].tolist() + [d_ll.max()],
    "min_model_minus_base_logloss_input_groups": groups.loc[d_ll[cov].idxmin(), ["grouping", "group"]].tolist()
                                                 + [d_ll[cov].min()],
    "max_model_minus_base_logloss_input_groups": groups.loc[d_ll[cov].idxmax(), ["grouping", "group"]].tolist()
                                                 + [d_ll[cov].max()],
    "top_states": top}
# Does P(1) / P(5) follow a user's history? Users with >= 5 prior reviews, by their past mean.
um = ft.u_mean.to_numpy()
ub = np.select([um < 2, um < 3, um < 4, um < 4.5], ["1-2", "2-3", "3-4", "4-4.5"], "4.5-5")
hist5 = out["by_user_past_mean_users_with_5plus_reviews"] = {}
for v in ["1-2", "2-3", "3-4", "4-4.5", "4.5-5"]:
    m = (u >= 5) & (ub == v)
    hist5[v] = {"rows": int(m.sum()), "observed_share_1": np.mean(y[m] == 1), "model_mean_p1": Pm[m, 0].mean(),
                "baseline_mean_p1": Pb[m, 0].mean(), "observed_share_5": np.mean(y[m] == 5),
                "model_mean_p5": Pm[m, 4].mean(), "baseline_mean_p5": Pb[m, 4].mean()}

# 3. Calibration ---------------------------------------------------------------------------------------
cal = {k: {"model": reliability(Pm[:, i], y == k), "baseline": reliability(Pb[:, i], y == k)}
       for i, k in enumerate(STARS)}
out["calibration"] = {
    "ece_model": {str(k): c["model"][3] for k, c in cal.items()},
    "ece_baseline": {str(k): c["baseline"][3] for k, c in cal.items()},
    "ece_mean_over_stars_model": float(np.mean([c["model"][3] for c in cal.values()])),
    "ece_mean_over_stars_baseline": float(np.mean([c["baseline"][3] for c in cal.values()])),
    "curves": {str(k): {w: {"mean_predicted": c[w][0].tolist(), "observed_share": c[w][1].tolist(),
                            "rows": c[w][2].tolist()} for w in c} for k, c in cal.items()}}

# 4. Confidently wrong reviews ------------------------------------------------------------------------
mx, am = Pm.max(1), Pm.argmax(1) + 1
conf = mx >= CONF
far = np.abs(S[None, :] - am[:, None]) >= FAR  # stars >= FAR away from the argmax
cw = conf & (np.abs(am - y) >= FAR)
pick = np.random.default_rng(SEED).choice(np.flatnonzero(cw), N_EX, replace=False)  # draw order kept
ids = ft.review_id.to_numpy()[pick].tolist()
rev = (duckdb.execute(f"SELECT review_id, user_id, text FROM '{P}/reviews_full.parquet' "
                      f"WHERE date >= '{TEST}' AND review_id IN (SELECT unnest(?))", [ids]).df().set_index("review_id"))
assert set(rev.index) == set(ids)
# The sampled users' Yelp profiles (user.json: all their reviews by the dataset's end). Not a model input;
# notes quote them only as context the model could not see. Each line starts {"user_id":"<22 chars>".
uids, profile = set(rev.user_id.str.encode("ascii")), {}
with open(ROOT / "data/yelp_academic_dataset_user.json", "rb") as f:
    for line in f:
        if line[12:34] in uids:
            d = json.loads(line)
            profile[d["user_id"]] = d
            if len(profile) == len(uids):
                break
assert set(profile) == set(rev.user_id)
# Why so confident: log(P(predicted) / P(true)) split into the intercept and each feature group's
# coefficient-difference x standardized value (0 = the fit sample's mean, so "vs an average review").
mdl = pickle.load(open(RES / "model.pkl", "rb"))
sc, lr, feats = mdl["final"][0], mdl["final"][-1], mdl["features"]
Xe = (duckdb.execute(f"SELECT review_id, {', '.join(feats)} FROM '{P}/features_test.parquet' "
                     f"WHERE review_id IN (SELECT unnest(?))", [ids]).df().set_index("review_id").loc[ids, feats])
assert np.allclose(mdl["final"].predict_proba(Xe.to_numpy(np.float32)), Pm[pick], atol=1e-5)
Z = (Xe.to_numpy(np.float64) - sc.mean_) / sc.scale_
grp = np.array([next(g for g, cols in GROUPS.items() if c in cols) for c in feats])
examples, missing = [], []
for j, (i, rid) in enumerate(zip(pick, ids)):
    a, t = am[i] - 1, y[i] - 1
    d = (lr.coef_[a] - lr.coef_[t]) * Z[j]
    why = {"intercept": lr.intercept_[a] - lr.intercept_[t], **{g: d[grp == g].sum() for g in GROUPS}}
    assert abs(sum(why.values()) - np.log(Pm[i, a] / Pm[i, t])) < 1e-3
    anchor, note = NOTES.get(rid, (None, None))
    if note is None:
        missing.append(rid)
        print(f"\nWARNING: no note for sampled review {rid}; full text follows. Add it to NOTES.\n{rev.text[rid]}\n")
    k1 = ft.u_p1.iat[i] * u[i]  # u_p1 = 1-star share of the user's prior reviews
    assert abs(k1 - round(k1)) < 1e-3
    pr = profile[rev.user_id[rid]]
    e = {"review_id": rid, "date": str(ft.date.iat[i].date()), "true_stars": int(y[i]), "predicted_stars": int(am[i]),
         "p": dict(zip(map(str, STARS), Pm[i].round(4).tolist())),
         "user_prior_count": int(u[i]), "user_past_mean": float(ft.u_mean.iat[i]) if u[i] else None,
         "user_prior_1star_count": int(round(k1)), "user_years_on_yelp": round(float(ft.u_years.iat[i]), 2),
         "user_profile_review_count": pr["review_count"], "user_profile_average_stars": pr["average_stars"],
         "restaurant_prior_count": int(r_n[i]), "restaurant_past_mean": float(ft.r_mean.iat[i]) if r_n[i] else None,
         "log_odds_predicted_vs_true": {k: round(float(v), 3) for k, v in why.items()},
         "snippet": snippet(rev.text[rid], anchor)}
    e["note"] = note.format(**e) if note else "NOTE MISSING: re-read the review text"
    examples.append(e)
pairs = pd.crosstab(am[cw], y[cw])
out["confident_wrong"] = {
    "rule": f"max P >= {CONF} and |argmax - true stars| >= {FAR}", "n": int(cw.sum()), "share_of_test": cw.mean(),
    "n_confident": int(conf.sum()), "share_of_test_confident": conf.mean(),
    "accuracy_when_confident": float((am[conf] == y[conf]).mean()), "mean_max_p_when_confident": mx[conf].mean(),
    "share_of_confident_that_are_confidently_wrong": cw.sum() / conf.sum(),
    "expected_n_if_calibrated": float((Pm * far)[conf].sum()),  # the model's own P of being >= FAR stars off
    "n_by_predicted_and_true": {f"pred{p}_true{t}": int(pairs.at[p, t]) for p in pairs.index for t in pairs.columns
                                if pairs.at[p, t]},
    "sample_seed": SEED, "sample_size": N_EX, "sample_review_ids": ids}
(RES / "confident_wrong.json").write_text(json.dumps(
    {**{k: out["confident_wrong"][k] for k in ("rule", "n", "share_of_test", "sample_seed")},
     "sampling": f"numpy default_rng({SEED}).choice of {N_EX} rows without replacement from the confidently wrong "
                 "test reviews in features_test row order; listed in draw order",
     "snippet": f"at most {SNIP} characters, whitespace-normalized; a line break after a line without end punctuation "
                "becomes ' / '; a leading ellipsis marks an excerpt that starts mid-review",
     "history": "user_prior_count, user_past_mean, user_prior_1star_count (= round(u_p1 x count)), restaurant_prior_count, "
                "restaurant_past_mean: restaurant reviews in this dataset strictly before this review (model inputs). "
                "0 = none in the data, not necessarily a new Yelp user; user_years_on_yelp (u_years) is also an input",
     "user_profile": "user_profile_review_count / _average_stars: review_count and average_stars from "
                     "yelp_academic_dataset_user.json = all the user's Yelp reviews by the dataset's end, incl. later "
                     "ones and ones outside the data. NOT a model input; notes quote it only as context the model could "
                     "not see",
     "note": "what the model could not know, written after reading the full text; its numbers are filled from the "
             "example's fields",
     "log_odds_predicted_vs_true": "log(P(predicted) / P(true)) = intercept difference + per feature group "
                                   "sum of (coefficient difference x standardized value); 0 = an average review",
     "examples": examples}, indent=1, ensure_ascii=False))

# 5. Drift: val (model fit on train) vs test (refit on train + val) ------------------------------------
val = pd.read_parquet(RES / "val_pred.parquet", columns=["stars", *PC])
y_tr = pd.read_parquet(P / "features_train.parquet", columns=["stars"]).stars.to_numpy()
fv = pd.read_parquet(P / "features_val.parquet", columns=["date", "stars"])  # val holds the whole window below
last12 = fv.stars[fv.date >= pd.Timestamp(TEST) - pd.DateOffset(years=1)].to_numpy()
share = {s: np.bincount(v, minlength=6)[1:] / len(v) for s, v in [
    ("train", y_tr), ("val", val.stars.to_numpy()), ("test", y), ("last_12_months_before_test", last12)]}
mv, mt = mj["tuned_train_only"]["val"], mj["final"]["test"]
out["drift"] = {
    "note": "val = model fit on train (tuned), test = final model refit on train + val; each scored on its own "
            "period. last_12_months_before_test = the star mix the final model's recent_prior class weights target",
    "model_val": {k: mv[k] for k in ("logloss", "accuracy", "mae", "recall")},
    "model_test": {k: mt[k] for k in ("logloss", "accuracy", "mae", "recall")},
    "model_test_minus_val": {k: mt[k] - mv[k] for k in ("logloss", "accuracy", "mae")},
    "baseline_val": {k: bj["val"][k] for k in ("logloss", "accuracy", "mae")},
    "baseline_test": {k: bj["test"][k] for k in ("logloss", "accuracy", "mae")},
    "model_minus_baseline_logloss": {"val": mv["logloss"] - bj["val"]["logloss"],
                                     "test": mt["logloss"] - bj["test"]["logloss"]},
    "star_share": {s: dict(zip(map(str, STARS), v)) for s, v in share.items()},
    "star_share_test_minus_train": dict(zip(map(str, STARS), share["test"] - share["train"])),
    "star_share_test_minus_val": dict(zip(map(str, STARS), share["test"] - share["val"])),
    "star_mix_entropy": {s: entropy(v) for s, v in share.items()},
    "mean_predicted_probability_model": {"val": dict(zip(map(str, STARS), probs(val).mean(0))),
                                         "test": dict(zip(map(str, STARS), Pm.mean(0)))},
    "class_weights": mj["class_weight_values"]}
del val, y_tr, fv


def plain(o):
    """numpy scalars/arrays -> JSON types."""
    if isinstance(o, dict):
        return {str(k): plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [plain(v) for v in o]
    return o.item() if isinstance(o, np.generic) else o


(RES / "meaningfulness.json").write_text(json.dumps(plain(out), indent=1))

# examples.tex: tabular for report.tex to \input inside a table float. Two rows per example: the numbers
# and the note, then the excerpt in italics across the full 6.5in (keeps the table short) ----------------
f2 = lambda v: f"{v:.2f}".lstrip("0")  # 0.71 -> .71
hist = lambda k, mean: (f"{k:,}".replace(",", "{,}") + f" review{'s' * (k != 1)}, mean {mean:.2f}" if k
                        else "none in data")
W = [0.3, 1.22, 0.62, 0.72]  # inches; the note column gets the rest of 6.5in after 4 x 2 x 3pt padding
W.append(int((6.5 - sum(W) - 24 / 72.27) * 1000) / 1000)  # rounded down, so never over 6.5in
row = lambda cells: " & ".join(r"\raggedright " + c for c in cells) + r" \tabularnewline"
wide = lambda s: r"\multicolumn{%d}{@{}p{6.5in}@{}}{\raggedright\itshape %s} \tabularnewline" % (len(W), s)
blocks = []
for e in examples:
    p = list(e["p"].values())
    blocks.append(row([str(e["true_stars"]), f"{e['predicted_stars']} at {f2(max(p))}\\newline({', '.join(map(f2, p))})",
                       hist(e["user_prior_count"], e["user_past_mean"]),
                       hist(e["restaurant_prior_count"], e["restaurant_past_mean"]), tex(e["note"])])
                  + "\n\\addlinespace[2pt]\n" + wide(tex(e["snippet"])))
(ROOT / "report/examples.tex").write_text("\n".join([
    f"% Generated by src/scripts/05_meaningfulness.py: the {N_EX} confidently wrong test reviews "
    f"(max P >= {CONF}, |argmax - true| >= {FAR})",
    f"% drawn at random with numpy default_rng({SEED}). User / Restaurant before = restaurant reviews in the dataset "
    "strictly before this one.",
    "% Yelp profile = user.json review_count / average_stars: not a model input; can include this review, later "
    "reviews and reviews outside the data. "
    r"Needs booktabs. Use inside a table float; 6.5in wide.",
    r"{\footnotesize\setlength{\tabcolsep}{3pt}%",
    r"\begin{tabular}{@{}" + "".join(f"p{{{w}in}}" for w in W) + "@{}}",
    r"\toprule",
    row(["True stars", r"Predicted\newline($P$ of 1--5)", "User before", "Restaurant before",
         "What the model could not know"]),
    wide("Review text (excerpt)"),
    r"\midrule", "\n\\addlinespace[6pt]\n".join(blocks), r"\bottomrule", r"\end{tabular}}%", ""]))

# Figures ----------------------------------------------------------------------------------------------
K = lambda v: f"{v / 1e3:.0f}K" if v >= 9_500 else f"{v / 1e3:.1f}K" if v >= 1e3 else f"{v}"  # 141599 -> 142K
pct = lambda v: f"{100 * v:.0f}%" if v >= 0.095 else f"{100 * v:.1f}%" if v >= 0.001 else f"{100 * v:.2f}%"
MODEL = dict(color=CAT[0], marker="o", ms=5, mec="white", mew=0.8, ls="none", zorder=4)
BASE = dict(color=INK2, marker="o", ms=4.2, mfc="white", mew=1, ls="none", zorder=3)
REF = dict(color=INK2, lw=0.9, ls=(0, (4, 2.7)))
LEGEND = [Line2D([], [], **MODEL, label="Model (softmax regression)"),
          Line2D([], [], **BASE, label="Baseline (user × restaurant mean)")]
SHORT = [Line2D([], [], **MODEL, label="Model"), Line2D([], [], **BASE, label="Baseline")]
cmap = LinearSegmentedColormap.from_list("blue", BLUE)

# Confusion matrix (row %) + mean expected stars per true star, sharing the true-star rows
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(HALF, 2.9), sharey=True, width_ratios=[5, 2.1])
ax.pcolormesh(row_pct, cmap=cmap, vmin=0, vmax=1, edgecolors="white", linewidth=1.5)
for (i, j), v in np.ndenumerate(row_pct):
    ax.text(j + 0.5, i + 0.5, pct(v), ha="center", va="center", fontsize=7,
            color="white" if v > 0.45 else INK, fontweight="bold" if i == j else "normal")
ax.set_ylim(5, 0)
ax.set_xticks(S - 0.5, [f"{k}\n{pct(s)}" for k, s in zip(STARS, argmax_share)])
ax.set_yticks(S - 0.5, [f"{k}  {pct(s)}" for k, s in zip(STARS, true_share)])
ax.tick_params(length=0)
ax.grid(False), ax.spines.bottom.set_visible(False)
ax.set(xlabel="Predicted (argmax), share of test", ylabel="True stars, share of test",
       title="Argmax, % of each true row")
for i in range(5):
    ax2.plot([E_b[y == i + 1].mean(), E_m[y == i + 1].mean()], [i + 0.5] * 2, color=AXIS, lw=1.2, zorder=2)
    ax2.plot(E_b[y == i + 1].mean(), i + 0.5, **{**BASE, "ms": 3.8})
    ax2.plot(E_m[y == i + 1].mean(), i + 0.5, **{**MODEL, "ms": 4.4})
ax2.set_xlim(2.95, 4.45)
ax2.set_xticks([3, 3.5, 4], ["3", "3.5", "4"])
ax2.grid(True, axis="x"), ax2.grid(False, axis="y")
ax2.tick_params(left=False, labelleft=False)
ax2.set(xlabel="Mean Σ k·P(k)", title="Expected stars")
fig.legend(handles=SHORT, loc="outside lower right", ncol=2, handletextpad=0.2, columnspacing=1.0)
fig.savefig(FIG / "fig_confusion.pdf")

# Per-group log loss, model vs baseline: covariate groupings share one y scale; true stars has its own
PANELS = [("user_prior_reviews", "User's prior reviews"), ("restaurant_prior_reviews", "Restaurant's prior reviews"),
          ("price_range", "Price range"), ("state", f"State ({TOP_STATES} largest by test reviews)"),
          ("true_stars", "True stars (own y scale)")]
fig = plt.figure(figsize=(FULL, 4.1))
top_row, bottom_row = fig.subfigures(2, 1, hspace=0.04)
axs = [*top_row.subplots(1, 3, width_ratios=[3, 4, 5]), *bottom_row.subplots(1, 2, width_ratios=[9, 5.4])]
for a in axs[1:4]:
    a.sharey(axs[0])
for ax, (g, title) in zip(axs, PANELS):
    d = groups[groups.grouping == g].reset_index(drop=True)
    x = np.arange(len(d))
    ax.vlines(x, d.model_logloss, d.base_logloss, color=AXIS, lw=1.2, zorder=2)
    ax.plot(x, d.base_logloss, **BASE)
    ax.plot(x, d.model_logloss, **MODEL)
    name = {"price_range": lambda v: v if v == "unknown" else r"\$" * int(v),
            "true_stars": lambda v: f"{v} star" + ("s" * (v != "1"))}.get(g, lambda v: v.replace("-", "–"))
    ax.set_xticks(x, [f"{name(v)}\nn={K(c)}" for v, c in zip(d.group, d.n)])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.6, len(d) - 0.4)
    ax.set_title(title)
for ax in axs[1:3]:
    ax.tick_params(labelleft=False)
axs[0].set_ylabel("Test log loss")
axs[3].set_ylabel("Test log loss")
axs[4].set_ylabel("Test log loss (own scale)")
lo, hi = groups[groups.grouping != "true_stars"][["model_logloss", "base_logloss"]].stack().agg(["min", "max"])
axs[0].set_ylim(lo - 0.03, hi + 0.03)
# Own-scale panel: print each gap, since its length can't be compared with the shared-scale panels
d = groups[groups.grouping == "true_stars"]
for xi, (m_, b_) in enumerate(zip(d.model_logloss, d.base_logloss)):
    axs[4].annotate(f"{m_ - b_:+.2f}".replace("-", "−"), (xi, (m_ + b_) / 2), xytext=(3.5, 0),
                    textcoords="offset points", ha="left", va="center", fontsize=6.5, color=INK2)
axs[4].text(0.02, 0.03, "Labels: model − baseline", transform=axs[4].transAxes, fontsize=6.5, color=INK2,
             bbox=dict(fc="white", ec="none", pad=0.5))  # white box: the key sits on the 0.5 gridline
axs[4].set_xlim(-0.6, len(d) - 0.15)
fig.legend(handles=LEGEND, loc="outside upper right", ncol=2, handletextpad=0.3, columnspacing=1.2)  # figure level,
fig.savefig(FIG / "fig_groups.pdf")  # so both rows get the same height and the shared y scale one physical size
assert abs(axs[0].get_window_extent().height / axs[3].get_window_extent().height - 1) < 0.01

# Calibration: one panel per star (axes zoomed to its range) + ECE per star
fig, axs = plt.subplots(2, 3, figsize=(HALF, 2.75))
for (k, c), ax in zip(cal.items(), axs.flat):
    lim = max(c["model"][0].max(), c["model"][1].max(), c["baseline"][0].max(), c["baseline"][1].max()) * 1.08
    ax.plot([0, lim], [0, lim], **REF, zorder=1)
    for w, st in [("baseline", BASE), ("model", {**MODEL, "mew": 0})]:  # white rings would dash the line
        ax.plot(c[w][0], c[w][1], color=st["color"], lw=1, zorder=st["zorder"] - 1)
        ax.plot(c[w][0], c[w][1], **{**st, "ms": st["ms"] - 1.4})
    ax.set(xlim=(0, lim), ylim=(0, lim), aspect="equal", title=f"{k} star{'s' * (k > 1)}")
    ax.locator_params(nbins=3)
    ax.tick_params(labelsize=6.5)
ax = axs.flat[5]
for i, k in enumerate(STARS):
    em, eb = cal[k]["model"][3], cal[k]["baseline"][3]
    ax.plot([em, eb], [i, i], color=AXIS, lw=1.2, zorder=2)
    ax.plot(em, i, **{**MODEL, "ms": 4.2})
    ax.plot(eb, i, **{**BASE, "ms": 3.6, "mfc": "none", "zorder": 5})  # hollow ring on top: both stay visible
ax.set_ylim(4.6, -0.6)
ax.set_yticks(range(5), [f"{k}" for k in STARS])
ax.tick_params(axis="y", length=0, labelsize=6.5), ax.tick_params(axis="x", labelsize=6.5)
ax.set_xlim(0, 1.15 * max(max(c["model"][3], c["baseline"][3]) for c in cal.values()))
ax.locator_params(axis="x", nbins=3)
ax.grid(True, axis="x"), ax.grid(False, axis="y")
ax.set_title("ECE per star")
ece_label = ax.set_xlabel("ECE", fontsize=7.5)
# The reliability panels' x label: from the 4-star panel's left edge (left-aligned like the titles), level with
# the ECE label, so it never sits under the ECE panel. Kept out of the layout (an x label this wide would
# widen its column); the ECE label reserves the row's room.
ax.annotate("Mean P(star), 10 equal-count bins", xy=(0, 0.5), xycoords=(axs[1, 0].transAxes, ece_label),
            ha="left", va="center", fontsize=7.5, color=INK2, annotation_clip=False).set_in_layout(False)
fig.supylabel("Observed share with that star", fontsize=7.5, color=INK2)
fig.legend(handles=[Line2D([], [], **{**MODEL, "ls": "-", "lw": 1, "mew": 0, "ms": 3.6}, label="Model"),
                    Line2D([], [], **{**BASE, "ls": "-", "lw": 1, "ms": 2.8}, label="Baseline"),
                    Line2D([], [], **REF, label="Perfect calibration")],
           loc="outside upper center", ncol=3, handletextpad=0.3, columnspacing=1.0)
fig.savefig(FIG / "fig_calibration.pdf")

# Console summary
c = out["confident_wrong"]
print(f"test n={n:,}  model logloss {mm['logloss']:.4f}  baseline {mb['logloss']:.4f}")
print("argmax share", np.round(argmax_share, 4), " true share", np.round(true_share, 4))
print(groups.round(4).to_string(index=False))
print("ECE model", {k: round(v, 4) for k, v in out["calibration"]["ece_model"].items()},
      " baseline", {k: round(v, 4) for k, v in out["calibration"]["ece_baseline"].items()})
print(f"confidently wrong: {c['n']:,} ({c['share_of_test']:.2%} of test; {c['expected_n_if_calibrated']:,.0f} "
      f"expected if calibrated); sample {ids}")
if missing:  # outputs are written (marked NOTE MISSING) but the run fails, so a pipeline can't miss it
    sys.exit(f"NOTE MISSING for sampled reviews {missing}: read their texts printed above and add notes to NOTES")
