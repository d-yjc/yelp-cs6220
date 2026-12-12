"""Numbers for the report. Run after 00-06; reads results/ only and writes
report/results.tex (one \\newcommand per number the report cites) and the result tables
report/tab_results.tex, report/tab_tuning.tex, report/tab_ablation.tex.
Formatting: thousands separators as {,}; shares as percentages to 1 decimal; log loss and MAE to 3 decimals
unless a difference needs more digits. A difference or ratio the report prints next to its operands is computed
from the operands as printed (dif, ratio), so the printed numbers always add up."""
import csv, json
from decimal import ROUND_HALF_UP, Decimal
from common import RES, ROOT

REP = ROOT / "report"
J = {f: json.loads((RES / f"{f}.json").read_text()) for f in
     ("ingest", "describe", "feature_groups", "baselines", "model", "meaningfulness", "confident_wrong",
      "ablation", "importance_summary", "coefficients")}
D, B, M, MF, CW, A, IS, CO = (J[k] for k in ("describe", "baselines", "model", "meaningfulness",
                                              "confident_wrong", "ablation", "importance_summary", "coefficients"))
LC = {int(r["n"]): r for r in csv.DictReader(open(RES / "learning_curve.csv"))}
TU = list(csv.DictReader(open(RES / "tuning.csv")))
IMP = {r["group"]: r for r in csv.DictReader(open(RES / "importance.csv"))}
WORD = {1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six"}


def num(x):  # integer with LaTeX thousands separators
    return f"{round(x):,}".replace(",", "{,}")


def pct(x, d=1):  # share -> percentage, half-up (the results store shares unrounded: this is the only rounding)
    q = Decimal(f"{100 * x:.10f}").quantize(Decimal(1).scaleb(-d), ROUND_HALF_UP)
    return f"{q}\\%"


def f(x, d=3):
    return f"{x:.{d}f}"


def mio(x):  # 6990280 -> 6.99M
    return f"{x / 1e6:.2f}M"


def gb(x, d=2):
    return f"{x / 1e9:.{d}f}"


def short(n):  # 400000 -> 400K, 1600000 -> 1.6M
    return f"{n / 1e6:g}M" if n >= 1e6 else f"{n / 1e3:g}K"


def dif(a, b, d=3, show=None):
    """a - b computed from a and b as printed with d decimals (so the printed numbers add up), shown with `show`
    decimals (default d). Asserts that this agrees with the unrounded difference to within one printed unit."""
    v = Decimal(f(a, d)) - Decimal(f(b, d))
    show = d if show is None else show
    q = v.quantize(Decimal(1).scaleb(-show), ROUND_HALF_UP)
    assert abs(float(q) - (a - b)) <= 10 ** -min(d, show) * 1.0001, (a, b, d, q)
    return str(q)


def ratio(a, b, fmt):
    """a / b from a and b as printed by fmt, to 2 significant figures; asserted equal to the unrounded ratio
    to 2 significant figures, so the printed ratio is right however a reader computes it."""
    sig2 = lambda x: f"{x:.0f}" if x >= 9.95 else f"{x:.1f}"
    r = sig2(float(fmt(a)) / float(fmt(b)))
    assert r == sig2(a / b), (a, b, r, a / b)
    return r


m = {}  # macro name -> LaTeX text

# ---------------------------------------------------------------- data (describe.json, ingest.json)
for k, v in D["raw_records"].items():
    m[f"NRaw{k.capitalize()}"] = num(v)
m["RawJsonGB"] = gb(D["raw_json_bytes_total"], 1)
m["RawReviewGB"] = gb(D["raw_files"]["review"]["bytes"], 1)
for k, v in D["raw_files"].items():
    m[f"Size{k.capitalize()}GB"] = gb(v["bytes"])
m["FirstReview"], m["LastReview"] = D["first_review"], D["last_review"]
kr = D["kept_records"]
m["NRestaurants"], m["NRestaurantReviews"] = num(kr["restaurants"]), num(kr["reviews"])
m["NUsersKept"], m["NCheckinRows"] = num(kr["users"]), num(kr["checkin_rows"])
m["NCheckinRestaurants"] = num(kr["checkin_restaurants"])
m["NReviewers"], m["NReviewersNoRecord"] = num(kr["reviewers"]), num(kr["reviewers"] - kr["users"])
assert kr["reviews"] == J["ingest"]["restaurant_reviews"] and kr["users"] == J["ingest"]["users"]
m["NReviewsMio"], m["NRestaurantReviewsMio"] = mio(D["raw_records"]["review"]), mio(kr["reviews"])
m["NUsersMio"], m["NUsersKeptMio"] = mio(D["raw_records"]["user"]), mio(kr["users"])
cols = D["raw_files"]
pqc = D["parquet_columns"]
m["ColsReviewRaw"], m["ColsBusinessRaw"], m["ColsUserRaw"] = (str(cols[k]["columns"]) for k in ("review", "business", "user"))
m["ColsReviewKept"], m["ColsReviewNoText"] = str(pqc["reviews_full.parquet"]), str(pqc["reviews.parquet"])
m["ColsBusinessKept"], m["ColsUserKept"] = str(pqc["business.parquet"]), str(pqc["users.parquet"])
fun = D["funnel"]
assert [s["stage"] for s in fun] == ["Raw JSON", "Selection", "Projection + Parquet", "Review text moved out"]
for i, (key, s) in enumerate(zip(("Raw", "Sel", "Proj", "Text"), fun)):
    m[f"Funnel{key}GB"] = gb(s["bytes"])
    m[f"Funnel{key}X"] = ratio(fun[max(i - 1, 0)]["bytes"], s["bytes"], gb)  # vs the stage before, as printed
    assert abs(fun[max(i - 1, 0)]["bytes"] / s["bytes"] - s["x_smaller_than_prev"]) < 1e-9
m["FunnelTotalX"] = ratio(fun[0]["bytes"], fun[-1]["bytes"], gb)
m["ReviewsParquetGB"] = gb(D["parquet_bytes"]["reviews.parquet"])
m["ReviewsFullParquetGB"] = gb(D["parquet_bytes"]["reviews_full.parquet"])

rpy = D["reviews_per_year"]
peak = max(rpy, key=rpy.get)
m["PeakYear"], m["PeakYearReviews"] = peak, num(rpy[peak])
m["DropTwentyTwenty"] = pct(-D["reviews_pct_change_2019_2020"])
cov = D["covid_month_reviews"]
m["ReviewsFebTwenty"], m["ReviewsAprTwenty"] = num(cov["2020-02"]), num(cov["2020-04"])
m["DropAprTwenty"] = pct(-cov["pct_change"])
m["ValStart"], m["TestStart"] = D["split_starts"]["val"], D["split_starts"]["test"]
for s in ("train", "val", "test"):
    m[f"N{s.capitalize()}"] = num(D["split_sizes"][s])
    for k in range(1, 6):
        m[f"Share{s.capitalize()}{WORD[k]}"] = pct(MF["drift"]["star_share"][s][str(k)])  # unrounded copy
m["TestShareUnseen"] = pct(D["test_share_user_unseen_before_test"])
pb = D["test_share_by_prior_reviews_pointintime"]
m["TestSharePriorZero"], m["TestSharePriorFew"], m["TestSharePriorMany"] = (pct(pb[k]) for k in ("0", "1-4", "5+"))
m["ConstLLTrainFreq"] = f(D["logloss_const_on_test"]["train_freq"])
m["TestEntropy"] = f(D["logloss_const_on_test"]["test_freq_entropy_lower_bound"])
m["TrainEntropy"], m["ValEntropy"] = f(M["star_entropy"]["train"]), f(M["star_entropy"]["val"])
assert abs(MF["drift"]["star_mix_entropy"]["test"] - D["logloss_const_on_test"]["test_freq_entropy_lower_bound"]) < 1e-4

# ---------------------------------------------------------------- features
G = J["feature_groups"]
m["NFeatUser"], m["NFeatRest"], m["NFeatUxR"] = (str(len(G[k])) for k in ("user", "restaurant", "user_x_restaurant"))
m["NFeatures"] = str(M["n_features_in"])
assert M["n_features_in"] == sum(map(len, G.values()))
m["NTags"] = str(sum(c.startswith("r_tag_") for c in G["restaurant"]))
m["NStateCols"] = str(sum(c.startswith("r_state_") for c in G["restaurant"]))
m["NAttrCols"] = str(len(IMP["attributes"]["columns"].split(";")))

# ---------------------------------------------------------------- learning curve and n*
ns = M["n_star"]
lcs, lcl = M["learning_curve"]["at_n_star"], M["learning_curve"]["at_largest_n"]
m["NStar"], m["NStarShort"] = num(ns), short(ns)
m["NStarShare"] = pct(M["learning_curve"]["n_star_share_of_train"])
m["NLargest"] = short(lcl["n"])
m["LCSmallest"] = short(min(LC))
m["LCValNStar"], m["LCValLargest"] = f(lcs["val_logloss"], 4), f(lcl["val_logloss"], 4)
m["LCValNStarGap"] = dif(lcs["val_logloss"], lcl["val_logloss"], 4)
prev = max(n for n in LC if n < ns)
m["LCPrevN"] = short(prev)
m["LCPrevGap"] = f(float(LC[prev]["val_logloss"]) - lcl["val_logloss"], 4)
m["LCSecondsNStar"], m["LCSecondsLargest"] = f(lcs["seconds"], 1), f(lcl["seconds"], 1)
gap = lambda r: float(r["holdout_logloss"]) - float(r["train_logloss"])
m["LCOverfitSmallest"], m["LCOverfitNStar"] = f(gap(LC[min(LC)]), 3), f(gap(LC[ns]), 4)
drift = [float(r["holdout_logloss"]) - float(r["val_logloss"]) for r in LC.values()]
m["LCDriftGapMin"], m["LCDriftGapMax"] = f(min(drift), 3), f(max(drift), 3)
m["RuntimeTotal"] = f"{M['runtime_seconds']['total']:.0f}"
m["NTuningFits"] = str(len(TU))

# ---------------------------------------------------------------- tuning
hp = M["hyperparameters"]
assert hp["penalty"] == "L2" and hp["class_weight"] == "recent_prior"
m["AlphaChosen"] = f"{hp['alpha']:g}"
m["MinTag"] = str(hp["min_tag"])
l2 = [r for r in TU if r["step"] == "a_alpha_penalty" and float(r["l1_ratio"]) == 0]
l1 = [r for r in TU if r["step"] == "a_alpha_penalty" and float(r["l1_ratio"]) == 1]
flat = [float(r["val_logloss"]) for r in l2 if float(r["alpha"]) <= 100]
m["AlphaFlatMin"], m["AlphaFlatMax"] = f(min(flat), 5), f(max(flat), 5)
m["AlphaFlatSpread"] = dif(max(flat), min(flat), 5)
assert max(flat) - min(flat) < 1e-4
byalpha = {float(r["alpha"]): r for r in l2}
m["ValLLAlphaOneK"] = f(float(byalpha[1e3]["val_logloss"]), 4)
m["ValLLAlphaTenK"] = f(float(byalpha[1e4]["val_logloss"]), 4)
m["ValLLAlphaOneM"] = f(float(byalpha[1e6]["val_logloss"]), 4)
l1a = {float(r["alpha"]): r for r in l1}
apb = M["tuning_choices_val_logloss"]["alpha_penalty_best"]
m["LOneBest"], m["LTwoBest"] = f(apb["L1"]["val_logloss"], 5), f(apb["L2"]["val_logloss"], 5)
assert apb["L1"]["val_logloss"] > apb["L2"]["val_logloss"]  # "L1 never beats L2"
assert max(flat) < float(byalpha[1e3]["val_logloss"]) < float(byalpha[1e4]["val_logloss"]) \
    < float(byalpha[1e6]["val_logloss"])  # "stronger penalties underfit"
m["LOneNonzeroOneK"], m["LOneNonzeroTenK"] = l1a[1e3]["nonzero_features"], l1a[1e4]["nonzero_features"]
m["LOneValOneK"], m["LOneValTenK"] = f(float(l1a[1e3]["val_logloss"]), 4), f(float(l1a[1e4]["val_logloss"]), 4)
m["LOneZeroFromAlpha"] = short(min(a for a, r in l1a.items() if int(r["nonzero_features"]) == 0))
cwv = M["tuning_choices_val_logloss"]["class_weight"]
m["CWGain"] = dif(cwv["none"], cwv["recent_prior"], 5, show=4)  # from Table 3's 5-decimal values
mt = M["tuning_choices_val_logloss"]["min_tag"]
m["MinTagTwoKFeatures"], m["MinTagFiveKFeatures"] = str(mt["2000"]["n_features"]), str(mt["5000"]["n_features"])
m["MinTagTwoKCost"] = dif(mt["2000"]["val_logloss"], mt["500"]["val_logloss"], 5)  # from Table 3's values
m["MinTagFiveKCost"] = dif(mt["5000"]["val_logloss"], mt["500"]["val_logloss"], 5)
assert min(mt, key=lambda k: mt[k]["val_logloss"]) == "500"  # "best by a hair"
w = M["class_weight_values"]["tuned_train_only"]
m["CWOne"], m["CWFour"], m["CWFive"] = (f"{w[k]:.2f}" for k in ("1", "4", "5"))

# ---------------------------------------------------------------- headline results (val and test)
fin, tun = M["final"], M["tuned_train_only"]
m["TestLogLossModel"], m["TestMAEModel"] = f(fin["test"]["logloss"]), f(fin["test"]["mae"])
m["TestAccModel"] = pct(fin["test"]["accuracy"])
m["ValLogLossModel"], m["ValMAEModel"] = f(tun["val"]["logloss"]), f(tun["val"]["mae"])
m["ValAccModel"] = pct(tun["val"]["accuracy"])
cb = B["combination"]
m["TestLogLossComb"], m["TestMAEComb"] = f(cb["test"]["logloss"]), f(cb["test"]["mae"])
m["TestAccComb"] = pct(cb["test"]["accuracy"])
m["ValLogLossComb"] = f(cb["val"]["logloss"])
BASES = ("class_prior", "user_mean", "restaurant_mean", "combination")
for sp_ in ("val", "test"):  # "best baseline" = the combination: lowest log loss and MAE on val and test
    for key in ("logloss", "mae"):
        assert min(BASES, key=lambda k: B[k][sp_][key]) == "combination", (sp_, key)
for k in ("combination", "class_prior"):
    for sp_ in ("val", "test"):
        assert abs(M[f"vs_baselines_{sp_}"][k]["logloss"] - (M["final" if sp_ == "test" else "tuned_train_only"][sp_]
                                                              ["logloss"] - B[k][sp_]["logloss"])) < 1e-12
m["TestLLGainComb"] = dif(cb["test"]["logloss"], fin["test"]["logloss"])  # differences of the printed values
m["TestMAEGainComb"] = dif(cb["test"]["mae"], fin["test"]["mae"])
m["ValLLGainComb"] = dif(cb["val"]["logloss"], tun["val"]["logloss"])
m["TestLLGainPrior"] = dif(B["class_prior"]["test"]["logloss"], fin["test"]["logloss"])
pnum = lambda x: Decimal(pct(x)[:-2])  # a percentage as printed (without the "\\%")
m["TestAccGainComb"] = str(pnum(fin["test"]["accuracy"]) - pnum(cb["test"]["accuracy"]))
# the most accurate baseline on test (the always-5 guess has the class prior's accuracy)
best_acc = max(BASES, key=lambda k: B[k]["test"]["accuracy"])
assert best_acc == "restaurant_mean", best_acc  # named in the report text
m["TestAccBestBase"] = pct(B[best_acc]["test"]["accuracy"])
m["TestAccGainBest"] = str(pnum(fin["test"]["accuracy"]) - pnum(B[best_acc]["test"]["accuracy"]))
m["TestLogLossPrior"], m["TestMAEPrior"] = f(B["class_prior"]["test"]["logloss"]), f(B["class_prior"]["test"]["mae"])
m["TestMAEFive"] = f(B["class_prior"]["test"]["always_5star_mae"])
m["TestAccFive"] = pct(B["class_prior"]["test"]["accuracy"])
assert M["beats_all_baselines_test"] == {"logloss": True, "mae": True}
m["TrainInSampleTuned"] = f(tun["train_in_sample"]["logloss"], 4)
cwrow = [r for r in TU if r["step"] == "b_class_weight" and r["class_weight"] == "recent_prior"][0]
assert abs(float(cwrow["val_logloss"]) - tun["val"]["logloss"]) < 1e-12
m["HoldoutTuned"] = f(float(cwrow["holdout_logloss"]), 4)
m["OverfitTuned"] = dif(float(cwrow["holdout_logloss"]), tun["train_in_sample"]["logloss"], 4)
m["InSampleFinal"] = f(fin["in_sample"]["logloss"], 4)

# ---------------------------------------------------------------- confusion, argmax, expected stars
C = MF["confusion"]
m["ArgmaxShareFive"], m["ArgmaxShareOne"] = pct(C["argmax_predicted_share"]["5"]), pct(C["argmax_predicted_share"]["1"])
m["ArgmaxShareMiddle"] = pct(sum(C["argmax_predicted_share"][k] for k in "234"))
m["TrueShareMiddle"] = pct(sum(C["true_star_share"][k] for k in "234"))
for k in range(1, 6):
    m[f"Recall{WORD[k]}"] = pct(C["recall_by_true_stars"][str(k)], 1 if k in (1, 4, 5) else 2)
    bt = C["by_true_stars"][str(k)]
    m[f"ExpStars{WORD[k]}"] = f"{bt['mean_expected_stars_model']:.2f}"
    m[f"MeanPTrue{WORD[k]}"] = f(bt["mean_p_of_true_star_model"])
    m[f"LiftTrue{WORD[k]}"] = f"{bt['lift_mean_p_true_star_vs_all_reviews_model']:.2f}"
    m[f"MeanPFiveGiven{WORD[k]}"] = f"{bt['mean_p5_model']:.2f}"
m["OnePredFive"] = pct(C["row_share"][0][4])
es = [C["by_true_stars"][str(k)]["mean_expected_stars_model"] for k in range(1, 6)]
assert all(a < b for a, b in zip(es, es[1:]))  # "rises steadily with the true star"
assert abs(es[4] - es[0] - C["expected_stars_spread_5_minus_1_model"]) < 1e-12
m["ExpSpreadModel"] = dif(es[4], es[0], 2)  # from ExpStarsFive and ExpStarsOne as printed
m["ExpSpreadBase"] = f"{C['expected_stars_spread_5_minus_1_baseline']:.2f}"

# ---------------------------------------------------------------- groups
gr, gs = MF["groups"], MF["groups_summary"]
m["NInputGroups"], m["NInputGroupsLLBetter"] = str(gs["n_input_groups"]), str(gs["model_lower_logloss_in_input_groups"])
m["NInputGroupsMAEBetter"] = str(gs["model_lower_mae_in_input_groups"])
assert gs["model_lower_logloss_in_input_groups"] == gs["n_input_groups"]  # "lower log loss in every input group"
up = gr["user_prior_reviews"]
for key, k in (("Zero", "0"), ("Few", "1-4"), ("Many", "5+")):
    m[f"GrpUser{key}LL"], m[f"GrpUser{key}Base"] = f(up[k]["model_logloss"]), f(up[k]["base_logloss"])
    m[f"GrpUser{key}Gain"] = dif(up[k]["base_logloss"], up[k]["model_logloss"])
    m[f"GrpUser{key}Entropy"] = f(up[k]["star_mix_entropy"])
m["GrpUserZeroMAE"], m["GrpUserZeroMAEBase"] = f(up["0"]["model_mae"], 4), f(up["0"]["base_mae"], 4)
assert min(up, key=lambda k: -up[k]["model_minus_base_logloss"]) == "0"  # "the gain is smallest without history"
assert max(up, key=lambda k: up[k]["model_logloss"]) == "5+"  # "the 5+ group has the highest loss"
ts = gr["true_stars"]
for k in range(1, 6):
    m[f"GrpStar{WORD[k]}LL"], m[f"GrpStar{WORD[k]}Base"] = f(ts[str(k)]["model_logloss"], 2), f(ts[str(k)]["base_logloss"], 2)
    # model - baseline exactly as the labels of fig_groups' true-star panel print it (05_meaningfulness.py)
    m[f"GrpStar{WORD[k]}Diff"] = f"${ts[str(k)]['model_logloss'] - ts[str(k)]['base_logloss']:+.2f}$"
m["ShareOneFive"] = pct(C["true_star_share"]["1"] + C["true_star_share"]["5"])
rp = gr["restaurant_prior_reviews"]["0"]
m["GrpRestZeroN"], m["GrpRestZeroGain"] = num(rp["n"]), f(-rp["model_minus_base_logloss"])
assert gs["min_model_minus_base_logloss_input_groups"][:2] == ["restaurant_prior_reviews", "0"]  # "the largest gain"
lo = gs["max_model_minus_base_logloss_input_groups"]
assert lo[:2] == ["price_range", "4"]
m["GrpMinGain"], m["GrpMinGainN"] = f(-lo[2]), num(gr["price_range"]["4"]["n"])
p1 = gr["price_range"]["1"]
m["GrpPriceOneGain"] = f(-p1["model_minus_base_logloss"])
mae_worse = [g for g in gs["groups_where_model_mae_is_higher"] if g[0] != "true_stars"]
assert sorted(g[1] for g in mae_worse) == ["3", "4", "unknown"] and all(g[0] == "price_range" for g in mae_worse)
m["GrpMAEWorseMax"] = f(max(gr[g][k]["model_minus_base_mae"] for g, k in mae_worse))
st = [gr["state"][s] for s in gr["state"]]
m["GrpStateGainMin"] = f(min(-s["model_minus_base_logloss"] for s in st))
m["GrpStateGainMax"] = f(max(-s["model_minus_base_logloss"] for s in st))
m["NTopStates"] = str(len(gs["top_states"]))
h = MF["by_user_past_mean_users_with_5plus_reviews"]["1-2"]
m["HarshN"], m["HarshObsOne"] = num(h["rows"]), pct(h["observed_share_1"])
m["HarshModelPOne"], m["HarshBasePOne"] = f(h["model_mean_p1"]), f(h["baseline_mean_p1"])
m["HarshObsFive"], m["HarshModelPFive"] = pct(h["observed_share_5"]), f(h["model_mean_p5"])

# ---------------------------------------------------------------- calibration, drift
cal = MF["calibration"]
m["ECEModel"], m["ECEBase"] = f(cal["ece_mean_over_stars_model"]), f(cal["ece_mean_over_stars_baseline"])
m["ECEOneModel"], m["ECEOneBase"] = f(cal["ece_model"]["1"]), f(cal["ece_baseline"]["1"])
m["ECEFourModel"], m["ECEFourBase"] = f(cal["ece_model"]["4"]), f(cal["ece_baseline"]["4"])
m["ECEFiveModel"], m["ECEFiveBase"] = f(cal["ece_model"]["5"]), f(cal["ece_baseline"]["5"])
assert max(cal["ece_model"], key=cal["ece_model"].get) == "5"  # "the largest error is at 5 stars"
dr = MF["drift"]
m["MeanPFiveTest"], m["MeanPFiveVal"] = f(dr["mean_predicted_probability_model"]["test"]["5"]), f(dr["mean_predicted_probability_model"]["val"]["5"])
m["ShareFiveTestRaw"], m["ShareFiveValRaw"] = f(dr["star_share"]["test"]["5"]), f(dr["star_share"]["val"]["5"])
m["ShareFiveLastTwelve"] = pct(dr["star_share"]["last_12_months_before_test"]["5"])
assert all(abs(dr["model_test_minus_val"][k] - (fin["test"][k] - tun["val"][k])) < 1e-12 for k in ("logloss", "accuracy", "mae"))
m["DriftTestMinusValLL"] = dif(fin["test"]["logloss"], tun["val"]["logloss"])  # from the printed values
m["DriftTestMinusValAcc"] = str(pnum(fin["test"]["accuracy"]) - pnum(tun["val"]["accuracy"]))
m["DriftTestMinusValMAE"] = dif(fin["test"]["mae"], tun["val"]["mae"])
m["CombValMinusTest"] = f(dr["baseline_val"]["logloss"] - dr["baseline_test"]["logloss"], 4)

# ---------------------------------------------------------------- confidently wrong
cw = MF["confident_wrong"]
assert cw["n"] == CW["n"] and CW["sample_seed"] == 0
m["CWRule"] = r"$\max_k P(k) \ge 0.6$ and $|\hat y - y| \ge 3$"
assert cw["rule"] == "max P >= 0.6 and |argmax - true stars| >= 3"
m["CWN"], m["CWShare"] = num(cw["n"]), pct(cw["share_of_test"])
m["CWNConfident"], m["CWShareConfident"] = num(cw["n_confident"]), pct(cw["share_of_test_confident"])
m["CWAccConfident"], m["CWMaxPConfident"] = pct(cw["accuracy_when_confident"]), f(cw["mean_max_p_when_confident"])
m["CWExpected"] = num(cw["expected_n_if_calibrated"])
assert cw["accuracy_when_confident"] < cw["mean_max_p_when_confident"] and cw["n"] > cw["expected_n_if_calibrated"]  # "overconfident"
nb = cw["n_by_predicted_and_true"]
m["CWFiveOne"], m["CWFiveTwo"] = num(nb["pred5_true1"]), num(nb["pred5_true2"])
m["CWOneFive"], m["CWOneFour"] = num(nb["pred1_true5"]), num(nb["pred1_true4"])
m["CWShareFiveLow"] = pct((nb["pred5_true1"] + nb["pred5_true2"]) / cw["n"])  # predicted 5 for a true 1 or 2
m["CWSampleSize"], m["CWSeed"] = str(len(CW["examples"])), str(CW["sample_seed"])
m["CWSampleSizeWord"] = WORD[len(CW["examples"])]  # for the start of a sentence or caption
m["CWNFivePred"] = str(sum(e["predicted_stars"] == 5 for e in CW["examples"]))

# ---------------------------------------------------------------- ablation, importance, coefficients
md, sp = A["models"], A["steps"]
for key, k in (("User", "user"), ("Rest", "restaurant"), ("UserRest", "user_restaurant"), ("All", "all")):
    m[f"Abl{key}LL"] = f(md[k]["logloss"], 4)
uxr = sp["add_user_x_restaurant"]
m["UxRGain"] = f"{uxr['logloss_reduction']:.5f}"
m["UxRGainLo"], m["UxRGainHi"] = (f"{x:.5f}" for x in uxr["ci95"])
m["UxRGainHist"] = f"{sp['add_user_x_restaurant_users_with_history']['logloss_reduction']:.5f}"
m["UxRGainNoHist"] = f"{sp['add_user_x_restaurant_users_without_history']['logloss_reduction']:.5f}"
m["UxRGainSeedOne"] = f"{A['fit_sample_variability']['add_user_x_restaurant']['logloss_reduction']:.5f}"
m["UxRTolerance"] = f"{IS['user_x_restaurant_gain_size']['equivalence_tolerance_nats']:g}"
# "statistically detectable" (95% CI above 0) but "well below" the equivalence tolerance
assert IS["user_x_restaurant_gain_measurable"] and uxr["ci95"][0] > 0 and IS["user_x_restaurant_gain_size"]["below_tolerance"]
m["UxRShareOfGain"] = pct(A["user_x_restaurant_share_of_gain_over_class_prior"], 2)
m["AblAddRest"] = f(sp["add_restaurant_to_user"]["logloss_reduction"])
m["AblAddUser"] = f(sp["add_user_to_restaurant"]["logloss_reduction"])
# Table 4 prints both the models' log losses (4 decimals) and these reductions: they must agree
assert m["AblAddRest"] == dif(md["user"]["logloss"], md["user_restaurant"]["logloss"], 4, show=3)
assert m["AblAddUser"] == dif(md["restaurant"]["logloss"], md["user_restaurant"]["logloss"], 4, show=3)
ub = CO["user_history_block"]
r_ = ub["corr_val_with_history"][ub["columns"].index("u_mean")]
rc, rp_ = r_[ub["columns"].index("ux_cat_mean")], r_[ub["columns"].index("ux_price_mean")]
m["CorrUxCat"], m["CorrUxPrice"] = f"{rc:.2f}", f"{rp_:.2f}"
for key, g in (("RestHist", "restaurant_rating_history"), ("UserHist", "user_rating_history"),
               ("UserAct", "user_activity"), ("Attr", "attributes"), ("Tags", "category_tags"),
               ("Dist", "ux_distance")):
    v = float(IMP[g]["logloss_increase_mean"])
    m[f"Imp{key}"] = f(v) if v >= 0.01 else f(v, 4)
assert [IMP[g]["rank"] for g in ("restaurant_rating_history", "user_rating_history", "user_activity")] == ["1", "2", "3"]
m["ImpBlockRest"] = f(IS["block_importance"]["restaurant"])
m["ImpBlockUser"] = f(IS["block_importance"]["user+user_x_restaurant"])
m["ImpMaxCrossR"] = f"{IS['max_cross_group_abs_r']['semantic']['max_abs_r']:.2f}"
m["ImpNGroups"] = str(sum(r["level"] == "semantic" for r in IMP.values()))
m["ImpRows"] = num(int(IMP["attributes"]["n_rows"]))
m["ImpRepeats"] = IMP["attributes"]["repeats"]
kf = CO["key_features"]
for key, c in (("RMean", "r_mean"), ("UMean", "u_mean"), ("UxCat", "ux_cat_mean"), ("UxPrice", "ux_price_mean"),
               ("UPOne", "u_p1"), ("UPFive", "u_p5")):
    m[f"Coef{key}"] = f"${kf[c]['contrast_5_minus_1']:+.2f}$"
assert [kf[c]["sign_matches_intuition"] for c in ("r_mean", "u_mean", "ux_cat_mean", "ux_price_mean", "u_p1", "u_p5")] \
    == [True, True, True, True, False, False]
je = IS["joint_effect_user_history_block"]
assert je["n_decile_steps_down"] == 0
m["JointExpLo"], m["JointExpHi"] = f"{je['pred_expected_stars_decile_1']:.2f}", f"{je['pred_expected_stars_decile_10']:.2f}"
m["JointActLo"], m["JointActHi"] = f"{je['actual_mean_stars_decile_1']:.2f}", f"{je['actual_mean_stars_decile_10']:.2f}"
m["JointPOneLo"], m["JointPOneHi"] = f(je["pred_p1_decile_1"]), f(je["pred_p1_decile_10"])
assert CO["sparsity"]["zero_in_all_classes"] == 0

# ---------------------------------------------------------------- write results.tex
bad = [k for k in m if not k.isalpha()]
assert not bad, f"macro names must be letters only: {bad}"
lines = ["% Generated by src/scripts/07_report_numbers.py from results/. Do not edit by hand."]
lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in m.items()]
(REP / "results.tex").write_text("\n".join(lines) + "\n")

# ---------------------------------------------------------------- tables
HEAD = "% Generated by src/scripts/07_report_numbers.py from results/. Do not edit by hand.\n"


def row(label, val, test, bold=False):
    b = (lambda s: f"\\textbf{{{s}}}") if bold else (lambda s: s)
    cells = []
    for d in (val, test):
        cells += ["n/a" if d.get("logloss") is None else b(f(d["logloss"])),
                  b(pct(d["accuracy"])), b(f(d["mae"]))]
    return f"{label} & " + " & ".join(cells) + r" \\"


bl = B["class_prior"]
rows = [row("Always 5 stars (point guess)",
            {"accuracy": bl["val"]["accuracy"], "mae": bl["val"]["always_5star_mae"]},
            {"accuracy": bl["test"]["accuracy"], "mae": bl["test"]["always_5star_mae"]})]
for k in ("class_prior", "user_mean", "restaurant_mean", "combination"):
    rows.append(row(B[k]["label"].replace("×", r"$\times$"), B[k]["val"], B[k]["test"]))
for key in ("logloss", "mae"):  # the bold row must really be the best in every column
    for sp_, d in (("val", tun["val"]), ("test", fin["test"])):
        assert all(d[key] < B[k][sp_][key] for k in ("class_prior", "user_mean", "restaurant_mean", "combination"))
for sp_, d in (("val", tun["val"]), ("test", fin["test"])):
    assert all(d["accuracy"] > B[k][sp_]["accuracy"] for k in ("class_prior", "user_mean", "restaurant_mean", "combination"))
    assert d["mae"] < B["class_prior"][sp_]["always_5star_mae"]
rows.append(r"\midrule")
rows.append(row("Softmax regression (ours)", tun["val"], fin["test"], bold=True))
(REP / "tab_results.tex").write_text(HEAD + "\n".join([
    r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
    r" & \multicolumn{3}{c}{Validation (fit on train)} & \multicolumn{3}{c}{Test (refit on train + val)} \\",
    r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
    r"Method & Log loss & Accuracy & MAE & Log loss & Accuracy & MAE \\", r"\midrule", *rows,
    r"\bottomrule", r"\end{tabular}"]) + "\n")

# tuning steps (b) class weights and (c) minimum tag frequency
def bold(v, sel):
    return f"\\textbf{{{v}}}" if sel else v


tr = [r"\multicolumn{3}{@{}l}{\textit{(b) class weights}} \\"]
for k, lab in (("none", "none"), ("balanced", "balanced"), ("recent_prior", "recent prior")):
    tr.append(f"\\quad {lab} & {M['n_features_in']} & {bold(f(cwv[k], 5), k == hp['class_weight'])} \\\\")
tr.append(r"\multicolumn{3}{@{}l}{\textit{(c) minimum tag frequency}} \\")
for k in ("500", "2000", "5000"):
    tr.append(f"\\quad {num(int(k))} restaurants & {mt[k]['n_features']} & "
              f"{bold(f(mt[k]['val_logloss'], 5), int(k) == hp['min_tag'])} \\\\")
(REP / "tab_tuning.tex").write_text(HEAD + "\n".join([
    r"\begin{tabular}{@{}lrr@{}}", r"\toprule",
    r"Setting & Columns & Val.\ log loss \\", r"\midrule", *tr, r"\bottomrule", r"\end{tabular}"]) + "\n")

# ablation: models (top tabular) and the log-loss reduction of each step with its CI (bottom tabular)
ar = []
for k, lab in (("user", "User only"), ("restaurant", "Restaurant only"), ("user_restaurant", "User + restaurant"),
               ("all", r"User + restaurant + user $\times$ restaurant (tuned)")):
    d = md[k]
    ar.append(f"{lab} & {d['n_features']} & {f(d['logloss'], 4)} & {pct(d['accuracy'])} & {f(d['mae'])} \\\\")
steps = []
for k, lab in (("add_restaurant_to_user", "User $\\to$ + restaurant"),
               ("add_user_to_restaurant", "Restaurant $\\to$ + user"),
               ("add_user_x_restaurant", r"User + restaurant $\to$ + user $\times$ restaurant"),
               ("add_user_x_restaurant_users_with_history", r"\quad reviews by users with history"),
               ("add_user_x_restaurant_users_without_history", r"\quad reviews by users without history")):
    st_ = sp[k]
    dd = 3 if st_["logloss_reduction"] > 0.01 else 5
    steps.append(f"{lab} & {num(st_['n_reviews'])} & {st_['logloss_reduction']:.{dd}f} & "
                 f"[{st_['ci95'][0]:.{dd}f}, {st_['ci95'][1]:.{dd}f}] \\\\")
# both tabulars span the full line width, so the two parts of the table line up
(REP / "tab_ablation.tex").write_text(HEAD + "\n".join([
    r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrr@{}}", r"\toprule",
    r"Feature groups & Columns & Val.\ log loss & Accuracy & MAE \\", r"\midrule", *ar,
    r"\bottomrule", r"\end{tabular*}", "", r"\medskip", "",
    r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrr@{}}", r"\toprule",
    r"Step & Val.\ reviews & Log-loss reduction & 95\% CI \\", r"\midrule", *steps,
    r"\bottomrule", r"\end{tabular*}"]) + "\n")

print(f"wrote {len(m)} macros to report/results.tex and 3 tables")
