"""Association rule mining engine (Apriori) and decision-support helpers.

Self-contained (numpy + pandas only) so it is easy to test and explain
during the defense. Items are written as "column=value".
"""
from __future__ import annotations

import itertools
from collections import defaultdict

import numpy as np
import pandas as pd

LABELS = {
    "shs_strand": "SHS strand",
    "shs_gwa_band": "SHS GWA",
    "acat_band": "ACAT band",
    "shs_school_type": "SHS school type",
    "municipality": "Municipality",
    "household_income_bracket": "Household income",
    "career_interest_area": "Career interest",
    "scholarship_grantee": "Scholarship grantee",
    "sex": "Sex",
    "strand_program_aligned": "Strand-program aligned",
    "enrolled_program": "Enrolled program",
    "first_year_standing": "First-year standing",
    "retained_to_year2": "Retained to year 2",
    "shifted_program": "Shifted program",
    "campus": "Campus",
}


def split_item(item: str) -> tuple[str, str]:
    col, val = item.split("=", 1)
    return col, val


def pretty_item(item: str) -> str:
    col, val = split_item(item)
    return f"{LABELS.get(col, col)}: {val}"


# ----------------------------------------------------------------- Apriori
def make_item_matrix(df: pd.DataFrame, columns: list[str]):
    """One-hot boolean matrix. Returns (X, items, column_of_item)."""
    parts: dict[str, np.ndarray] = {}
    for c in columns:
        s = df[c].astype(str)
        for v in sorted(s.unique()):
            parts[f"{c}={v}"] = (s == v).to_numpy()
    items = list(parts)
    if items:
        X = np.column_stack([parts[i] for i in items])
    else:
        X = np.zeros((len(df), 0), dtype=bool)
    col_of = np.array([i.split("=", 1)[0] for i in items])
    return X, items, col_of


def apriori(X: np.ndarray, col_of: np.ndarray, min_support: float, max_len: int):
    """Level-wise Apriori (Agrawal & Srikant, 1994).

    Returns {tuple_of_item_indexes: absolute_count}. Two items from the same
    column are never combined (a student has one value per attribute).
    """
    n = X.shape[0]
    if n == 0:
        return {}
    min_count = max(1, int(np.ceil(min_support * n)))
    counts = X.sum(axis=0)
    current = {(i,): int(counts[i]) for i in range(X.shape[1]) if counts[i] >= min_count}
    result = dict(current)
    k = 1
    while current and k < max_len:
        # group itemsets by their (k-1)-prefix to join them efficiently
        groups: dict[tuple, list[int]] = defaultdict(list)
        for t in sorted(current):
            groups[t[:-1]].append(t[-1])
        frequent_prev = set(current)
        candidates = []
        for prefix, lasts in groups.items():
            for a, b in itertools.combinations(lasts, 2):
                if col_of[a] == col_of[b]:
                    continue
                cand = prefix + (a, b)
                if any(col_of[x] == col_of[y] for x, y in itertools.combinations(cand, 2)):
                    continue
                # Apriori pruning: every k-subset must be frequent
                if all(cand[:j] + cand[j + 1:] in frequent_prev for j in range(len(cand))):
                    candidates.append(cand)
        nxt = {}
        for cand in candidates:
            c = int(np.logical_and.reduce(X[:, list(cand)], axis=1).sum())
            if c >= min_count:
                nxt[cand] = c
        result.update(nxt)
        current = nxt
        k += 1
    return result


def mine_rules(
    df: pd.DataFrame,
    antecedent_cols: list[str],
    consequent_cols: list[str],
    min_support: float = 0.03,
    min_confidence: float = 0.4,
    min_lift: float = 1.1,
    max_len: int = 3,
    target_items: list[str] | None = None,
    require_ante_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Mine rules X -> y with a single-item consequent.

    antecedent_cols : attributes allowed on the left side
    consequent_cols : attributes allowed on the right side
    target_items    : optional whitelist of consequent items, e.g.
                      ["first_year_standing=Good"]
    require_ante_cols: attributes that must appear on the left side
    """
    antecedent_cols = list(antecedent_cols)
    consequent_cols = list(consequent_cols)
    cols = list(dict.fromkeys(antecedent_cols + consequent_cols))
    X, items, col_of = make_item_matrix(df, cols)
    itemsets = apriori(X, col_of, min_support, max_len)
    n = len(df)
    ante_ok = set(antecedent_cols)
    cons_ok = set(consequent_cols)
    need = set(require_ante_cols or [])
    rows = []
    for t, cnt in itemsets.items():
        if len(t) < 2:
            continue
        for c in t:
            cons_item = items[c]
            if col_of[c] not in cons_ok:
                continue
            if target_items and cons_item not in target_items:
                continue
            ante = tuple(x for x in t if x != c)
            ante_cols = {col_of[a] for a in ante}
            if not ante_cols <= ante_ok or not need <= ante_cols:
                continue
            n_ante = itemsets[ante]
            n_cons = itemsets[(c,)]
            conf = cnt / n_ante
            sup_c = n_cons / n
            lift = conf / sup_c
            if conf < min_confidence or lift < min_lift:
                continue
            conviction = (1 - sup_c) / (1 - conf) if conf < 1 else np.inf
            ante_items = frozenset(items[a] for a in ante)
            rows.append(
                {
                    "antecedents": " AND ".join(sorted(ante_items)),
                    "consequent": cons_item,
                    "n_antecedent": n_ante,
                    "n_rule": cnt,
                    "support": cnt / n,
                    "confidence": conf,
                    "lift": lift,
                    "conviction": conviction,
                    "_ante": ante_items,
                }
            )
    cols_out = ["antecedents", "consequent", "n_antecedent", "n_rule", "support",
                "confidence", "lift", "conviction", "_ante"]
    out = pd.DataFrame(rows, columns=cols_out)
    if len(out):
        out = out.sort_values(["lift", "confidence", "n_rule"], ascending=False).reset_index(drop=True)
    return out


def display_rules(rules: pd.DataFrame, max_rows: int = 300) -> pd.DataFrame:
    """Readable copy for tables and CSV export."""
    if rules.empty:
        return rules.drop(columns=[c for c in rules.columns if c.startswith("_")])
    out = rules.drop(columns=[c for c in rules.columns if c.startswith("_")]).head(max_rows).copy()
    out["antecedents"] = out["antecedents"].map(lambda s: " AND ".join(pretty_item(x) for x in s.split(" AND ")))
    out["consequent"] = out["consequent"].map(pretty_item)
    out["conviction"] = out["conviction"].replace(np.inf, np.nan)
    for c in ["support", "confidence", "lift", "conviction"]:
        out[c] = out[c].round(3)
    return out


# ------------------------------------------------------ plain-language text
def describe_consequent(item: str) -> str:
    col, val = split_item(item)
    if col == "enrolled_program":
        return f"enrolled in {val}"
    if col == "first_year_standing":
        return f"had a '{val}' first-year standing"
    if col == "retained_to_year2":
        return "were retained to year 2" if val == "Yes" else "were not retained to year 2"
    if col == "shifted_program":
        return "shifted to another program" if val == "Yes" else "stayed in their program"
    return f"{LABELS.get(col, col)} = {val}"


def explain_rule(row) -> str:
    ante = " and ".join(pretty_item(a) for a in sorted(row["_ante"]))
    base = row["confidence"] / row["lift"]
    return (
        f"Among {int(row['n_antecedent'])} students with **{ante}**, "
        f"**{row['confidence']:.0%}** {describe_consequent(row['consequent'])}. "
        f"Overall, {base:.0%} of students did, so this group is **{row['lift']:.2f}x** "
        f"the usual rate (rule seen in {int(row['n_rule'])} students)."
    )


# --------------------------------------------------------- recommendation
def recommend_programs(profile_items: set[str], rules_a: pd.DataFrame, rules_b: pd.DataFrame,
                       outcome_item: str = "first_year_standing=Good") -> pd.DataFrame:
    """Rank programs for one student profile.

    match   = best confidence of a Type A rule (profile -> program) whose
              antecedent is contained in the profile
    outcome = best confidence of a Type B rule (profile + program -> good
              outcome) whose antecedent is contained in profile + program
    """
    profile_items = set(profile_items)
    match: dict[str, tuple[float, str, int]] = {}
    for _, r in rules_a.iterrows():
        if r["_ante"] <= profile_items:
            prog = split_item(r["consequent"])[1]
            if prog not in match or r["confidence"] > match[prog][0]:
                match[prog] = (r["confidence"], r["antecedents"], int(r["n_antecedent"]))
    outcome: dict[str, tuple[float, int]] = {}
    for _, r in rules_b.iterrows():
        if r["consequent"] != outcome_item:
            continue
        progs = [split_item(a)[1] for a in r["_ante"] if a.startswith("enrolled_program=")]
        if not progs:
            continue
        prog = progs[0]
        if r["_ante"] <= (profile_items | {f"enrolled_program={prog}"}):
            if prog not in outcome or r["confidence"] > outcome[prog][0]:
                outcome[prog] = (r["confidence"], int(r["n_antecedent"]))
    rows = []
    for prog in sorted(set(match) | set(outcome)):
        m = match.get(prog)
        o = outcome.get(prog)
        rows.append({
            "program": prog,
            "match": m[0] if m else np.nan,
            "students_in_match_rule": m[2] if m else np.nan,
            "good_outcome_rate": o[0] if o else np.nan,
            "students_in_outcome_rule": o[1] if o else np.nan,
            "score": (m[0] * o[0]) if (m and o) else np.nan,
        })
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["has_both"] = out["score"].notna()
    out = out.sort_values(["has_both", "score", "match"], ascending=[False, False, False]).drop(columns="has_both")
    return out.reset_index(drop=True)


# ------------------------------------------------------------- evaluation
def holdout_type_a(df, antecedent_cols, min_support, min_confidence, min_lift, max_len,
                   top_n=3, year_col="academic_year"):
    """Train on earlier cohorts, test on the latest cohort."""
    years = sorted(df[year_col].astype(str).unique())
    if len(years) < 2:
        return None
    test_year = years[-1]
    train = df[df[year_col].astype(str) != test_year]
    test = df[df[year_col].astype(str) == test_year]
    rules = mine_rules(train, antecedent_cols, ["enrolled_program"], min_support,
                       min_confidence, min_lift, max_len)
    baseline_top = list(train["enrolled_program"].value_counts().index[:top_n])
    hits = covered = covered_hits = base_hits = 0
    rule_list = [(r["_ante"], split_item(r["consequent"])[1], r["confidence"]) for _, r in rules.iterrows()]
    for _, row in test.iterrows():
        profile = {f"{c}={row[c]}" for c in antecedent_cols}
        scores: dict[str, float] = {}
        for ante, prog, conf in rule_list:
            if ante <= profile and conf > scores.get(prog, 0):
                scores[prog] = conf
        actual = row["enrolled_program"]
        if scores:
            covered += 1
            top = sorted(scores, key=scores.get, reverse=True)[:top_n]
            if actual in top:
                hits += 1
                covered_hits += 1
        if actual in baseline_top:
            base_hits += 1
    n_test = len(test)
    return {
        "test_year": test_year,
        "n_train": len(train),
        "n_test": n_test,
        "n_rules": len(rules),
        "top_n": top_n,
        "coverage": covered / n_test if n_test else np.nan,
        "hit_rate_all": hits / n_test if n_test else np.nan,
        "hit_rate_covered": covered_hits / covered if covered else np.nan,
        "baseline_hit_rate": base_hits / n_test if n_test else np.nan,
    }


# ------------------------------------------------------- decision support
def program_summary(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("enrolled_program")
    out = pd.DataFrame({
        "students": g.size(),
        "good_standing_rate": g["first_year_standing"].apply(lambda s: (s == "Good").mean()),
        "at_risk_rate": g["first_year_standing"].apply(lambda s: (s == "At Risk").mean()),
        "retention_rate": g["retained_to_year2"].apply(lambda s: (s == "Yes").mean()),
        "shift_rate": g["shifted_program"].apply(lambda s: (s == "Yes").mean()),
        "misaligned_strand_rate": g["strand_program_aligned"].apply(lambda s: (s == "No").mean()),
        "avg_first_year_gwa": g["first_year_gwa"].mean(),
    }).reset_index()
    return out.sort_values("students", ascending=False).reset_index(drop=True)


def suggest_actions(row, at_risk_limit=0.10, retention_floor=0.90, shift_limit=0.08, misaligned_limit=0.5):
    """Rule-based management suggestions with the threshold shown to the user."""
    acts = []
    if row["at_risk_rate"] > at_risk_limit:
        acts.append("Plan tutorial/academic support (at-risk share above limit)")
    if row["retention_rate"] < retention_floor:
        acts.append("Review retention program (retention below floor)")
    if row["shift_rate"] > shift_limit:
        acts.append("Strengthen pre-enrollment counseling (high shifting)")
    if row["misaligned_strand_rate"] > misaligned_limit:
        acts.append("Offer bridging/orientation for non-aligned SHS strands")
    return "; ".join(acts) if acts else "No flag at current thresholds"
