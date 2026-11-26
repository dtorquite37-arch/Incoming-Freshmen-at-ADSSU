"""Freshman Program Advisor - Interactive Decision Support Dashboard (ADSSU).

Run locally:  streamlit run app.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

import report
import rules_engine as eng

st.set_page_config(page_title="ADSSU Program Advisor Dashboard", layout="wide")

DATA_PATH = Path(__file__).parent / "data" / "adssu_freshman_mock_dataset_cleaned.csv"
REQUIRED = [
    "student_id", "academic_year", "sex", "age_at_entry", "municipality", "shs_school_type", "shs_strand",
    "shs_gwa", "shs_gwa_band", "acat_score", "acat_band", "first_choice_program", "enrolled_program", "campus",
    "college", "strand_program_aligned", "scholarship_grantee", "household_income_bracket", "career_interest_area",
    "first_sem_gwa", "second_sem_gwa", "first_year_gwa", "first_year_standing", "retained_to_year2", "shifted_program",
]
PROFILE_OPTIONS = ["shs_strand", "shs_gwa_band", "acat_band", "shs_school_type", "career_interest_area",
                   "household_income_bracket", "municipality", "sex"]
PROFILE_DEFAULT = ["shs_strand", "shs_gwa_band", "acat_band", "shs_school_type", "career_interest_area"]


# ------------------------------------------------------------------ data
@st.cache_data
def load_default() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in df.columns:
        if df[c].dtype == object or str(df[c].dtype).startswith("str"):
            df[c] = df[c].astype(str).str.strip().replace({"nan": "Not Specified", "": "Not Specified"})
    for c in ["age_at_entry", "shs_gwa", "acat_score", "first_sem_gwa", "second_sem_gwa", "first_year_gwa"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


# --------------------------------------------------------------- sidebar
st.sidebar.title("Program Advisor")
source = st.sidebar.radio("Data source", ["Sample (mock) dataset", "Upload my own CSV"])
if source == "Upload my own CSV":
    up = st.sidebar.file_uploader("CSV with the 25 required columns", type="csv")
    if up is None:
        st.info("Upload a CSV to begin, or switch to the sample dataset. Uploaded data stays in this session only.")
        st.stop()
    raw = pd.read_csv(up)
    missing_cols = [c for c in REQUIRED if c not in raw.columns]
    if missing_cols:
        st.error("Missing required columns: " + ", ".join(missing_cols))
        st.stop()
    is_mock = False
else:
    raw = load_default()
    is_mock = True
data = prepare(raw)

st.sidebar.subheader("Filters")
years = sorted(data["academic_year"].unique())
sel_years = st.sidebar.multiselect("Academic year", years, default=years)
campuses = sorted(data["campus"].unique())
sel_campus = st.sidebar.multiselect("Campus", campuses, default=campuses)
strands = sorted(data["shs_strand"].unique())
sel_strands = st.sidebar.multiselect("SHS strand", strands, default=strands)
df = data[data["academic_year"].isin(sel_years) & data["campus"].isin(sel_campus) & data["shs_strand"].isin(sel_strands)]

st.sidebar.subheader("Mining settings")
profile_cols = st.sidebar.multiselect(
    "Student profile attributes", PROFILE_OPTIONS, default=PROFILE_DEFAULT,
    help="Sex is off by default. Use it only for fairness checks, not for recommending programs.")
min_sup = st.sidebar.slider("Minimum support", 0.005, 0.10, 0.01, 0.005)
min_conf = st.sidebar.slider("Minimum confidence (profile -> program)", 0.05, 0.90, 0.15, 0.05)
min_lift = st.sidebar.slider("Minimum lift", 1.0, 3.0, 1.2, 0.1)
max_len = st.sidebar.slider("Max items per rule", 2, 4, 3)
conf_b = st.sidebar.slider("Minimum confidence (program -> outcome)", 0.30, 0.90, 0.50, 0.05)

st.title("College Program Recommendation and Student Profile Pattern Mining")
st.caption("Association rule mining (Apriori) with an interactive decision support dashboard for incoming freshmen at ADSSU")
if is_mock:
    st.warning("You are viewing a MOCK (synthetic) dataset used to test the system. "
               "Nothing here describes real ADSSU students.")
if len(df) < 100:
    st.warning(f"Only {len(df)} students match the filters. Rules from small groups are unreliable.")
if not profile_cols:
    st.error("Select at least one student profile attribute in the sidebar.")
    st.stop()


# ---------------------------------------------------------------- mining
@st.cache_data(show_spinner="Mining rules...")
def run_mining(frame, pcols, sup, conf, lift, mlen, conf_out):
    pcols = list(pcols)
    a = eng.mine_rules(frame, pcols, ["enrolled_program"], sup, conf, lift, mlen)
    b = eng.mine_rules(frame, pcols + ["enrolled_program"], ["first_year_standing", "retained_to_year2"],
                       sup, conf_out, 1.0, mlen + 1,
                       target_items=["first_year_standing=Good", "retained_to_year2=Yes"],
                       require_ante_cols=["enrolled_program"])
    return a, b


@st.cache_data(show_spinner="Mining risk patterns...")
def run_risk(frame, pcols, sup, lift, mlen, outcome_item):
    col = eng.split_item(outcome_item)[0]
    return eng.mine_rules(frame, list(pcols) + ["enrolled_program"], [col], sup, 0.15, lift, mlen + 1,
                          target_items=[outcome_item], require_ante_cols=["enrolled_program"])


@st.cache_data(show_spinner="Validating on the latest cohort...")
def run_holdout(frame, pcols, sup, conf, lift, mlen, top_n):
    return eng.holdout_type_a(frame, list(pcols), sup, conf, lift, mlen, top_n)


rules_a, rules_b = run_mining(df, tuple(profile_cols), min_sup, min_conf, min_lift, max_len, conf_b)
programs = eng.program_summary(df)

tabs = st.tabs(["1. Data Exploration", "2. Data Mining Analysis", "3. Interactive Visualization",
                "4. Interpretation and Insights", "5. Decision Support", "6. Reporting"])

# ------------------------------------------------- 1. Data Exploration
with tabs[0]:
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Students", f"{len(df):,}")
    c2.metric("Programs", df["enrolled_program"].nunique())
    c3.metric("Good first-year standing", f"{(df['first_year_standing'] == 'Good').mean():.0%}")
    c4.metric("Retained to year 2", f"{(df['retained_to_year2'] == 'Yes').mean():.0%}")
    c5.metric("Shifted program", f"{(df['shifted_program'] == 'Yes').mean():.0%}")

    st.subheader("Summary statistics")
    num_cols = ["age_at_entry", "shs_gwa", "acat_score", "first_sem_gwa", "second_sem_gwa", "first_year_gwa"]
    st.dataframe(df[num_cols].describe().T.round(2))

    st.subheader("Missing values (before cleaning)")
    miss = raw.isna().sum().reset_index()
    miss.columns = ["column", "missing"]
    miss["percent"] = (miss["missing"] / max(len(raw), 1) * 100).round(2)
    st.dataframe(miss[miss["missing"] > 0] if (miss["missing"] > 0).any() else miss.head(0))
    if not (miss["missing"] > 0).any():
        st.caption("No missing values in this file (the sample file was already cleaned).")

    st.subheader("Distributions")
    attr = st.selectbox("Attribute", ["enrolled_program", "shs_strand", "shs_gwa_band", "acat_band", "shs_school_type",
                                      "municipality", "career_interest_area", "first_year_standing", "shs_gwa",
                                      "acat_score", "first_year_gwa"])
    if pd.api.types.is_numeric_dtype(df[attr]):
        st.plotly_chart(px.histogram(df, x=attr, nbins=30, title=f"Distribution of {attr}"))
    else:
        vc = df[attr].value_counts().reset_index()
        vc.columns = [attr, "students"]
        st.plotly_chart(px.bar(vc, x=attr, y="students", title=f"Students by {attr}"))

    st.subheader("Enrollment trend by academic year")
    trend = df.groupby(["academic_year", "enrolled_program"]).size().reset_index(name="students")
    st.plotly_chart(px.line(trend, x="academic_year", y="students", color="enrolled_program", markers=True))

# ------------------------------------------------ 2. Data Mining Analysis
with tabs[1]:
    st.markdown(
        "**Algorithm:** Apriori (Agrawal & Srikant, 1994). **Type A rules** link a student profile to the program "
        "students enrolled in. **Type B rules** link a profile plus a program to a good outcome (Good standing or "
        "retained). Only Type B evidence is used to judge program fit.")
    m1, m2, m3 = st.columns(3)
    m1.metric("Type A rules (profile -> program)", len(rules_a))
    m2.metric("Type B rules (profile + program -> outcome)", len(rules_b))
    m3.metric("Profile attributes used", len(profile_cols))

    st.subheader("Type A rules")
    st.dataframe(eng.display_rules(rules_a))
    st.subheader("Type B rules")
    st.dataframe(eng.display_rules(rules_b))

    st.subheader("Evaluation: hold-out validation")
    top_n = st.number_input("Top-N programs to recommend", 1, 5, 3)
    ho = run_holdout(df, tuple(profile_cols), min_sup, min_conf, min_lift, max_len, int(top_n))
    if ho is None:
        st.info("At least two academic years are needed for hold-out validation.")
    else:
        h1, h2, h3, h4 = st.columns(4)
        h1.metric(f"Hit rate (top {ho['top_n']})", f"{ho['hit_rate_all']:.0%}")
        h2.metric("Coverage", f"{ho['coverage']:.0%}")
        h3.metric("Baseline: most popular programs", f"{ho['baseline_hit_rate']:.0%}")
        h4.metric("Test cohort", f"{ho['test_year']} (n={ho['n_test']})")
        st.caption("Rules are mined on earlier cohorts only. A hit means the program the student actually enrolled in "
                   "appears among the recommended top-N. The model is useful only if it beats the baseline.")

    st.subheader("Complementary technique: K-means clustering")
    k = st.slider("Number of clusters (k)", 2, 8, 4)
    feat = ["shs_gwa", "acat_score", "age_at_entry"]
    X = StandardScaler().fit_transform(df[feat].fillna(df[feat].median()))
    if len(df) > k:
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
        clusters_df = df.assign(cluster=("Cluster " + (km.labels_ + 1).astype(str)))
        st.metric("Silhouette score", f"{silhouette_score(X, km.labels_):.2f}")
        prof = clusters_df.groupby("cluster").agg(
            students=("student_id", "count"), avg_shs_gwa=("shs_gwa", "mean"),
            avg_acat=("acat_score", "mean"), avg_age=("age_at_entry", "mean"),
            good_standing=("first_year_standing", lambda s: (s == "Good").mean())).round(2)
        st.dataframe(prof)
    else:
        clusters_df = None
        st.info("Not enough students for this k.")

# ------------------------------------------ 3. Interactive Visualization
with tabs[2]:
    which = st.radio("Rule set", ["Type A (profile -> program)", "Type B (profile + program -> outcome)"], horizontal=True)
    rs = rules_a if which.startswith("Type A") else rules_b
    if rs.empty:
        st.info("No rules at the current thresholds. Lower support, confidence, or lift in the sidebar.")
    else:
        plot = rs.head(500).copy()
        plot["rule"] = plot["antecedents"].map(lambda s: " AND ".join(eng.pretty_item(x) for x in s.split(" AND "))) \
            + " -> " + plot["consequent"].map(eng.pretty_item)
        st.plotly_chart(px.scatter(plot, x="support", y="confidence", color="lift", size="n_rule",
                                   hover_name="rule", title="Rules: support vs confidence (color = lift)"))

    st.subheader("SHS strand vs enrolled program (share of each strand)")
    ct = pd.crosstab(df["shs_strand"], df["enrolled_program"], normalize="index").round(3)
    st.plotly_chart(px.imshow(ct, aspect="auto", color_continuous_scale="Greens",
                              labels=dict(color="Share")))

    st.subheader("Drill-down: strand -> program -> first-year standing")
    st.plotly_chart(px.sunburst(df, path=["shs_strand", "enrolled_program", "first_year_standing"]))

    st.subheader("Program comparison")
    metric = st.selectbox("Metric", ["good_standing_rate", "retention_rate", "shift_rate", "at_risk_rate",
                                     "misaligned_strand_rate", "avg_first_year_gwa", "students"])
    st.plotly_chart(px.bar(programs.sort_values(metric), x=metric, y="enrolled_program", orientation="h"))

    if clusters_df is not None:
        st.subheader("Student clusters (K-means)")
        st.plotly_chart(px.scatter(clusters_df, x="shs_gwa", y="acat_score", color="cluster", opacity=0.7))

# -------------------------------------------- 4. Interpretation and Insights
with tabs[3]:
    which_i = st.radio("Explain which rules?", ["Type A (profile -> program)", "Type B (profile + program -> outcome)"],
                       horizontal=True, key="interp")
    rs_i = rules_a if which_i.startswith("Type A") else rules_b
    sort_by = st.selectbox("Sort by", ["lift", "confidence", "n_rule"])
    n_show = st.slider("Number of rules to explain", 3, 25, 8)
    if rs_i.empty:
        st.info("No rules at the current thresholds.")
    else:
        for _, r in rs_i.sort_values(sort_by, ascending=False).head(n_show).iterrows():
            st.info(eng.explain_rule(r))
    st.caption("Lift above 1 means the pattern is more common than usual. Association is not causation.")

# ------------------------------------------------------ 5. Decision Support
with tabs[4]:
    st.subheader("A. Freshman program advisor")
    st.caption("Enter a student's profile. The advisor lists programs that similar past students enrolled in and how "
               "they performed. This is advice for a counselor conversation, not an admission decision.")
    cols = st.columns(min(len(profile_cols), 5))
    chosen = {}
    for i, c in enumerate(profile_cols):
        with cols[i % len(cols)]:
            chosen[c] = st.selectbox(eng.LABELS.get(c, c), sorted(df[c].unique()), key=f"adv_{c}")
    profile_items = {f"{c}={v}" for c, v in chosen.items()}
    rec = eng.recommend_programs(profile_items, rules_a, rules_b)
    if rec.empty:
        st.info("No rule matches this profile at the current thresholds. Lower the thresholds in the sidebar.")
    else:
        view = rec.rename(columns={
            "program": "Program", "match": "Similar students who enrolled here",
            "students_in_match_rule": "n (match)", "good_outcome_rate": "Reached Good standing",
            "students_in_outcome_rule": "n (outcome)", "score": "Ranking score"})
        for c in ["Similar students who enrolled here", "Reached Good standing"]:
            view[c] = view[c].map(lambda x: "" if pd.isna(x) else f"{x:.0%}")
        view["Ranking score"] = view["Ranking score"].map(lambda x: "" if pd.isna(x) else f"{x:.2f}")
        st.dataframe(view.head(8))
        st.caption("Ranking score = match x good-outcome rate. Programs with only one kind of evidence are listed "
                   "after those with both. Blank means no rule met the thresholds.")

    st.subheader("B. Program monitoring and suggested actions")
    t1, t2, t3, t4 = st.columns(4)
    at_risk_limit = t1.slider("At-risk share limit", 0.02, 0.30, 0.10, 0.01)
    ret_floor = t2.slider("Retention floor", 0.70, 0.99, 0.90, 0.01)
    shift_limit = t3.slider("Shifting limit", 0.02, 0.30, 0.08, 0.01)
    mis_limit = t4.slider("Non-aligned strand limit", 0.20, 0.90, 0.50, 0.05)
    prog_view = programs.copy()
    prog_view["actions"] = prog_view.apply(
        lambda r: eng.suggest_actions(r, at_risk_limit, ret_floor, shift_limit, mis_limit), axis=1)
    show = prog_view.copy()
    for c in ["good_standing_rate", "at_risk_rate", "retention_rate", "shift_rate", "misaligned_strand_rate"]:
        show[c] = (show[c] * 100).round(1)
    st.dataframe(show.rename(columns={
        "good_standing_rate": "good_standing_%", "at_risk_rate": "at_risk_%", "retention_rate": "retention_%",
        "shift_rate": "shift_%", "misaligned_strand_rate": "non_aligned_%"}))

    st.subheader("C. Profiles linked to weaker outcomes")
    outcome_choice = st.selectbox("Outcome to investigate", ["first_year_standing=At Risk", "retained_to_year2=No",
                                                              "shifted_program=Yes"])
    risk_sup = st.slider("Minimum support for risk rules", 0.002, 0.05, 0.005, 0.001,
                         help="Rare outcomes need a lower support, but rules from very few students are weak evidence.")
    risk = run_risk(df, tuple(profile_cols), risk_sup, 1.2, max_len, outcome_choice)
    if risk.empty:
        st.info("No profile-program combination met the thresholds for this outcome. Try a lower support or another outcome.")
    else:
        for _, r in risk.head(6).iterrows():
            st.warning(eng.explain_rule(r))
        st.caption("Small groups: check the number of students in each rule before acting.")

# ------------------------------------------------------------ 6. Reporting
with tabs[5]:
    st.subheader("Download analytical reports")
    summary = {
        "Students analysed": f"{len(df):,}",
        "Academic years": ", ".join(sel_years),
        "Profile attributes": ", ".join(profile_cols),
        "Minimum support / confidence / lift": f"{min_sup} / {min_conf} / {min_lift}",
        "Type A rules": len(rules_a),
        "Type B rules": len(rules_b),
    }
    ho_rep = run_holdout(df, tuple(profile_cols), min_sup, min_conf, min_lift, max_len, 3)
    prog_report = programs.copy()
    prog_report["actions"] = prog_report.apply(eng.suggest_actions, axis=1)
    pretty_a = rules_a.assign(
        antecedents=rules_a["antecedents"].map(lambda s: " AND ".join(eng.pretty_item(x) for x in s.split(" AND "))),
        consequent=rules_a["consequent"].map(eng.pretty_item)) if len(rules_a) else rules_a
    pretty_b = rules_b.assign(
        antecedents=rules_b["antecedents"].map(lambda s: " AND ".join(eng.pretty_item(x) for x in s.split(" AND "))),
        consequent=rules_b["consequent"].map(eng.pretty_item)) if len(rules_b) else rules_b
    pdf_bytes = report.build_pdf(summary, pretty_a, pretty_b, prog_report, ho_rep, is_mock)
    st.download_button("Download PDF report", pdf_bytes, "program_advisor_report.pdf", "application/pdf")
    st.download_button("Download Type A rules (CSV)", eng.display_rules(rules_a, 5000).to_csv(index=False),
                       "rules_type_a.csv", "text/csv")
    st.download_button("Download Type B rules (CSV)", eng.display_rules(rules_b, 5000).to_csv(index=False),
                       "rules_type_b.csv", "text/csv")
    st.download_button("Download program summary (CSV)", prog_report.to_csv(index=False),
                       "program_summary.csv", "text/csv")
    if is_mock:
        st.caption("These files come from the mock dataset and must not be presented as real findings.")
