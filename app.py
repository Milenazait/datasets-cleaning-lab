"""Interactive Streamlit dashboard for the Datasets Cleaning Lab repository."""

from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

DATA_DIR = Path(__file__).resolve().parent / "data"
RAW_HOUSING_PATH = DATA_DIR / "raw" / "housing_2026.csv"
CLEAN_HOUSING_PATH = DATA_DIR / "processed" / "housing_2026_cleaned.csv"
CLEAN_TELCO_PATH = DATA_DIR / "processed" / "telcocustomerchurn.csv"

CHURN_COLORS = alt.Scale(domain=["No", "Yes"], range=["#2A9D8F", "#E76F51"])
YES_NO_COLORS = alt.Scale(domain=["no", "yes"], range=["#8D99AE", "#2A9D8F"])


def format_millions(value: float) -> str:
    """Format large currency numbers in millions for compact KPI display."""
    return f"{value / 1e6:.2f}M"


@st.cache_data
def load_datasets() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load raw and processed datasets from the repository data folder."""
    housing_raw = pd.read_csv(RAW_HOUSING_PATH)
    housing_clean = pd.read_csv(CLEAN_HOUSING_PATH)
    telco = pd.read_csv(CLEAN_TELCO_PATH)
    return housing_raw, housing_clean, telco


def render_cleaning_lab(
    housing_raw: pd.DataFrame,
    housing_clean: pd.DataFrame,
    telco: pd.DataFrame,
) -> None:
    """Show a before-vs-after data cleaning comparison across the project datasets."""
    st.subheader("Before vs. After Data Cleaning")
    st.caption(
        "Compare the raw Housing 2026 dataset against the cleaned output, and review the "
        "standardized Telco Customer Churn dataset."
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Housing Raw Rows", f"{len(housing_raw):,}")
    col2.metric(
        "Housing Cleaned Rows",
        f"{len(housing_clean):,}",
        delta=f"{len(housing_clean) - len(housing_raw)} rows",
    )
    raw_nulls = int(housing_raw.isna().sum().sum())
    clean_nulls = int(housing_clean.isna().sum().sum())
    col3.metric(
        "Housing Missing Cells",
        f"{clean_nulls}",
        delta=f"{clean_nulls - raw_nulls} fixed",
        delta_color="inverse",
    )
    col4.metric("Telco Clean Records", f"{len(telco):,}", delta="0 missing")

    st.divider()
    left, right = st.columns([1.15, 1])

    with left:
        st.markdown("#### Missing Values Resolved (Housing 2026)")
        null_df = pd.DataFrame(
            {
                "Column": housing_raw.columns,
                "Raw Missing": housing_raw.isna().sum().values,
                "Cleaned Missing": housing_clean.isna().sum().values,
            }
        )
        null_df = null_df[null_df["Raw Missing"] > 0].sort_values(
            "Raw Missing", ascending=False
        )
        if not null_df.empty:
            chart = (
                alt.Chart(null_df)
                .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5, color="#E76F51")
                .encode(
                    x=alt.X("Raw Missing:Q", title="Missing Values Fixed"),
                    y=alt.Y("Column:N", sort="-x", title=None),
                    tooltip=["Column", "Raw Missing", "Cleaned Missing"],
                )
                .properties(height=240)
            )
            st.altair_chart(chart, width="stretch")

    with right:
        st.markdown("#### Messy Values Inspector")
        inspectable = [
            "price",
            "area",
            "bedrooms",
            "furnishingstatus",
            "mainroad",
            "guestroom",
            "basement",
            "airconditioning",
            "prefarea",
        ]
        selected_col = st.selectbox("Pick a Housing column to compare", inspectable)
        raw_vals = [str(v) for v in housing_raw[selected_col].dropna().unique()[:12]]
        clean_vals = [str(v) for v in housing_clean[selected_col].dropna().unique()[:12]]

        st.markdown("**Sample Raw Values**")
        st.code(", ".join(raw_vals), language=None)
        st.markdown("**Cleaned Values / Dtype**")
        st.code(
            f"dtype: {housing_clean[selected_col].dtype}\nsamples: {', '.join(clean_vals)}",
            language=None,
        )

    st.divider()
    st.markdown("#### Telco Cleaning Summary")
    t1, t2, t3 = st.columns(3)
    t1.info("**Numeric Parsing**\n\nConverted `totalcharges` from text to numeric and handled blank entries.")
    t2.info("**Category Normalization**\n\nStandardized `'No phone service'` and `'No internet service'` into `'No'`.")
    t3.info("**Consistent Schema**\n\nLowercased all 21 column names with 0 missing values and 0 duplicate rows.")

    with st.expander("Preview Raw vs. Cleaned Dataframes"):
        tab_raw, tab_hclean, tab_tclean = st.tabs(
            ["Housing (Raw)", "Housing (Cleaned)", "Telco (Cleaned)"]
        )
        with tab_raw:
            st.dataframe(housing_raw.head(50), width="stretch", hide_index=True)
        with tab_hclean:
            st.dataframe(housing_clean.head(50), width="stretch", hide_index=True)
        with tab_tclean:
            st.dataframe(telco.head(50), width="stretch", hide_index=True)


def render_telco_dashboard(telco: pd.DataFrame) -> None:
    """Render the interactive Telco Customer Churn dashboard."""
    st.subheader("Telco Customer Churn Explorer")

    with st.sidebar:
        st.markdown("### Telco Filters")
        contracts = sorted(telco["contract"].unique())
        sel_contracts = st.multiselect("Contract Type", contracts, default=contracts)

        internet_opts = sorted(telco["internetservice"].unique())
        sel_internet = st.multiselect("Internet Service", internet_opts, default=internet_opts)

        sel_senior = st.radio("Senior Citizen", ["All", "Yes", "No"], horizontal=True)
        sel_paperless = st.radio("Paperless Billing", ["All", "Yes", "No"], horizontal=True)

        min_t, max_t = int(telco["tenure"].min()), int(telco["tenure"].max())
        tenure_range = st.slider("Tenure (months)", min_t, max_t, (min_t, max_t))

    mask = (
        telco["contract"].isin(sel_contracts)
        & telco["internetservice"].isin(sel_internet)
        & telco["tenure"].between(tenure_range[0], tenure_range[1])
    )
    if sel_senior != "All":
        mask &= telco["seniorcitizen"] == sel_senior
    if sel_paperless != "All":
        mask &= telco["paperlessbilling"] == sel_paperless

    df = telco[mask].copy()
    if df.empty:
        st.warning("No customers match the selected filters. Try broadening your selection.")
        return

    baseline_churn = (telco["churn"] == "Yes").mean() * 100
    churn_rate = (df["churn"] == "Yes").mean() * 100

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Customers", f"{len(df):,}", delta=f"{len(df) / len(telco) * 100:.1f}% of dataset")
    k2.metric(
        "Churn Rate",
        f"{churn_rate:.1f}%",
        delta=f"{churn_rate - baseline_churn:+.1f}% vs overall",
        delta_color="inverse",
    )
    k3.metric("Median Tenure", f"{df['tenure'].median():.0f} mo")
    k4.metric("Median Monthly Bill", f"${df['monthlycharges'].median():.2f}")

    st.divider()
    c_left, c_right = st.columns(2)

    with c_left:
        st.markdown("#### Churn Breakdown by Feature")
        cat_choice = st.selectbox(
            "Group customers by",
            [
                "contract",
                "internetservice",
                "onlinesecurity",
                "techsupport",
                "paperlessbilling",
                "seniorcitizen",
                "partner",
                "dependents",
                "gender",
            ],
            index=0,
        )
        grouped = (
            df.groupby([cat_choice, "churn"], as_index=False)
            .size()
            .rename(columns={"size": "Customers"})
        )
        totals = grouped.groupby(cat_choice)["Customers"].transform("sum")
        grouped["Share (%)"] = (grouped["Customers"] / totals * 100).round(1)

        bar = (
            alt.Chart(grouped)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X(f"{cat_choice}:N", title=cat_choice, sort="-y"),
                y=alt.Y("Customers:Q", title="Number of Customers"),
                color=alt.Color("churn:N", scale=CHURN_COLORS, title="Churn"),
                tooltip=[cat_choice, "churn", "Customers", "Share (%)"],
            )
            .properties(height=320)
        )
        st.altair_chart(bar, width="stretch")

    with c_right:
        st.markdown("#### Tenure vs. Total Charges")
        sample_df = df.sample(n=min(len(df), 2000), random_state=42)
        scatter = (
            alt.Chart(sample_df)
            .mark_circle(size=42, opacity=0.55)
            .encode(
                x=alt.X("tenure:Q", title="Tenure (months)"),
                y=alt.Y("totalcharges:Q", title="Total Charges ($)"),
                color=alt.Color("churn:N", scale=CHURN_COLORS, title="Churn"),
                tooltip=[
                    "tenure",
                    "monthlycharges",
                    "totalcharges",
                    "contract",
                    "internetservice",
                    "churn",
                ],
            )
            .properties(height=370)
            .interactive()
        )
        st.altair_chart(scatter, width="stretch")

    h_left, h_right = st.columns(2)
    with h_left:
        st.markdown("#### Tenure Distribution by Churn")
        tenure_hist = (
            alt.Chart(df)
            .mark_bar(opacity=0.7)
            .encode(
                x=alt.X("tenure:Q", bin=alt.Bin(maxbins=24), title="Tenure (months)"),
                y=alt.Y("count():Q", stack=None, title="Customers"),
                color=alt.Color("churn:N", scale=CHURN_COLORS, title="Churn"),
                tooltip=[alt.Tooltip("count():Q", title="Customers"), "churn"],
            )
            .properties(height=270)
        )
        st.altair_chart(tenure_hist, width="stretch")

    with h_right:
        st.markdown("#### Monthly Charges Distribution by Churn")
        monthly_hist = (
            alt.Chart(df)
            .mark_bar(opacity=0.7)
            .encode(
                x=alt.X("monthlycharges:Q", bin=alt.Bin(maxbins=24), title="Monthly Charges ($)"),
                y=alt.Y("count():Q", stack=None, title="Customers"),
                color=alt.Color("churn:N", scale=CHURN_COLORS, title="Churn"),
                tooltip=[alt.Tooltip("count():Q", title="Customers"), "churn"],
            )
            .properties(height=270)
        )
        st.altair_chart(monthly_hist, width="stretch")

    with st.expander("Key Findings (Telco Visualization Notebook)", expanded=True):
        st.markdown(
            """
- Men and women leave at almost the same rate, while senior citizens and customers without a partner or dependents are much more likely to leave.
- Most customers are either fairly new (just a few months) or long-term (around 6 years), with fewer in between.
- Customers who leave usually haven't stayed very long, pay higher monthly bills, and have spent less in total.
- Fiber optic internet users and customers without add-ons like `onlinesecurity` or `techsupport` leave more often.
- `Month-to-month` contracts make up most of the churn, while one-year and two-year contracts rarely leave.
- `tenure` and `totalcharges` move closely together (`r = 0.83`), and most dropouts happen early on.
            """
        )

    st.download_button(
        "Download Filtered Telco CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="telco_filtered.csv",
        mime="text/csv",
    )


def estimate_housing_price(
    housing: pd.DataFrame,
    area: float,
    bedrooms: int,
    bathrooms: int,
    stories: int,
    parking: int,
    airconditioning: str,
    prefarea: str,
    furnishingstatus: str,
) -> tuple[float, pd.DataFrame]:
    """Fit a simple OLS baseline on housing_2026_cleaned and return estimate + similar homes."""
    yn_cols = ["airconditioning", "prefarea"]
    num_cols = ["area", "bedrooms", "bathrooms", "stories", "parking"]

    def build_features(frame: pd.DataFrame) -> np.ndarray:
        parts = [
            np.ones((len(frame), 1)),
            frame[num_cols].to_numpy(dtype=float),
            (frame[yn_cols] == "yes").to_numpy(dtype=float),
            (frame["furnishingstatus"] == "semi-furnished").to_numpy(dtype=float)[:, None],
            (frame["furnishingstatus"] == "furnished").to_numpy(dtype=float)[:, None],
        ]
        return np.hstack(parts)

    x_train = build_features(housing)
    y_train = housing["price"].to_numpy(dtype=float)
    weights, *_ = np.linalg.lstsq(x_train, y_train, rcond=None)

    query = pd.DataFrame(
        [
            {
                "area": area,
                "bedrooms": bedrooms,
                "bathrooms": bathrooms,
                "stories": stories,
                "parking": parking,
                "airconditioning": airconditioning,
                "prefarea": prefarea,
                "furnishingstatus": furnishingstatus,
            }
        ]
    )
    estimate = float((build_features(query) @ weights)[0])
    estimate = max(float(housing["price"].min()), estimate)

    similar = housing.copy()
    similar["distance"] = (
        ((similar["area"] - area) / housing["area"].std()) ** 2
        + ((similar["bedrooms"] - bedrooms) / housing["bedrooms"].std()) ** 2
        + ((similar["bathrooms"] - bathrooms) / housing["bathrooms"].std()) ** 2
    )
    neighbors = similar.nsmallest(5, "distance")[
        ["price", "area", "bedrooms", "bathrooms", "stories", "airconditioning", "furnishingstatus"]
    ]
    return estimate, neighbors


def render_housing_dashboard(housing: pd.DataFrame) -> None:
    """Render the interactive Housing Prices 2026 dashboard and price estimator."""
    st.subheader("Housing Prices 2026 Explorer")

    with st.sidebar:
        st.markdown("### Housing Filters")
        furn_opts = ["unfurnished", "semi-furnished", "furnished"]
        sel_furn = st.multiselect("Furnishing Status", furn_opts, default=furn_opts)

        bed_opts = sorted(housing["bedrooms"].unique())
        sel_beds = st.multiselect("Bedrooms", bed_opts, default=bed_opts)

        sel_ac = st.radio("Air Conditioning", ["All", "yes", "no"], horizontal=True)
        sel_pref = st.radio("Preferred Area", ["All", "yes", "no"], horizontal=True)

        min_a, max_a = int(housing["area"].min()), int(housing["area"].max())
        area_range = st.slider("Area (sqft)", min_a, max_a, (min_a, max_a))

    mask = (
        housing["furnishingstatus"].isin(sel_furn)
        & housing["bedrooms"].isin(sel_beds)
        & housing["area"].between(area_range[0], area_range[1])
    )
    if sel_ac != "All":
        mask &= housing["airconditioning"] == sel_ac
    if sel_pref != "All":
        mask &= housing["prefarea"] == sel_pref

    df = housing[mask].copy()
    if df.empty:
        st.warning("No houses match the selected filters. Try widening the filter criteria.")
        return

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Matching Houses", f"{len(df):,}", delta=f"{len(df) / len(housing) * 100:.1f}% of dataset")
    k2.metric("Median Price", format_millions(df["price"].median()))
    k3.metric("Median Area", f"{df['area'].median():,.0f} sqft")
    k4.metric("Median Price / sqft", f"{(df['price'] / df['area']).median():,.0f}")

    st.divider()
    c_left, c_right = st.columns(2)

    with c_left:
        st.markdown("#### Price vs. Area")
        scatter = (
            alt.Chart(df)
            .mark_circle(size=60, opacity=0.7)
            .encode(
                x=alt.X("area:Q", title="Area (sqft)"),
                y=alt.Y("price:Q", title="Price", axis=alt.Axis(format="~s")),
                color=alt.Color(
                    "airconditioning:N",
                    scale=YES_NO_COLORS,
                    title="Air Conditioning",
                ),
                tooltip=[
                    "price",
                    "area",
                    "bedrooms",
                    "bathrooms",
                    "stories",
                    "furnishingstatus",
                    "airconditioning",
                    "prefarea",
                ],
            )
            .properties(height=320)
            .interactive()
        )
        st.altair_chart(scatter, width="stretch")

    with c_right:
        st.markdown("#### Median Price by Yes/No Features")
        yn_cols = ["mainroad", "guestroom", "basement", "hotwaterheating", "airconditioning", "prefarea"]
        rows = []
        for col in yn_cols:
            medians = df.groupby(col)["price"].median()
            for val in ["no", "yes"]:
                if val in medians.index:
                    rows.append({"Feature": col, "Available": val, "Median Price": medians[val]})
        yn_df = pd.DataFrame(rows)

        yn_chart = (
            alt.Chart(yn_df)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("Feature:N", title=None),
                y=alt.Y("Median Price:Q", axis=alt.Axis(format="~s")),
                xOffset="Available:N",
                color=alt.Color("Available:N", scale=YES_NO_COLORS),
                tooltip=["Feature", "Available", alt.Tooltip("Median Price:Q", format=",.0f")],
            )
            .properties(height=320)
        )
        st.altair_chart(yn_chart, width="stretch")

    b_left, b_right = st.columns(2)
    with b_left:
        st.markdown("#### Median Price by Furnishing Status")
        furn_df = (
            df.groupby("furnishingstatus", as_index=False)["price"]
            .median()
            .rename(columns={"price": "Median Price"})
        )
        furn_chart = (
            alt.Chart(furn_df)
            .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5, color="#4C72B0")
            .encode(
                x=alt.X("Median Price:Q", axis=alt.Axis(format="~s")),
                y=alt.Y(
                    "furnishingstatus:N",
                    sort=["furnished", "semi-furnished", "unfurnished"],
                    title=None,
                ),
                tooltip=["furnishingstatus", alt.Tooltip("Median Price:Q", format=",.0f")],
            )
            .properties(height=230)
        )
        st.altair_chart(furn_chart, width="stretch")

    with b_right:
        st.markdown("#### Correlation with Price")
        corr = (
            df.select_dtypes(include="number")
            .corr()["price"]
            .drop("price")
            .sort_values(ascending=False)
            .reset_index()
        )
        corr.columns = ["Feature", "Correlation"]
        corr_chart = (
            alt.Chart(corr)
            .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5, color="#63419E")
            .encode(
                x=alt.X("Correlation:Q", scale=alt.Scale(domain=[0, 1])),
                y=alt.Y("Feature:N", sort="-x", title=None),
                tooltip=["Feature", alt.Tooltip("Correlation:Q", format=".3f")],
            )
            .properties(height=230)
        )
        st.altair_chart(corr_chart, width="stretch")

    st.divider()
    st.markdown("#### What-If House Price Estimator (Exploratory)")
    st.caption("Linear estimate fitted on `housing_2026_cleaned.csv`, shown alongside the 5 closest houses.")

    e1, e2, e3, e4 = st.columns(4)
    in_area = e1.number_input("Area (sqft)", min_value=1500, max_value=15000, value=4500, step=250)
    in_beds = e2.selectbox("Bedrooms", [1, 2, 3, 4, 5, 6], index=2)
    in_baths = e3.selectbox("Bathrooms", [1, 2, 3, 4], index=0)
    in_stories = e4.selectbox("Stories", [1, 2, 3, 4], index=1)

    e5, e6, e7, e8 = st.columns(4)
    in_parking = e5.selectbox("Parking Spots", [0, 1, 2, 3], index=1)
    in_ac = e6.selectbox("Air Conditioning", ["yes", "no"], index=0)
    in_pref = e7.selectbox("Preferred Area", ["yes", "no"], index=1)
    in_furn = e8.selectbox("Furnishing", ["furnished", "semi-furnished", "unfurnished"], index=1)

    est_price, neighbors = estimate_housing_price(
        housing,
        area=in_area,
        bedrooms=in_beds,
        bathrooms=in_baths,
        stories=in_stories,
        parking=in_parking,
        airconditioning=in_ac,
        prefarea=in_pref,
        furnishingstatus=in_furn,
    )
    res_col, tbl_col = st.columns([1, 2])
    res_col.metric("Estimated Price", format_millions(est_price), delta=f"{est_price:,.0f}")
    tbl_col.dataframe(neighbors, width="stretch", hide_index=True)

    with st.expander("Key Findings (Housing Visualization Notebook)", expanded=False):
        st.markdown(
            """
- Price is right-skewed: most houses are in the lower range, with a long tail of expensive ones.
- `area` and `bathrooms` have the strongest correlation with price among the numeric columns.
- Houses with air conditioning, a guest room, a basement, hot water heating, main road access, or a preferred area have a higher median price.
- Furnished houses are more expensive on median than unfurnished ones, with semi-furnished in between.
            """
        )


def main() -> None:
    """Entry point for the Datasets Cleaning Lab Streamlit app."""
    st.set_page_config(
        page_title="Datasets Cleaning Lab",
        page_icon=":bar_chart:",
        layout="wide",
    )
    alt.data_transformers.disable_max_rows()

    st.title(":bar_chart: Datasets Cleaning Lab")
    st.caption(
        "Interactive data cleaning & visualization showcase — built by Amin Baghaei & Milena Zaitseva."
    )

    housing_raw, housing_clean, telco = load_datasets()

    with st.sidebar:
        st.header("Navigation")
        page = st.radio(
            "Choose a section",
            [
                ":broom: Overview & Cleaning Lab",
                ":iphone: Telco Customer Churn",
                ":house_with_garden: Housing Prices 2026",
            ],
            label_visibility="collapsed",
        )
        st.divider()

    if page == ":broom: Overview & Cleaning Lab":
        render_cleaning_lab(housing_raw, housing_clean, telco)
    elif page == ":iphone: Telco Customer Churn":
        render_telco_dashboard(telco)
    else:
        render_housing_dashboard(housing_clean)


if __name__ == "__main__":
    main()
