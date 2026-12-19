"""
who_pays_for_the_ai_boom.py

Replication code for the seminar paper "Who pays for the AI boom? A distributionally weighted
cost-benefit analysis of Ohio's data-centre tariff" (Al-Karwani, Hansen and Laursen, University of
Copenhagen, December 2026). The script produces every number, table and figure in the paper.

It does seven things, in this order:
  1. Data: reads the data files in data/ (EIA, EIA-861, ACS, QCEW, Federal Reserve DFA, EPA AVERT,
     BLS Consumer Expenditure Survey).
  2. Trends: how fast data-centre electricity demand is growing in Ohio and in AEP Ohio.
  3. Who pays the electricity bill: Ohio households by income decile.
  4. Distributional weights in the form used by OMB Circular A-4: w = (y / y_median)^(-eta).
  5. The NPV of the AEP Ohio data-centre tariff, unweighted (eta = 0) and weighted.
  6. Environment: the emissions of the new data-centre load and the tariff's effect on them,
     using EPA AVERT marginal emission rates, including a switching value for relocation.
  7. Sensitivity, switching values, tables and numbers.tex.

Folder layout (relative to this file):
    data/              input data, one file per source (must be present; see below)
    output/figures/    the figures, as PDF
    output/tables/     the LaTeX tables, and numbers.tex with one macro per number in the text
    output/results.json  the main results in machine-readable form

How to run (Python 3 with numpy, pandas and matplotlib; certifi is optional):
    python who_pays_for_the_ai_boom.py             use the data files in data/
    python who_pays_for_the_ai_boom.py --refresh   download the EIA series again
                                                   (needs a free EIA API key in EIA_API_KEY)

The ACS, QCEW, Federal Reserve, AVERT and BLS files in data/ were downloaded from the public
sources listed in Appendix Table A.1 of the paper. The API key is read from the environment and is
never written to any file.
"""
import argparse, io, json, math, os, re, ssl, tempfile, urllib.request, zipfile

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from matplotlib.patches import Patch

try:
    import certifi
    SSL_CTX = ssl.create_default_context(cafile=certifi.where())
except ImportError:
    SSL_CTX = ssl.create_default_context()

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "output")
FIG, TAB = (os.path.join(OUT, d) for d in ("figures", "tables"))
for d in (DATA, FIG, TAB):
    os.makedirs(d, exist_ok=True)

ap = argparse.ArgumentParser()
ap.add_argument("--refresh", action="store_true")
ARGS = ap.parse_args()

# Figure style: works in greyscale, Times-like font, no titles inside figures.
INK, GREY, GRID = "#111111", "#555555", "#dddddd"
BLUE, ORANGE, GREEN, PURPLE = "#2a78d6", "#d9541e", "#1a9a6c", "#4a3aa7"
BAND = "#ecebe6"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 9.5, "axes.labelsize": 9.5, "legend.fontsize": 8.3, "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.5, "lines.linewidth": 1.7, "legend.frameon": False,
    "savefig.bbox": "tight", "axes.edgecolor": GREY,
})


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    plt.close(fig)


def tag(ax, s):
    ax.text(0.0, 1.03, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


# =================================================================================================
# 1. DATA
# =================================================================================================
def http(url, timeout=300):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "seminar research"}),
                                timeout=timeout, context=SSL_CTX) as r:
        return r.read()


def cached(name):
    """Path of a data file in data/ if it exists; else None (the EIA files are then downloaded)."""
    p = os.path.join(DATA, name)
    if ARGS.refresh and name.startswith(("eia_", "aep_")):
        return None
    if os.path.exists(p):
        return p
    return None


def eia(path, params):
    key = os.environ.get("EIA_API_KEY")
    if not key:
        raise SystemExit("EIA_API_KEY is not set; run once with the key in the environment, or use the cache.")
    rows, offset = [], 0
    while True:
        js = json.loads(http(f"https://api.eia.gov/v2/{path}/data/?api_key={key}{params}&offset={offset}&length=5000"))
        batch = js["response"]["data"]
        rows += batch
        if len(batch) < 5000:
            return pd.DataFrame(rows)
        offset += 5000


def get_eia_retail_annual():
    p = cached("eia_retail_annual.csv")
    if p:
        return pd.read_csv(p)
    d = eia("electricity/retail-sales", "&frequency=annual&data[0]=sales&data[1]=price&data[2]=revenue"
            "&data[3]=customers&facets[stateid][]=OH&facets[stateid][]=US&start=2001&end=2025")
    d = d[d.sectorid.isin(["RES", "COM", "IND", "ALL"])][["period", "stateid", "sectorid", "sales", "price", "revenue", "customers"]]
    d.to_csv(os.path.join(DATA, "eia_retail_annual.csv"), index=False)
    return pd.read_csv(os.path.join(DATA, "eia_retail_annual.csv"))


def get_eia_retail_monthly():
    p = cached("eia_retail_monthly_oh.csv")
    if p:
        return pd.read_csv(p)
    d = eia("electricity/retail-sales", "&frequency=monthly&data[0]=sales&facets[stateid][]=OH"
            "&facets[sectorid][]=COM&facets[sectorid][]=RES&facets[sectorid][]=IND&start=2015-01")
    d = d[["period", "sectorid", "sales"]]
    d.to_csv(os.path.join(DATA, "eia_retail_monthly_oh.csv"), index=False)
    return pd.read_csv(os.path.join(DATA, "eia_retail_monthly_oh.csv"))


def get_eia_generation():
    p = cached("eia_generation_oh.csv")
    if p:
        return pd.read_csv(p)
    fuels = "".join(f"&facets[fueltypeid][]={f}" for f in ("ALL", "COW", "NG", "NUC", "WND", "SUN"))
    d = eia("electricity/electric-power-operational-data", "&frequency=annual&data[0]=generation"
            f"&facets[location][]=OH&facets[sectorid][]=99{fuels}&start=2001&end=2025")
    d = d[["period", "fueltypeid", "generation"]]
    d.to_csv(os.path.join(DATA, "eia_generation_oh.csv"), index=False)
    return pd.read_csv(os.path.join(DATA, "eia_generation_oh.csv"))


def get_eia_emissions():
    p = cached("eia_emissions_oh.csv")
    if p:
        return pd.read_csv(p)
    d = eia("electricity/state-electricity-profiles/emissions-by-state-by-fuel",
            "&frequency=annual&data[0]=co2-rate-lbs-mwh&data[1]=co2-thousand-metric-tons"
            "&facets[stateid][]=OH&facets[fuelid][]=ALL&start=2001&end=2025")
    d = d[["period", "co2-rate-lbs-mwh", "co2-thousand-metric-tons"]]
    d.to_csv(os.path.join(DATA, "eia_emissions_oh.csv"), index=False)
    return pd.read_csv(os.path.join(DATA, "eia_emissions_oh.csv"))


def get_aep_ohio_861():
    """AEP Ohio (Ohio Power Co) deliveries and customers by class, EIA-861, 2015-2024.
    AEP Ohio reports in Part A (bundled customers) and Part C (delivery only, for customers who buy
    their energy from a competitive supplier). We add the two."""
    p = cached("aep_ohio_eia861.csv")
    if p:
        return pd.read_csv(p)
    rows = []
    for y in range(2015, 2025):
        url = (f"https://www.eia.gov/electricity/data/eia861/zip/f861{y}.zip" if y == 2024 else
               f"https://www.eia.gov/electricity/data/eia861/archive/zip/f861{y}.zip")
        z = zipfile.ZipFile(io.BytesIO(http(url)))
        member = [m for m in z.namelist() if re.fullmatch(rf"Sales_Ult_Cust_{y}\.xlsx", os.path.basename(m))][0]
        raw = pd.read_excel(z.open(member), sheet_name=0, header=None)
        h = raw.index[raw.apply(lambda r: r.astype(str).str.strip().eq("Utility Name").any(), axis=1)][0]
        cols = [str(c).strip() for c in raw.iloc[h]]
        body = raw.iloc[h + 1:]
        sel = body[body.iloc[:, cols.index("Utility Name")].astype(str).str.contains("Ohio Power")
                   & (body.iloc[:, cols.index("State")] == "OH")]
        v = sel.iloc[:, -15:].apply(pd.to_numeric, errors="coerce").fillna(0).sum().to_numpy()
        # last 15 columns: residential, commercial, industrial, transportation, total x (revenue, MWh, customers)
        rows.append(dict(year=y, res_mwh=v[1], com_mwh=v[4], ind_mwh=v[7], tot_mwh=v[13],
                         res_customers=v[2], res_revenue_k=v[0], tot_revenue_k=v[12]))
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(DATA, "aep_ohio_eia861.csv"), index=False)
    return pd.read_csv(os.path.join(DATA, "aep_ohio_eia861.csv"))


def get_fed_dfa():
    """Federal Reserve, Distributional Financial Accounts: US households' holdings of corporate equities and
    mutual fund shares (not counting shares held through pension plans) by income group, quarterly."""
    p = cached("fed_dfa_income_equities.csv")
    if p:
        return pd.read_csv(p)
    z = zipfile.ZipFile(io.BytesIO(http("https://www.federalreserve.gov/releases/z1/dataviz/download/zips/dfa.zip")))
    member = [m for m in z.namelist() if os.path.basename(m) == "dfa-income-levels.csv"][0]
    d = pd.read_csv(z.open(member))[["Date", "Category", "Corporate equities and mutual fund shares"]]
    d.columns = ["date", "group", "equities"]
    d.to_csv(os.path.join(DATA, "fed_dfa_income_equities.csv"), index=False)
    return pd.read_csv(os.path.join(DATA, "fed_dfa_income_equities.csv"))


def get_epa_avert():
    """EPA AVERT v4.3 (April 2024): marginal CO2 rate for an even, year-round change in demand ("uniform EE"),
    Mid-Atlantic region (which covers all of Ohio), lb per MWh used at the meter, 2017-2023."""
    p = cached("epa_avert_midatlantic_co2.csv")
    if p:
        return pd.read_csv(p)
    raw = http("https://www.epa.gov/system/files/documents/2024-04/avert_emission_rates_04-11-24_0.xlsx")
    rows = []
    for y in range(2017, 2024):
        sh = pd.read_excel(io.BytesIO(raw), sheet_name=str(y), header=None)
        i = sh.index[sh.iloc[:, 0].astype(str).str.strip() == "Mid-Atlantic"][0]       # first regional table: CO2
        h = max(j for j in sh.index[sh.index < i] if (sh.loc[j].astype(str).str.strip() == "Uniform EE").any())
        col = list(sh.loc[h].astype(str).str.strip()).index("Uniform EE")
        rows.append(dict(year=y, co2_lb_mwh=float(sh.iloc[i, col])))
    pd.DataFrame(rows).to_csv(os.path.join(DATA, "epa_avert_midatlantic_co2.csv"), index=False)
    return pd.read_csv(os.path.join(DATA, "epa_avert_midatlantic_co2.csv"))


def get_epa_avert_regions():
    """EPA AVERT v4.3 (April 2024): the same "uniform EE" marginal CO2 rate (lb per MWh used) for all 14 AVERT
    regions and the national weighted average, latest data year. Used for where deterred load could go."""
    p = cached("epa_avert_regions_co2.csv")
    if p:
        return pd.read_csv(p)
    raw = http("https://www.epa.gov/system/files/documents/2024-04/avert_emission_rates_04-11-24_0.xlsx")
    year = max(int(s) for s in pd.ExcelFile(io.BytesIO(raw)).sheet_names if s.isdigit())
    sh = pd.read_excel(io.BytesIO(raw), sheet_name=str(year), header=None)
    first = sh.iloc[:, 0].astype(str).str.strip()
    i = sh.index[first == "Mid-Atlantic"][0]                          # first regional table: CO2
    h = max(j for j in sh.index[sh.index < i] if (sh.loc[j].astype(str).str.strip() == "Uniform EE").any())
    col = list(sh.loc[h].astype(str).str.strip()).index("Uniform EE")
    rows = []
    for j in range(h + 1, len(sh)):
        name = first[j]
        if name in ("", "nan"):
            break
        rows.append(dict(year=year, region=name, co2_lb_mwh=float(sh.iloc[j, col])))
    k = sh.index[first == "Avoided CO2 Rate"][0]                      # national weighted average, CO2
    hk = max(j for j in sh.index[sh.index < k] if (sh.loc[j].astype(str).str.strip() == "Uniform EE").any())
    ck = list(sh.loc[hk].astype(str).str.strip()).index("Uniform EE")
    rows.append(dict(year=year, region="United States (average)", co2_lb_mwh=float(sh.iloc[k, ck])))
    assert len(rows) == 15, "AVERT has 14 regions plus the national average"
    pd.DataFrame(rows).to_csv(os.path.join(DATA, "epa_avert_regions_co2.csv"), index=False)
    return pd.read_csv(os.path.join(DATA, "epa_avert_regions_co2.csv"))


# ACS 2024 household-size data for the sensitivity analysis (alternative weights in Table 4).
# The national PUMS file is large, so only the summary is kept in data/.
ACS_HUS_SOURCE = "https://www2.census.gov/programs-surveys/acs/data/pums/2024/1-Year/csv_hus.zip"
ACS_EQUIVALENT_CACHE = os.path.join(DATA, "acs_2024_us_equivalent_income.csv")


def weighted_median(values, weights):
    order = np.argsort(values)
    weights = np.asarray(weights)[order].cumsum()
    return np.asarray(values)[order][np.searchsorted(weights, weights[-1] / 2)]


def summarise_equivalent_incomes(archive):
    columns = ["HINCP", "WGTP", "NP", "ADJINC", "TYPEHUGQ"]
    with zipfile.ZipFile(archive) as data:
        households = pd.concat(
            pd.read_csv(data.open(name), usecols=columns)
            for name in ("psam_husa.csv", "psam_husb.csv")
        )
    households = households.loc[(households.TYPEHUGQ == 1) & (households.WGTP > 0)
                                & (households.NP > 0) & households.HINCP.notna()].copy()
    households["income"] = households.HINCP * households.ADJINC / 1e6
    households = households.sort_values("income")
    rank = (households.WGTP.cumsum() - households.WGTP / 2) / households.WGTP.sum()
    equivalent = households.income / np.sqrt(households.NP)
    rows = []
    # Keep the income bands in which income and shareholdings were measured.
    for group, bounds in [("reference", [0, 1]), ("decile", np.linspace(0, 1, 11)),
                          ("owner", [0, .2, .4, .6, .8, .99, 1])]:
        for low, high in zip(bounds, bounds[1:]):
            use = (rank > low) & (rank <= high)
            rows.append((group, low, high, weighted_median(equivalent[use], households.WGTP[use])))
    return pd.DataFrame(rows, columns=["group", "lower_rank", "upper_rank", "median_equivalent_income"])


def national_equivalent_incomes():
    if not os.path.exists(ACS_EQUIVALENT_CACHE):
        with tempfile.TemporaryDirectory() as tmp:
            archive = os.path.join(tmp, "csv_hus.zip")
            urllib.request.urlretrieve(ACS_HUS_SOURCE, archive)
            summarise_equivalent_incomes(archive).to_csv(ACS_EQUIVALENT_CACHE, index=False)
    return pd.read_csv(ACS_EQUIVALENT_CACHE)


print("== 1. data")
retail = get_eia_retail_annual()
monthly = get_eia_retail_monthly()
gen = get_eia_generation()
emis = get_eia_emissions()
aep = get_aep_ohio_861()
acs_oh = pd.read_csv(cached("acs_pums_2024_oh_housing.csv"), dtype={"PUMA": str})
acs_us = json.load(open(cached("acs_pums_2024_us_income_hist.json")))
qcew = pd.read_csv(cached("qcew_518210_state.csv"), dtype={"area_fips": str})
dfa = get_fed_dfa()
avert = get_epa_avert()
avert_regions = get_epa_avert_regions()
for df in (retail, gen, emis):
    df["period"] = df["period"].astype(int)
print(f"EIA retail {retail.period.min()}-{retail.period.max()}, monthly to {monthly.period.max()}, "
      f"AEP Ohio 861 {aep.year.min()}-{aep.year.max()}, ACS Ohio {len(acs_oh)} households")

# =================================================================================================
# 2. TRENDS: the data-centre boom in the data
# =================================================================================================
print("== 2. trends")
oh = retail[retail.stateid == "OH"].pivot(index="period", columns="sectorid", values="sales") / 1000  # GWh -> TWh
oh_price = retail[retail.stateid == "OH"].pivot(index="period", columns="sectorid", values="price")
oh_rev = retail[retail.stateid == "OH"].pivot(index="period", columns="sectorid", values="revenue")
LAST = int(oh.index.max())
com_growth = oh.COM[LAST] / oh.COM[2023] - 1
com_flat = oh.COM[2023] / oh.COM[2001] - 1
monthly["date"] = pd.to_datetime(monthly.period)
m_com = monthly[monthly.sectorid == "COM"].sort_values("date").set_index("date").sales
com_last12 = m_com.iloc[-12:].sum() / 1000
com_prev12 = m_com.iloc[-24:-12].sum() / 1000
LAST_MONTH = m_com.index.max().strftime("%B %Y")

aep = aep.sort_values("year").set_index("year")
aep_com_growth = aep.com_mwh[2024] / aep.com_mwh[2020] - 1
AEP_AVG_LOAD_MW = aep.tot_mwh[2024] / 8760
N_RES_AEP = aep.res_customers[2024]

q = qcew.copy()
q["emp"] = q[["month1_emplvl", "month2_emplvl", "month3_emplvl"]].mean(axis=1)
q_oh = q[q.area_fips == "39000"].groupby("year")[["emp", "qtrly_estabs"]].mean()
q_us = q[q.area_fips == "US000"].groupby("year")[["emp", "qtrly_estabs"]].mean()
q_oh, q_us = q_oh.loc[2014:2025], q_us.loc[2014:2025]

# AEP Ohio's data-centre queue (AEP Ohio letter to PUCO, 12 Feb 2026, reported by New Project Media)
Q_INTEREST, Q_STUDY, Q_SIGN, Q_PRE = 30_000.0, 13_022.7, 5_642.0, 12_219.0
Q_WITHDRAWN = Q_INTEREST - Q_SIGN          # AEP's own framing: "more than 30 GW ... down to 5,642 MW signed"
LF = 0.75                                  # assumption: data centres run flat, so average use = monthly peak share u
dc_twh_signed = Q_SIGN * LF * 8760 / 1e6
dc_twh_total = (Q_SIGN + Q_PRE) * LF * 8760 / 1e6

fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.4))
for col, c, ls, lab in [("RES", BLUE, "-", "residential"), ("COM", ORANGE, "--", "commercial (incl. data centres)"),
                        ("IND", GREEN, ":", "industrial")]:
    ax[0, 0].plot(oh.index, oh[col], color=c, ls=ls, label=lab)
ax[0, 0].set(ylabel="electricity sales, TWh", ylim=(35, 70)); ax[0, 0].legend(loc="upper left"); tag(ax[0, 0], "(a)")
for col, c, ls, lab in [("res_mwh", BLUE, "-", "residential"), ("com_mwh", ORANGE, "--", "commercial"),
                        ("ind_mwh", GREEN, ":", "industrial")]:
    ax[0, 1].plot(aep.index, aep[col] / 1e6, color=c, ls=ls, marker="o", ms=3, label=lab)
ax[0, 1].set(ylabel="deliveries, TWh", ylim=(10, 22)); ax[0, 1].legend(loc="upper left"); tag(ax[0, 1], "(b)")
ax[1, 0].plot(q_oh.index, 100 * q_oh.emp / q_oh.emp.iloc[0], color=ORANGE, marker="o", ms=3, label="Ohio, employment")
ax[1, 0].plot(q_oh.index, 100 * q_oh.qtrly_estabs / q_oh.qtrly_estabs.iloc[0], color=ORANGE, ls="--", label="Ohio, establishments")
ax[1, 0].plot(q_us.index, 100 * q_us.emp / q_us.emp.iloc[0], color=GREY, ls=":", label="United States, employment")
ax[1, 0].set(ylabel="index, 2014 = 100"); ax[1, 0].legend(loc="upper left"); tag(ax[1, 0], "(c)")
for col, c, ls, lab in [("RES", BLUE, "-", "residential"), ("COM", ORANGE, "--", "commercial"), ("IND", GREEN, ":", "industrial")]:
    ax[1, 1].plot(oh_price.index, oh_price[col], color=c, ls=ls, label=lab)
ax[1, 1].set(ylabel="average price, cents per kWh (nominal)"); ax[1, 1].legend(loc="upper left"); tag(ax[1, 1], "(d)")
fig.tight_layout(); save(fig, "fig1_trends")

# The same panels (a) and (b) on their own, for the paper: the growth in demand and where it comes from.
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
for col, c, ls, lab in [("RES", BLUE, "-", "residential"), ("COM", ORANGE, "--", "commercial (incl. data centres)"),
                        ("IND", GREEN, ":", "industrial")]:
    ax[0].plot(oh.index, oh[col], color=c, ls=ls, label=lab)
ax[0].set(ylabel="electricity sales, TWh", ylim=(35, 70)); ax[0].legend(loc="upper left"); tag(ax[0], "(a)")
for col, c, ls, lab in [("res_mwh", BLUE, "-", "residential"), ("com_mwh", ORANGE, "--", "commercial"),
                        ("ind_mwh", GREEN, ":", "industrial")]:
    ax[1].plot(aep.index, aep[col] / 1e6, color=c, ls=ls, marker="o", ms=3, label=lab)
ax[1].set(ylabel="deliveries, TWh", ylim=(10, 22)); ax[1].legend(loc="upper left"); tag(ax[1], "(b)")
fig.tight_layout(); save(fig, "fig1_trends_ab")

# PJM capacity auction (Base Residual Auction), clearing price for the PJM region as a whole, $ per MW-day.
# PJM (2025): 2027/2028 BRA report, table of results since 2017/18. PJM (2026): 2028/2029 BRA report.
PJM_BRA = pd.DataFrame([("2017/18", 120.00), ("2018/19", 164.77), ("2019/20", 100.00), ("2020/21", 76.53),
                        ("2021/22", 140.00), ("2022/23", 50.00), ("2023/24", 34.13), ("2024/25", 28.92),
                        ("2025/26", 269.92), ("2026/27", 329.17), ("2027/28", 333.44), ("2028/29", 325.00)],
                       columns=["year", "price"])
PJM_DC_BN = 29.4    # Monitoring Analytics (2026, Section 1, p. 2): data-centre load raised the 2025/26-2028/29 auction revenues by $29.4bn
dc_era = PJM_BRA.year >= "2025/26"
fig, ax = plt.subplots(figsize=(6.4, 2.6))
x = np.arange(len(PJM_BRA))
ax.bar(x, PJM_BRA.price, color=[ORANGE if d else GREY for d in dc_era], width=0.62)
for i, v in enumerate(PJM_BRA.price):
    ax.text(i, v + 6, f"{v:,.0f}", ha="center", fontsize=7.5)
ax.set_xticks(x); ax.set_xticklabels(PJM_BRA.year, fontsize=7.5)
ax.set(xlabel="delivery year (June to May)", ylabel="capacity price, \\$ per MW-day", ylim=(0, 390))
ax.grid(axis="x", visible=False); ax.set_axisbelow(True)
ax.legend(handles=[Patch(color=ORANGE, label="auctions made more expensive by data-centre load (market monitor)")],
          loc="upper left", fontsize=7.6)
fig.tight_layout(); save(fig, "fig_capacity")

fig, ax = plt.subplots(figsize=(6.4, 2.8))
bars = [("Interest in the queue\n(before the tariff)", Q_INTEREST, GREY), ("Formal load-study\nrequests", Q_STUDY, BLUE),
        ("Signed under\nthe tariff", Q_SIGN, ORANGE), ("Signed before\nthe tariff", Q_PRE, PURPLE),
        ("AEP Ohio's average\nload, 2024", AEP_AVG_LOAD_MW, GREEN)]
x = np.arange(len(bars))
ax.bar(x, [b[1] / 1000 for b in bars], color=[b[2] for b in bars], width=0.62)
for i, b in enumerate(bars):
    ax.text(i, b[1] / 1000 + 0.6, f"{b[1]:,.0f} MW", ha="center", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels([b[0] for b in bars], fontsize=8)
ax.set(ylabel="GW", ylim=(0, 34)); ax.grid(axis="x", visible=False); ax.set_axisbelow(True)
fig.tight_layout(); save(fig, "fig2_queue")
print(f"Ohio commercial sales +{100*com_growth:.0f}% 2023-{LAST}; AEP Ohio commercial +{100*aep_com_growth:.0f}% 2020-2024; "
      f"signed DC load = {dc_twh_signed:.1f} TWh/yr vs AEP Ohio 2024 total {aep.tot_mwh[2024]/1e6:.1f} TWh")

# =================================================================================================
# 3. WHO PAYS THE ELECTRICITY BILL: Ohio households by income decile (ACS 2024)
# =================================================================================================
print("== 3. who pays")
o = acs_oh.copy()
o["y"] = o.HINCP * o.ADJINC / 1e6
o = o[(o.ELEFP == 3) & o.ELEP.notna() & (o.ELEP > 0) & o.HINCP.notna()].copy()   # households paying their own bill
o["bill"] = 12 * o.ELEP
o = o.sort_values("y")
o["cw"] = o.WGTP.cumsum() / o.WGTP.sum()
o["decile"] = np.minimum(10, np.ceil(o.cw * 10)).astype(int)


def wmedian(x, w):
    x, w = np.asarray(x), np.asarray(w)
    i = np.argsort(x); c = np.cumsum(w[i]) / w.sum()
    return float(x[i][np.searchsorted(c, 0.5)])


dec = o.groupby("decile").apply(lambda g: pd.Series({
    "median_income": wmedian(g.y, g.WGTP), "mean_bill": np.average(g.bill, weights=g.WGTP),
    "bill_total": (g.bill * g.WGTP).sum(), "income_total": (g.y.clip(lower=0) * g.WGTP).sum()}), include_groups=False)
dec["bill_share"] = dec.bill_total / dec.bill_total.sum()
dec["income_share"] = dec.income_total / dec.income_total.sum()
dec["bill_pct_income"] = 100 * dec.mean_bill / dec.median_income
assert dec.median_income.min() > 0, "every decile needs a positive median income for the A-4 weights"

# United States: income deciles from the ACS 2024 histogram (bins of 0.02 log points)
hw, hl = np.array(acs_us["hw"]), np.array(acs_us["hl"])
keep = hw > 0
us_y = np.concatenate([[50.0], np.exp(hl[keep] / hw[keep])])           # incomes at or below $100 sit at $50
us_w = np.concatenate([[acs_us["wNonPos"] + acs_us["wBelow"]], hw[keep]])
us_cw = np.cumsum(us_w) / us_w.sum()
Y_MED = float(us_y[np.searchsorted(us_cw, 0.5)])
us_dec = pd.DataFrame({"y": us_y, "w": us_w, "decile": np.minimum(10, np.ceil((us_cw - us_w / us_w.sum() / 2) * 10)).astype(int)})
us_dec = us_dec.groupby("decile").apply(lambda g: pd.Series({"median_income": wmedian(g.y, g.w),
                                                              "income_total": (g.y * g.w).sum()}), include_groups=False)
us_dec["income_share"] = us_dec.income_total / us_dec.income_total.sum()
# Who owns the data centres: US households' corporate shares by income group (Fed DFA, latest quarter),
# each group placed at its median income in the ACS 2024 US income distribution
DFA_BANDS = {"pct00to20": (0.00, 0.20), "pct20to40": (0.20, 0.40), "pct40to60": (0.40, 0.60),
             "pct60to80": (0.60, 0.80), "pct80to99": (0.80, 0.99), "pct99to100": (0.99, 1.00)}
DFA_Q = dfa.date.max()
own = dfa[dfa.date == DFA_Q].set_index("group").equities.reindex(list(DFA_BANDS))
own = pd.DataFrame({"share": own / own.sum()})
own["median_income"] = [wmedian(us_y[(us_cw > lo) & (us_cw <= hi)], us_w[(us_cw > lo) & (us_cw <= hi)])
                        for lo, hi in DFA_BANDS.values()]
print(f"US median household income ${Y_MED:,.0f}; shares held by income group ({DFA_Q}):")
print(own.round(3).to_string())
print(dec[["median_income", "mean_bill", "bill_pct_income", "bill_share", "income_share"]].round(3).to_string())

fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
ax[0].bar(dec.index, dec.bill_pct_income, color=BLUE, width=0.65)
for d_, v in dec.bill_pct_income.items():
    ax[0].text(d_, v + 0.3, f"{v:.1f}", ha="center", fontsize=7.5)
ax[0].set(xlabel="household income decile (1 = poorest)", ylabel="electricity bill, % of median income", xticks=range(1, 11))
ax[0].grid(axis="x", visible=False); tag(ax[0], "(a)")
ax[1].bar(dec.index - 0.18, 100 * dec.bill_share, width=0.36, color=ORANGE, label="share of all electricity bills")
ax[1].bar(dec.index + 0.18, 100 * dec.income_share, width=0.36, color=GREY, hatch="////", edgecolor="white", lw=0,
          label="share of all household income")
ax[1].set(xlabel="household income decile (1 = poorest)", ylabel="%", xticks=range(1, 11)); ax[1].legend(loc="upper left")
ax[1].grid(axis="x", visible=False); tag(ax[1], "(b)")
fig.tight_layout(); save(fig, "fig3_who_pays")

# =================================================================================================
# 4. DISTRIBUTIONAL WEIGHTS (OMB Circular A-4, 2023, pp. 66-67): w_g = (median income of g / US median)^(-eta)
# =================================================================================================
print("== 4. weights")
ETA_GUIDE = {"Drupp": 1.00, "AFour": 1.40}   # expert-survey median (Drupp et al. 2018); OMB Circular A-4 (2023, p. 67)


def w(y, eta):
    return (y / Y_MED) ** (-eta)


def W_households(eta):
    """Weight on one dollar taken off Ohio households' electricity bills: each decile's weight times its share of the bills."""
    return float((dec.bill_share * w(dec.median_income, eta)).sum())


def W_spread(eta):
    """Weight on one dollar spread over all US households in proportion to their income."""
    return float((us_dec.income_share * w(us_dec.median_income, eta)).sum())


def W_owners(eta):
    """Weight on one dollar paid by the owners of data centres: each income group's weight times its share of all shares."""
    return float((own.share * w(own.median_income, eta)).sum())


ETAS = np.round(np.arange(0, 2.0001, 0.01), 2)
wH, wS, wO = (np.array([f(e) for e in ETAS]) for f in (W_households, W_spread, W_owners))
assert all(abs(f(0) - 1) < 1e-12 for f in (W_households, W_spread, W_owners))
assert np.all(np.diff(wH) > 0) and np.all(wO[1:] < 1), "bill payers gain weight with eta; shareholders stay below 1"
ETA_MIN_OWN = float(ETAS[np.argmin(wO)])
ETA_MIN_SPREAD = float(ETAS[np.argmin(wS)])
assert 0 < ETA_MIN_SPREAD < ETAS[-1], "a dollar spread in proportion to income should have a U-shaped weight"

# =================================================================================================
# 5. THE NPV OF THE TARIFF
# =================================================================================================
print("== 5. NPV")
YEARS = np.arange(2026, 2038)                          # the 12-year contract period
ENV_START_YEAR = 2029                                # deterred load would have been running from this year
RAMP = (0.50, 0.65, 0.80, 0.90)  # given: the tariff's minimum contract capacity in ramp years 1-4 (AEP Ohio n.d.); full from 2030
                               # (the tariff allows a load ramp period of up to four years, AEP Ohio n.d.)
P = dict(
    m=0.85,          # benchmark effective floor: DCT ramp percentage and cap on the post-ramp capacity tier
    u=0.75,          # assumed: average share of contracted capacity a data centre actually uses
    c=0.085,         # assumed: annual cost of carrying one dollar of transmission capital (real)
    K=420_000.0,     # given: transmission capital per MW ($4.2bn of 765-kV lines for a 10-GW campus, AEP Ohio 2026)
    alpha=float((oh_rev.RES / oh_rev.ALL)[LAST]),   # given: households' share of Ohio electricity revenue (EIA)
    admin=2.0e6,     # assumed: annual cost of running the tariff
    b=0.0,           # assumed: share of withdrawn requests for which capacity would otherwise have been built
    Rd=500.0,        # assumed: real data-centre load (MW) the tariff keeps out of Ohio
    stay=0.0,        # assumed: share of that load that is not simply built in another state
    ramp=RAMP,       # assumed: how fast signed load comes online
    ef=None,         # given: CO2 per MWh used; None = marginal rate (EPA AVERT), set below
    destination_ef=None,  # assumed: t CO2/MWh at the alternative site; None follows the origin rate
    r=0.02,          # given: discount rate (OMB 2023, p. 76)
    incidence="owners",
)
CPI_2020, CPI_2026 = 258.811, 330.0                     # BLS CPI-U; 2026 is an approximation
SCC = 190.0 * CPI_2026 / CPI_2020                       # EPA (2023) SC-CO2 for 2020 emissions, $190 in 2020 dollars
EF = float(emis.set_index("period")["co2-rate-lbs-mwh"][LAST]) * 0.45359237 / 1000   # t CO2 per MWh, Ohio average
AVERT_YEAR = int(avert.year.max())
EF_MARG = float(avert.set_index("year").co2_lb_mwh[AVERT_YEAR]) * 0.45359237 / 1000  # t CO2 per MWh used, marginal (EPA AVERT)
P["ef"] = EF_MARG


def flows(p):
    ramp = np.array([p["ramp"][i] if i < len(p["ramp"]) else 1.0 for i in range(len(YEARS))])
    on = (YEARS >= ENV_START_YEAR).astype(float)
    tau = max(0.0, p["m"] - p["u"])
    T = tau * p["c"] * p["K"] * Q_SIGN * ramp           # cost moved from other customers to data centres
    A = np.full(len(YEARS), p["admin"])
    S = np.where(YEARS == 2027, p["b"] * Q_WITHDRAWN * p["K"], 0.0)   # transmission not built for speculative requests
    E = p["Rd"] * p["stay"] * LF * 8760 * p["ef"] * SCC * on  # CO2 damages avoided
    destination_ef = p["ef"] if p["destination_ef"] is None else p["destination_ef"]
    # Relocated load preserves output but changes emissions when the destination's rate differs.
    # Positive E means avoided global climate damages; forgone surplus is excluded and discussed in the text.
    E += p["Rd"] * (1 - p["stay"]) * LF * 8760 * (p["ef"] - destination_ef) * SCC * on
    return T, A, S, E


def npv(eta=0.0, ramsey=None, incidence_weights=None, **kw):
    """Weighted NPV of the tariff. ramsey=(delta, g) sets r = delta + eta*g as in Prest et al. (2024);
    g is an assumed growth rate of consumption per head."""
    p = dict(P, **kw)
    r = ramsey[0] + eta * ramsey[1] if ramsey else p["r"]
    disc = (1 + r) ** -(YEARS - 2026.0)
    T, A, S, E = (float(np.sum(x * disc)) for x in flows(p))
    if incidence_weights is None:
        w_rp = p["alpha"] * W_households(eta) + (1 - p["alpha"]) * W_spread(eta)
        theta = {"owners": 0.0, "passed": 1.0}.get(p["incidence"], p["incidence"])   # share passed on to consumers
        w_dc = (1 - theta) * W_owners(eta) + theta * W_spread(eta)
    else:
        w_rp, w_dc = incidence_weights(eta, p["incidence"])
    parts = {"transfer_gain": T * w_rp, "transfer_loss": -T * w_dc, "screening": S * w_rp,
             "environment": E, "admin": -A * w_rp}
    return dict(parts, total=sum(parts.values()), PV_T=T, w_rp=w_rp, w_dc=w_dc, r=r)


base0 = npv(0.0)
assert abs(base0["transfer_gain"] + base0["transfer_loss"]) < 1e-6, "unweighted, the transfer must net to zero"
T_FULL = flows(P)[0][-1]
per_household = P["alpha"] * T_FULL / N_RES_AEP
full_cost = P["c"] * P["K"] * Q_SIGN
per_household_full = P["alpha"] * full_cost / N_RES_AEP


def switch_eta(**kw):
    f = lambda e: npv(e, **kw)["total"]
    grid = np.arange(0, 3.0001, 0.001)
    vals = np.array([f(e) for e in grid])
    if vals[0] >= 0:
        return 0.0
    i = np.argmax(vals >= 0)
    return float(grid[i]) if vals[i] >= 0 else float("nan")


ETA_SWITCH = switch_eta()
ETA_SWITCH_PASSED = switch_eta(incidence="passed")
PASS_PART = 0.7      # partial pass-through: energy cost pass-through in US manufacturing (Ganapati et al. 2020)
ETA_SWITCH_PART = switch_eta(incidence=PASS_PART)
B_SWITCH = P["admin"] * sum((1 + P["r"]) ** -(YEARS - 2026.0)) / (Q_WITHDRAWN * P["K"] * (1 + P["r"]) ** -1)
print(f"PV of the cost shift ${base0['PV_T']/1e6:.1f}m; per AEP Ohio household ${per_household:.2f}/yr; "
      f"switching eta {ETA_SWITCH:.2f} (owners) / {ETA_SWITCH_PASSED:.2f} (passed on)")

# Figure 4: results across eta, in the spirit of Prest et al. (2024, Figure 1)
G_LO, G_HI = min(ETA_GUIDE.values()), max(ETA_GUIDE.values())
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
ax[0].axvspan(G_LO, G_HI, color=BAND, lw=0, zorder=0)
ax[0].plot(ETAS, wH, color=BLUE, label="Ohio electricity bills")
ax[0].plot(ETAS, wS, color=ORANGE, ls="--", label="spread in proportion to income")
ax[0].plot(ETAS, wO, color=GREEN, ls=":", label="shareholders (owners of data centres)")
ax[0].axhline(1, color=GREY, lw=0.7)
ax[0].plot([ETA_MIN_SPREAD], [W_spread(ETA_MIN_SPREAD)], "o", color=ORANGE, ms=4)
ax[0].set(yscale="log", xlabel=r"inequality aversion, $\eta$", ylabel="weight on one dollar (US median = 1)", xlim=(0, 2))
ax[0].yaxis.set_major_locator(mtick.FixedLocator([0.1, 0.3, 1, 3, 10]))
ax[0].yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"{v:g}"))
ax[0].yaxis.set_minor_formatter(mtick.NullFormatter())
ax[0].legend(loc="upper left", fontsize=7.6); tag(ax[0], "(a)")
ax[1].axvspan(G_LO, G_HI, color=BAND, lw=0, zorder=0)
for kw, c, ls, lab in [(dict(), BLUE, "-", "owners bear the cost, r = 2%"),
                       (dict(incidence="passed"), ORANGE, "--", "cost passed on to consumers, r = 2%"),
                       (dict(ramsey=(0.001, 0.015)), PURPLE, "-.", r"owners, $r=0.1\%+1.5\%\cdot\eta$"),
                       (dict(ramsey=(0.015, 0.015)), GREEN, ":", r"owners, $r=1.5\%+1.5\%\cdot\eta$")]:
    ax[1].plot(ETAS, [npv(e, **kw)["total"] / 1e6 for e in ETAS], color=c, ls=ls, label=lab)
ax[1].axhline(0, color=GREY, lw=0.8)
ax[1].set(xlabel=r"inequality aversion, $\eta$", ylabel="weighted NPV, \\$m (2026)", xlim=(0, 2))
ax[1].legend(loc="upper left", fontsize=7.4); tag(ax[1], "(b)")
fig.tight_layout(); save(fig, "fig4_eta")

# =================================================================================================
# 6. ENVIRONMENT
# =================================================================================================
print("== 6. environment")
g = gen.pivot(index="period", columns="fueltypeid", values="generation") / 1000      # thousand MWh -> TWh
ef = emis.set_index("period")["co2-rate-lbs-mwh"].sort_index() * 0.45359237 / 1000
co2_signed = dc_twh_signed * 1e6 * EF / 1e6           # Mt CO2 per year at Ohio's average rate
co2_signed_marg = dc_twh_signed * 1e6 * EF_MARG / 1e6 # Mt CO2 per year at the marginal rate
damage_signed = co2_signed_marg * 1e6 * SCC           # $ per year, valued at the marginal rate
env_per_gw = 1000 * LF * 8760 * EF_MARG * SCC         # $ per year per GW that is not built anywhere

# Full-relocation switching value: the extra destination emissions that offset the domestic
# weighted NPV, holding output, all market flows and the conventional global SCC fixed.
RELOCATION_ETA = 1.0
env_discounted_years = float(np.sum((1 + P["r"]) ** -(YEARS[YEARS >= ENV_START_YEAR] - 2026.0)))
relocation_base = npv(RELOCATION_ETA, stay=0.0, destination_ef=P["ef"])
relocation_pv_per_rate = P["Rd"] * LF * 8760 * SCC * env_discounted_years
relocation_delta_ef = relocation_base["total"] / relocation_pv_per_rate
relocation_destination_ef = P["ef"] + relocation_delta_ef
relocation_at_switch = npv(RELOCATION_ETA, stay=0.0, destination_ef=relocation_destination_ef)
assert abs(relocation_at_switch["total"]) < 1e-5, "the relocation switching value must make NPV zero"
assert npv(RELOCATION_ETA, stay=0.0, destination_ef=P["ef"] * 0.95)["environment"] > 0
assert npv(RELOCATION_ETA, stay=0.0, destination_ef=P["ef"] * 1.05)["environment"] < 0
assert npv(RELOCATION_ETA, stay=1.0, destination_ef=0.0)["environment"] == npv(RELOCATION_ETA, stay=1.0)["environment"], \
    "the destination rate must not matter when all deterred load is cancelled"
print(f"Full relocation: NPV at eta={RELOCATION_ETA:g} switches at +{relocation_delta_ef:.6f} t CO2/MWh "
      f"({100 * relocation_delta_ef / P['ef']:.2f}% above the origin), holding other effects fixed")

# Where could the deterred load go? Full relocation of all Rd MW to each AVERT region (and to the US average),
# at that region's own marginal rate. Same rate concept and year as the origin rate, so the comparison is like
# for like; the NPV keeps owners bearing the cost and all market flows fixed.
reg = avert_regions.copy()
assert int(reg.year.iloc[0]) == AVERT_YEAR, "regional and origin AVERT rates must be from the same year"
reg["ef"] = reg.co2_lb_mwh * 0.45359237 / 1000
origin_row = reg.loc[reg.region == "Mid-Atlantic", "ef"].iloc[0]
assert abs(origin_row - P["ef"]) < 1e-12, "the Mid-Atlantic row must equal the origin rate used elsewhere"
reg["pct"] = 100 * (reg.ef / P["ef"] - 1)
reg["npv1"] = [npv(1.0, stay=0.0, destination_ef=e)["total"] / 1e6 for e in reg.ef]
reg["npv14"] = [npv(1.4, stay=0.0, destination_ef=e)["total"] / 1e6 for e in reg.ef]
regions = reg[~reg.region.isin(["Mid-Atlantic", "United States (average)"])].sort_values("ef")
us_avg = reg[reg.region == "United States (average)"].iloc[0]
n_dirtier = int((regions.ef > relocation_destination_ef).sum())       # NPV at eta=1 negative after full relocation
assert n_dirtier == int((regions.npv1 < 0).sum()), "a region turns the NPV negative exactly when it exceeds the switching rate"
print(f"Regions: {len(regions)} others; {n_dirtier} above the switching rate; US average {us_avg.pct:+.1f}% "
      f"-> NPV at eta=1 {us_avg.npv1:,.1f}m")

fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
for col, c, ls, lab in [("COW", GREY, "-", "coal"), ("NG", ORANGE, "--", "natural gas"), ("NUC", BLUE, ":", "nuclear"),
                        ("WND", GREEN, "-.", "wind"), ("SUN", PURPLE, (0, (1, 1)), "solar")]:
    if col in g:
        ax[0].plot(g.index, g[col], color=c, ls=ls, label=lab)
ax[0].set(ylabel="generation in Ohio, TWh"); ax[0].legend(loc="upper right", ncol=2); tag(ax[0], "(a)")
ax[1].plot(ef.index, ef, color=INK, marker="o", ms=2.5, label="Ohio, average (per MWh generated)")
ax[1].plot(avert.year, avert.co2_lb_mwh * 0.45359237 / 1000, color=ORANGE, ls="--", marker="s", ms=2.8,
           label="Ohio's grid region, marginal (per MWh used)")
ax[1].set(ylabel="tonnes of CO$_2$ per MWh", ylim=(0, 1.0)); ax[1].legend(loc="lower left"); tag(ax[1], "(b)")
fig.tight_layout(); save(fig, "fig5_environment")

env_rows = []
for Rd in (250.0, 500.0, 1000.0):
    env_rows.append([Rd] + [npv(0.0, Rd=Rd, stay=s)["environment"] / 1e6 for s in (0.0, 0.10, 0.25, 0.50)])

# =================================================================================================
# 7. SENSITIVITY, SWITCHING VALUES, OUTPUT
# =================================================================================================
print("== 7. sensitivity")
ETA_C = 1.0
TOR = [("u", r"monthly peak share of contracted capacity, $\bar u$ (0.80--0.70)", dict(u=0.80), dict(u=0.70)),
       ("c", r"carrying charge, $c$ (6--11\%)", dict(c=0.06), dict(c=0.11)),
       ("K", r"transmission cost per MW, $K$ ($\pm$50\%)", dict(K=210_000.0), dict(K=630_000.0)),
       ("alpha", r"households' share, $\alpha$ (0.29--0.58)", dict(alpha=0.29), dict(alpha=0.58)),
       ("inc", "who bears the data-centre cost (passed on / owners)", dict(incidence="passed"), dict()),
       ("admin", r"administrative cost, $A$ (\$10m--\$0 a year)", dict(admin=10e6), dict(admin=0.0)),
       ("r", r"discount rate, $r$ (7\%--2\%)", dict(r=0.07), dict()),
       ("ramp", "ramp-up of signed load (tariff minimum / none)", dict(), dict(ramp=())),
       ("b", r"avoided overbuilding, $b$ (0--1\%)", dict(), dict(b=0.01)),
       ("stay", r"deterred load not rebuilt elsewhere (0--25\%)", dict(), dict(stay=0.25))]
tor = pd.DataFrame([dict(key=k, label=l, lo=npv(ETA_C, **a)["total"] / 1e6, hi=npv(ETA_C, **b)["total"] / 1e6)
                    for k, l, a, b in TOR])
tor["range"] = (tor.hi - tor.lo).abs()
tor = tor.sort_values("range")
cen = npv(ETA_C)["total"] / 1e6
fig, ax = plt.subplots(figsize=(6.2, 3.4))
for i, (_, rr) in enumerate(tor.iterrows()):
    ax.plot([rr.lo, rr.hi], [i, i], color=GREY, lw=0.9)
    ax.plot([rr.lo], [i], "o", color=ORANGE, ms=4.5); ax.plot([rr.hi], [i], "s", color=BLUE, ms=4.2)
ax.axvline(cen, color=INK, lw=0.9); ax.axvline(0, color=GREY, lw=0.6, ls=(0, (1, 2)))
ax.set_yticks(range(len(tor))); ax.set_yticklabels([l.replace("--", "–").replace("\\%", "%") for l in tor.label], fontsize=8)
ax.set(xlabel=r"weighted NPV at $\eta=1$, \$m (2026)"); ax.grid(axis="y", visible=False)
ax.plot([], [], "o", color=ORANGE, label="first value in brackets"); ax.plot([], [], "s", color=BLUE, label="second value in brackets")
ax.legend(loc="lower right")
fig.tight_layout(); save(fig, "fig6_sensitivity")

# ---- tables -----------------------------------------------------------------------------------
def write(name, s):
    s = re.sub(r"(&\s*(?:\\textbf\{)?)-(\d)", r"\1$-$\2", s)
    open(os.path.join(TAB, name), "w").write(s + "\n")


lines = [r"\begin{tabular}{@{}c r r r r r r r@{}}", r"\toprule",
         r"Decile & Median income & Average bill & Bill, \% of & Share of & Share of & \multicolumn{2}{c}{Weight $w$} \\",
         r"\cmidrule(l){7-8}",
         r" & (\$) & (\$ a year) & median income & bills (\%) & income (\%) & $\eta=1$ & $\eta=1.4$ \\", r"\midrule"]
for d_, rr in dec.iterrows():
    lines.append(f"{d_} & {rr.median_income:,.0f} & {rr.mean_bill:,.0f} & {rr.bill_pct_income:.1f} & {100*rr.bill_share:.1f} & "
                 f"{100*rr.income_share:.1f} & {w(rr.median_income, 1.0):.2f} & {w(rr.median_income, 1.4):.2f} \\\\")
lines += [r"\midrule", f"All bill payers & & & & 100.0 & 100.0 & {W_households(1.0):.2f} & {W_households(1.4):.2f} \\\\",
          r"\bottomrule", r"\end{tabular}"]
write("tab_deciles.tex", "\n".join(lines))

COLS = [("unweighted", 0.0), ("expert-survey median", 1.0), ("Circular A-4", 1.4)]
res = {e: npv(e) for _, e in COLS}
lines = [r"\begin{tabular}{@{}l r r r@{}}", r"\toprule",
         " & " + " & ".join(f"{n}" for n, _ in COLS) + r" \\",
         " & " + " & ".join(f"$\\eta={e:g}$" for _, e in COLS) + r" \\", r"\midrule"]
for key, lab in [("transfer_gain", "Cost shift: gain to other customers"), ("transfer_loss", "Cost shift: loss to data-centre side"),
                 ("screening", r"Avoided overbuilding ($b=0$)"), ("environment", "Environment (central: zero)"),
                 ("admin", "Administrative cost")]:
    lines.append(lab + " & " + " & ".join(f"{res[e][key]/1e6:,.1f}" for _, e in COLS) + r" \\")
lines += [r"\midrule", r"\textbf{Net present value} & " + " & ".join(f"\\textbf{{{res[e]['total']/1e6:,.1f}}}" for _, e in COLS) + r" \\",
          r"\quad all of it passed on to consumers & " + " & ".join(f"{npv(e, incidence='passed')['total']/1e6:,.1f}" for _, e in COLS) + r" \\",
          rf"\quad partial pass-through, {100 * PASS_PART:.0f}\% passed on & " + " & ".join(f"{npv(e, incidence=PASS_PART)['total']/1e6:,.1f}" for _, e in COLS) + r" \\",
          r"\bottomrule", r"\end{tabular}"]
write("tab_npv.tex", "\n".join(lines))

# The one-way sensitivity behind the tornado figure, as a table for the appendix (largest effect first)
lines = [r"\begin{tabular}{@{}l r r@{}}", r"\toprule",
         r" & \multicolumn{2}{c}{Weighted NPV at $\eta=1$, \$m (2026)} \\", r"\cmidrule(l){2-3}",
         r"Input (range) & First value & Second value \\", r"\midrule"]
for _, rr in tor.sort_values("range", ascending=False).iterrows():
    lines.append(f"{rr.label[0].upper() + rr.label[1:]} & {rr.lo:,.1f} & {rr.hi:,.1f} \\\\")
lines += [r"\midrule", f"Central case & \\multicolumn{{2}}{{c}}{{{cen:,.1f}}} \\\\", r"\bottomrule", r"\end{tabular}"]
write("tab_sensitivity.tex", "\n".join(lines))

lines = [r"\begin{tabular}{@{}r r r r r@{}}", r"\toprule",
         r"Kept out of Ohio & \multicolumn{4}{c}{Share not built elsewhere} \\", r"\cmidrule(l){2-5}",
         r"(MW) & 0\% & 10\% & 25\% & 50\% \\", r"\midrule"]
for row in env_rows:
    lines.append(f"{row[0]:,.0f} & " + " & ".join(f"{v:,.0f}" for v in row[1:]) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
write("tab_environment.tex", "\n".join(lines))

lines = [r"\begin{tabular}{@{}l r r r r@{}}", r"\toprule",
         r" & Marginal CO$_2$ rate & Difference from & \multicolumn{2}{c}{NPV, \$m (2026)} \\", r"\cmidrule(l){4-5}",
         r"Destination (AVERT region) & (t per MWh used) & Ohio's region (\%) & $\eta=1$ & $\eta=1.4$ \\", r"\midrule"]
for _, rr in reg[reg.region != "United States (average)"].sort_values("ef").iterrows():
    name = "Mid-Atlantic (Ohio's region)" if rr.region == "Mid-Atlantic" else rr.region
    pct = "0.0" if rr.region == "Mid-Atlantic" else f"{rr.pct:+.1f}"
    lines.append(f"{name} & {rr.ef:.3f} & {pct} & {rr.npv1:,.1f} & {rr.npv14:,.1f} \\\\")
lines += [r"\midrule", f"United States (average) & {us_avg.ef:.3f} & {us_avg.pct:+.1f} & {us_avg.npv1:,.1f} & {us_avg.npv14:,.1f} \\\\",
          r"\bottomrule", r"\end{tabular}"]
write("tab_relocation.tex", "\n".join(lines).replace("+", "$+$"))

# The same comparison as a chart (used in the presentation): NPV at eta = 1 by destination, cleanest at the top
rows = pd.concat([us_avg.to_frame().T, reg[reg.region != "United States (average)"].sort_values("ef", ascending=False)])
names = [("Mid-Atlantic (Ohio's region)" if r.region == "Mid-Atlantic" else
          f"{r.region} ({r.pct:+.0f}%)".replace("-", "−")) for r in rows.itertuples()]
colours = [GREY if r.region == "Mid-Atlantic" else (BLUE if r.npv1 >= 0 else ORANGE) for r in rows.itertuples()]
fig, ax = plt.subplots(figsize=(4.6, 3.4))
y = np.r_[0, np.arange(1, len(rows)) + 0.6]                           # gap between the US average and the regions
ax.barh(y, rows.npv1.astype(float), color=colours, height=0.7)
ax.barh(y[0], float(rows.npv1.iloc[0]), color="none", edgecolor=INK, hatch="///", height=0.7)
ax.axvline(0, color=INK, lw=0.8)
ax.set_yticks(y, names)
ax.set_axisbelow(True); ax.grid(axis="y", visible=False)
ax.set(xlabel=r"weighted NPV at $\eta=1$, \$m (2026)")
fig.tight_layout(); save(fig, "fig_relocation")

# The same comparison for the paper, at both marked values of eta (replaces the relocation table)
names = [("Mid-Atlantic (Ohio's region)" if r.region == "Mid-Atlantic" else
          f"{r.region} ({r.pct:+.0f}%)".replace("-", "−")) for r in rows.itertuples()]
fig, ax = plt.subplots(figsize=(5.2, 4.6))
y = np.r_[0, np.arange(1, len(rows)) + 0.6]
ax.barh(y + 0.19, rows.npv1.astype(float), height=0.36, color=BLUE, edgecolor="white", lw=0.5, label=r"$\eta=1$")
ax.barh(y - 0.19, rows.npv14.astype(float), height=0.36, color=ORANGE, edgecolor="white", lw=0.5, hatch="///",
        label=r"$\eta=1.4$")
ax.axvline(0, color=INK, lw=0.8)
ax.set_yticks(y, names)
ax.set_axisbelow(True); ax.grid(axis="y", visible=False)
ax.set(xlabel=r"weighted NPV, \$m (2026)")
ax.legend(loc="lower right")
fig.tight_layout(); save(fig, "fig_relocation_eta")

UNUSED_COST = (1 - P["u"]) * P["c"] * P["K"] * Q_SIGN          # full-load yearly cost of reserved but unused capacity

# Baseline against the tariff over the appraisal period: what other customers pay each year for the
# capacity that the signed load reserves but does not use, and the cost shift between the two
ramp_t = np.array([P["ramp"][i] if i < len(P["ramp"]) else 1.0 for i in range(len(YEARS))])
unused_t = (1 - P["u"]) * P["c"] * P["K"] * Q_SIGN * ramp_t / 1e6        # baseline: other customers pay all of it
shift_t = flows(P)[0] / 1e6                                               # the cost shift T_t
tariff_t = unused_t - shift_t                                             # what other customers still pay
x = np.r_[YEARS, YEARS[-1] + 1]
fig, ax = plt.subplots(figsize=(6.4, 3.0))
ax.fill_between(x, np.r_[tariff_t, tariff_t[-1]], np.r_[unused_t, unused_t[-1]], step="post",
                color=ORANGE, alpha=0.35, lw=0)
ax.step(x, np.r_[unused_t, unused_t[-1]], where="post", color=INK, lw=1.6)
ax.step(x, np.r_[tariff_t, tariff_t[-1]], where="post", color=BLUE, lw=1.6)
ax.text(2033.5, unused_t[-1] + 1.6, "without the tariff (baseline)", ha="center", va="bottom", fontsize=8.5, color=INK)
ax.text(2033.5, tariff_t[-1] - 1.6, "with the tariff", ha="center", va="top", fontsize=8.5, color=BLUE)
ax.text(2033.5, (unused_t[-1] + tariff_t[-1]) / 2, f"cost shift to data centres\n\\${shift_t[-1]:.1f}m a year",
        ha="center", va="center", fontsize=8.5, color=INK)
ax.set(xlim=(2026, 2038), ylim=(0, unused_t.max() * 1.2), ylabel=r"\$m a year (2026 prices)",
       xticks=range(2026, 2039, 2))
ax.set_axisbelow(True); ax.grid(axis="x", visible=False)
fig.tight_layout(); save(fig, "fig_timepath")

# Joint scenarios: combinations of values from the one-way ranges (no new inputs)
JOINT = [("Central case: owners bear the cost", dict()),
         ("Cost passed on to consumers", dict(incidence="passed")),
         (r"Passed on, and monthly peak share $\bar u=0.80$", dict(incidence="passed", u=0.80)),
         (r"Passed on, and administrative cost \$10m a year", dict(incidence="passed", admin=10e6)),
         (r"Owners, administrative cost \$10m a year, and $\bar u=0.80$", dict(admin=10e6, u=0.80))]
lines = [r"\begin{tabular}{@{}l r r r r@{}}", r"\toprule",
         r" & \multicolumn{3}{c}{NPV, \$m (2026)} & Switching \\", r"\cmidrule(lr){2-4}",
         r"Scenario & $\eta=0$ & $\eta=1$ & $\eta=1.4$ & value of $\eta$ \\", r"\midrule"]
for lab, kw in JOINT:
    sw = switch_eta(**kw)
    lines.append(lab + " & " + " & ".join(f"{npv(e, **kw)['total']/1e6:,.1f}" for e in (0.0, 1.0, 1.4))
                 + " & " + ("none" if math.isnan(sw) else f"{sw:.2f}") + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
write("tab_joint.tex", "\n".join(lines))
PA = dict(incidence="passed", admin=10e6)
# Break-even running cost: the A (per year) at which the weighted NPV is zero; NPV is linear in A
ANN = float(np.sum((1 + P["r"]) ** -(YEARS - 2026.0)))
def a_star(eta, **kw):
    r_ = npv(eta, **kw)
    return P["admin"] + r_["total"] / (r_["w_rp"] * ANN)
A_STAR = {(inc, e): a_star(e, incidence=inc) for inc in ("owners", "passed") for e in (1.0, 1.4)}
for (inc, e), v in A_STAR.items():
    assert abs(npv(e, incidence=inc, admin=v)["total"]) < 1e-3 and v > P["admin"], "break-even running cost check"
# Distributional alternatives use the same cash flows and discounting as the central NPV.
# Every vector allocates one dollar. Combining the Ohio and business shares before normalising
# also redirects protected bill savings to businesses that help finance the rider.
equivalent_us = national_equivalent_incomes().groupby("group").median_equivalent_income
equivalent_ohio = np.array([wmedian(g.y / np.sqrt(g.NP), g.WGTP) for _, g in o.groupby("decile")])
bill_income = dec.median_income.to_numpy()
spread_income = us_dec.median_income.to_numpy()
owner_income = own.median_income.to_numpy()
bill_fraction = P["alpha"] * dec.bill_share.to_numpy()
business_fraction = (1 - P["alpha"]) * us_dec.income_share.to_numpy()
# BLS CE series IDs in the cache identify both inputs for each decile (annual, 2024).
ce = pd.read_csv(cached("bls_ce_2024_spending_deciles.csv")).set_index("decile").loc[range(1, 11)]
spending_total = (ce.average_expenditure * ce.consumer_units_thousands).to_numpy()
expenditure_share = spending_total / spending_total.sum()


def incidence_specification(floor=0, equivalent=False, protection=0, spending=False, business_spending=False):
    reference = Y_MED
    incomes = (bill_income, spread_income, owner_income)
    if equivalent:
        reference = equivalent_us.get_group("reference").iloc[0]
        incomes = (equivalent_ohio, equivalent_us.get_group("decile"), equivalent_us.get_group("owner"))
    ratios = [np.maximum(np.asarray(y) / reference, floor) for y in incomes]
    bills = bill_fraction.copy()
    bills[0] *= 1 - protection
    business = (1 - P["alpha"]) * expenditure_share if business_spending else business_fraction
    payer_total = bills.sum() + business.sum()
    passed_share = expenditure_share if spending else us_dec.income_share.to_numpy()

    def weights(eta, incidence):
        household, spread, owners = [ratio ** -eta for ratio in ratios]
        recipients = (bills @ household + business @ spread) / payer_total
        payers = own.share.to_numpy() @ owners if incidence == "owners" else passed_share @ spread
        return recipients, payers

    return weights


specifications = [
    ("Central case", {}),
    (r"Income floor at 25\% of US median", dict(floor=.25)),
    (r"Income floor at 50\% of US median", dict(floor=.50)),
    ("Income adjusted for household size", dict(equivalent=True)),
    ("Consumer costs follow expenditure", dict(spending=True)),
    ("All business pass-through follows expenditure", dict(spending=True, business_spending=True)),
    ("Half of bottom-decile bills protected", dict(protection=.5)),
]
lines = [r"\begin{tabular}{@{}lrrr@{\hspace{1.2em}}rrr@{}}", r"\toprule",
         r" & \multicolumn{3}{c}{Owners pay} & \multicolumn{3}{c}{Consumers pay} \\",
         r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
         r"Specification & $\eta=1$ & $1.4$ & $\eta^*$ & $\eta=1$ & $1.4$ & $\eta^*$ \\", r"\midrule"]
for label, options in specifications:
    weights = incidence_specification(**options)
    cells = []
    for incidence in ("owners", "passed"):
        assert np.allclose(weights(0, incidence), [1, 1])
        # Locate all sign changes over the paper's reported range. Check the sign
        # on both sides so a high-eta reversal remains visible in the table.
        def value(eta):
            return npv(eta, incidence=incidence, incidence_weights=weights)["total"] / 1e6
        grid = np.linspace(0, 2, 401)
        values = np.array([value(e) for e in grid])
        crossings = []
        for k in np.flatnonzero(np.diff(values >= 0)):
            lo, hi = grid[k:k+2]
            for _ in range(30):
                mid = (lo + hi) / 2
                if (value(mid) >= 0) == (values[k] >= 0):
                    lo = mid
                else:
                    hi = mid
            crossings.append(f"{(lo + hi)/2:.2f}")
        cells.extend([f"{value(1):.1f}", f"{value(1.4):.1f}", ", ".join(crossings) or "---"])
        if not options:
            assert all(np.isclose(value(e), npv(e, incidence=incidence)["total"] / 1e6) for e in (0, 1, 1.4, 2))
    lines.append(" & ".join([label] + cells) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
write("tab_incidence.tex", "\n".join(lines))

fig, ax = plt.subplots(figsize=(6.2, 3.05))
utilisation = np.linspace(.70, .85, 61)
for incidence, label, colour in [("owners", "Owners", BLUE), ("passed", "Consumers", ORANGE)]:
    for eta, style in [(1., "-"), (1.4, "--")]:
        ceilings = np.array([a_star(eta, u=u, incidence=incidence) for u in utilisation])
        for u, ceiling in zip(utilisation, ceilings):
            assert abs(npv(eta, u=u, incidence=incidence, admin=ceiling)["total"]) < 1e-4
        ax.plot(100 * utilisation, ceilings / 1e6, style, color=colour, label=rf"{label}, $\eta={eta:g}$")
ax.axhline(P["admin"] / 1e6, ls=":", color=GREY, label="Assumed annual cost")
ax.axvline(100 * P["u"], lw=.8, color=GREY, alpha=.7)
ax.set(xlabel="Monthly peak demand as a share of contracted capacity (%)",
       ylabel="Break-even annual cost ($m, 2026)", xlim=(70, 85), ylim=(0, None))
ax.legend(ncol=2, loc="upper right")
fig.tight_layout()
save(fig, "fig_admin_threshold")

ADMIN_PV_HI = 10e6 * sum((1 + P["r"]) ** -(YEARS - 2026.0))
assert npv(1.0, **PA)["total"] < 0 and npv(1.4, **PA)["total"] < 0, "the text says this scenario is negative at eta = 1 and 1.4"
assert npv(1.0, admin=10e6, u=0.80)["PV_T"] < ADMIN_PV_HI, "the text says this scenario costs more to run than it moves"

# ---- numbers.tex: every number the paper quotes ------------------------------------------------
N = {}
def num(name, value, d=1):
    s = f"{value:,.{d}f}".replace(",", "{,}")
    N[name] = r"\ensuremath{-}" + s[1:] if s.startswith("-") else s


# Isolate the effective post-ramp floor for three hypothetical contract portfolios.
# All contracts have the stated affiliated capacity, including a four-year DCT ramp.
discount = (1 + P["r"]) ** -(YEARS - YEARS[0])
benchmark_transfers = flows(P)[0]
after_ramp = YEARS >= YEARS[0] + 4
for capacity, name in [(50, "Fifty"), (100, "Hundred"), (200, "TwoHundred")]:
    floor_mw = (15 + .85 * (capacity - 25) if capacity <= 75
                else min(capacity - 17.5, .85 * capacity))
    gap = max(0, floor_mw / capacity - P["u"])
    transfer = np.where(after_ramp, gap * P["c"] * P["K"] * Q_SIGN, benchmark_transfers)
    num("TierPV" + name, transfer @ discount / 1e6)
num("ProxyRate", P["c"] * P["K"] / 12000, 2)
for name, settings in [("CloudSpending", dict(spending=True)),
                       ("AllSpending", dict(spending=True, business_spending=True))]:
    result = npv(1, incidence="passed", incidence_weights=incidence_specification(**settings))
    num(name + "Abs", abs(result["total"]) / 1e6)

N["LastYear"] = str(LAST); N["LastMonth"] = LAST_MONTH
num("ComTwhFirst", oh.COM[2001]); num("ComTwhMid", oh.COM[2008]); num("ComTwhPre", oh.COM[2023]); num("ComTwhLast", oh.COM[LAST])
num("ComGrowth", 100 * com_growth, 0); num("ComFlat", 100 * com_flat, 0)
num("ComLastTwelve", com_last12); num("ComPrevTwelve", com_prev12)
num("ResTwhLast", oh.RES[LAST]); num("AllTwhLast", oh.ALL[LAST], 0)
num("AepComFirst", aep.com_mwh[2015] / 1e6); num("AepComTwenty", aep.com_mwh[2020] / 1e6); num("AepComLast", aep.com_mwh[2024] / 1e6)
num("AepComGrowth", 100 * aep_com_growth, 0); num("AepResLast", aep.res_mwh[2024] / 1e6); num("AepTotLast", aep.tot_mwh[2024] / 1e6)
num("AepAvgLoad", AEP_AVG_LOAD_MW, 0); num("AepResCust", N_RES_AEP / 1e6, 2)
num("QcewEmpFirst", q_oh.emp.iloc[0] / 1000); num("QcewEmpLast", q_oh.emp.iloc[-1] / 1000)
num("QcewEstFirst", q_oh.qtrly_estabs.iloc[0], 0); num("QcewEstLast", q_oh.qtrly_estabs.iloc[-1], 0)
num("PriceResLast", oh_price.RES[LAST]); num("PriceIndLast", oh_price.IND[LAST]); num("PriceResPre", oh_price.RES[2020])
num("QInterest", Q_INTEREST, 0); num("QStudy", Q_STUDY, 0); num("QSign", Q_SIGN, 0); num("QPre", Q_PRE, 0)
num("QTotal", Q_SIGN + Q_PRE, 0); num("QWithdrawn", Q_WITHDRAWN, 0)
num("DcTwhSigned", dc_twh_signed); num("DcTwhTotal", dc_twh_total, 0)
num("DcShareAep", 100 * dc_twh_signed / (aep.tot_mwh[2024] / 1e6), 0); num("DcShareOhio", 100 * dc_twh_signed / oh.ALL[LAST], 0)
num("TotRatio", (Q_SIGN + Q_PRE) / AEP_AVG_LOAD_MW)
num("YMed", Y_MED / 1e3)
num("OwnTop", 100 * own.share["pct99to100"]); num("OwnNext", 100 * own.share["pct80to99"])
num("OwnRest", 100 * own.share[["pct00to20", "pct20to40", "pct40to60", "pct60to80"]].sum())
num("EtaMinOwn", ETA_MIN_OWN, 2); num("WOMin", W_owners(ETA_MIN_OWN), 2)
N["DfaQuarter"] = {"1": "first", "2": "second", "3": "third", "4": "fourth"}[DFA_Q[-1]] + " quarter of " + DFA_Q[:4]
num("CapPrePrice", PJM_BRA.price[PJM_BRA.year == "2024/25"].item(), 2)
num("CapFirstPrice", PJM_BRA.price[PJM_BRA.year == "2025/26"].item(), 2)
num("CapRatio", PJM_BRA.price[PJM_BRA.year == "2025/26"].item() / PJM_BRA.price[PJM_BRA.year == "2024/25"].item(), 0)
num("CapDcBn", PJM_DC_BN)
for d_, nm in ((1, "One"), (5, "Five"), (10, "Ten")):
    num(f"DecInc{nm}", dec.median_income[d_] / 1e3); num(f"DecBillPct{nm}", dec.bill_pct_income[d_])
    num(f"DecBillShare{nm}", 100 * dec.bill_share[d_]); num(f"DecIncShare{nm}", 100 * dec.income_share[d_])
    num(f"DecW{nm}", w(dec.median_income[d_], 1.0), 2); num(f"DecWA{nm}", w(dec.median_income[d_], 1.4), 2)
num("BottomTwoBill", 100 * dec.bill_share[[1, 2]].sum()); num("BottomTwoInc", 100 * dec.income_share[[1, 2]].sum())
for tagn, e in [("Zero", 0.0), ("One", 1.0), ("AFour", 1.4)]:
    r_ = npv(e)
    num(f"WH{tagn}", W_households(e), 2); num(f"WS{tagn}", W_spread(e), 2); num(f"WO{tagn}", W_owners(e), 2)
    num(f"WRP{tagn}", r_["w_rp"], 2); num(f"NPV{tagn}", r_["total"] / 1e6); num(f"NPVPassed{tagn}", npv(e, incidence="passed")["total"] / 1e6)
    num(f"NPVPart{tagn}", npv(e, incidence=PASS_PART)["total"] / 1e6)
    num(f"Gain{tagn}", r_["transfer_gain"] / 1e6); num(f"Loss{tagn}", r_["transfer_loss"] / 1e6)
num("NPVZeroAbs", abs(npv(0.0)["total"]) / 1e6); num("EtaMinSpread", ETA_MIN_SPREAD, 2); num("WSMin", W_spread(ETA_MIN_SPREAD), 2)
num("EtaSwitch", ETA_SWITCH, 2); num("EtaSwitchPassed", ETA_SWITCH_PASSED, 2)
num("EtaSwitchPart", ETA_SWITCH_PART, 2); num("PassPart", 100 * PASS_PART, 0)
num("BSwitch", 100 * B_SWITCH, 3); num("BSwitchMW", B_SWITCH * Q_WITHDRAWN, 0)
num("Tau", max(0.0, P["m"] - P["u"]), 2); num("U", P["u"], 2); num("M", P["m"], 2); num("C", 100 * P["c"], 1)
num("K", P["K"] / 1e3, 0); num("Alpha", P["alpha"], 3); num("AlphaPct", 100 * P["alpha"], 1)
num("AlphaAepMwh", aep.res_mwh[2024] / aep.tot_mwh[2024], 2); num("AlphaAepRev", aep.res_revenue_k[2024] / aep.tot_revenue_k[2024], 2)
num("Admin", P["admin"] / 1e6, 0); num("R", 100 * P["r"], 0); num("LF", 100 * LF, 0)
num("TFirst", flows(P)[0][0] / 1e6); num("TFull", T_FULL / 1e6); num("PVT", base0["PV_T"] / 1e6); num("PerHousehold", per_household, 2)
num("FullCost", full_cost / 1e6, 0); num("PerHouseholdFull", per_household_full, 0)
num("UnusedMW", (1 - P["u"]) * Q_SIGN, 0); num("UnusedCost", UNUSED_COST / 1e6, 0)
num("PerHouseholdBase", P["alpha"] * UNUSED_COST / N_RES_AEP, 0)
num("PerHouseholdTariff", P["alpha"] * (UNUSED_COST - T_FULL) / N_RES_AEP, 0)
num("ScreenPerPct", 0.01 * Q_WITHDRAWN * P["K"] / 1e6, 0)
num("EF", EF, 3); num("EFFirst", ef[2001], 2); num("SCC", SCC, 0); num("SCCRaw", 190, 0)
num("EFMarg", EF_MARG, 3); N["AvertYear"] = str(AVERT_YEAR); num("CoSignedMarg", co2_signed_marg)
co2_ohio = float(emis.set_index("period")["co2-thousand-metric-tons"][LAST]) / 1000
num("CoOhio", co2_ohio); num("CoShare", 100 * co2_signed / co2_ohio, 0); num("CoSigned", co2_signed); num("DamageSigned", damage_signed / 1e9, 2); num("EnvPerGW", env_per_gw / 1e6, 0)
num("EnvPerMW", env_per_gw / 1e9, 2); num("EnvDiscYears", env_discounted_years, 3)
num("RelocDeltaEF", relocation_delta_ef, 3); num("RelocDeltaPct", 100 * relocation_delta_ef / P["ef"], 1)
num("RelocDestEF", relocation_destination_ef, 3); num("RelocNPV", relocation_base["total"] / 1e6)
num("RelocEta", RELOCATION_ETA, 0)
num("RegN", len(regions), 0); num("RegDirtier", n_dirtier, 0); num("RegCleaner", len(regions) - n_dirtier, 0)
num("RegNegAFour", int((regions.npv14 < 0).sum()), 0); num("RegCleanerOhio", int((regions.pct < 0).sum()), 0)
N["RegMinName"] = regions.region.iloc[0]; num("RegMinPct", abs(regions.pct.iloc[0]), 0); num("RegMinNPV", regions.npv1.iloc[0], 0)
N["RegMaxName"] = regions.region.iloc[-1]; num("RegMaxPct", regions.pct.iloc[-1], 0); num("RegMaxNPVAbs", abs(regions.npv1.iloc[-1]), 0)
num("UsAvgEF", us_avg.ef, 3); num("UsAvgPct", us_avg.pct, 1)
num("UsAvgNPVOneAbs", abs(us_avg.npv1), 1); num("UsAvgNPVAFour", us_avg.npv14, 1)
N["EnvStartYear"] = str(ENV_START_YEAR); N["EnvEndYear"] = str(int(YEARS[-1]))
num("Rd", P["Rd"], 0)
for key, nm in (("u", "U"), ("c", "C"), ("K", "K"), ("admin", "Admin"), ("inc", "Inc"), ("ramp", "Ramp"),
                ("alpha", "Alpha"), ("r", "R"), ("b", "B"), ("stay", "Stay")):
    row = tor.set_index("key").loc[key]
    num(f"Tor{nm}Lo", row.lo); num(f"Tor{nm}Hi", row.hi)
num("TorTopLo", tor.iloc[-1].lo, 0); num("TorTopHi", tor.iloc[-1].hi, 0); num("NPVCen", cen)
num("JointPAOneAbs", abs(npv(1.0, **PA)["total"]) / 1e6); num("JointPAAFourAbs", abs(npv(1.4, **PA)["total"]) / 1e6)
num("LeakCentral", 100 * P["admin"] * ANN / base0["PV_T"]); num("LeakCentralDollars", 100 * P["admin"] * ANN / base0["PV_T"], 2)
for inc, tag_inc in (("owners", "Own"), ("passed", "Passed")):
    r_ = npv(1.0, incidence=inc)
    num(f"GainHundred{tag_inc}One", 100 * (r_["w_rp"] - r_["w_dc"]), 0)   # weighted gain per $100 moved, eta = 1
for inc, tag_inc in (("owners", "Own"), ("passed", "Passed")):
    for e, tag_e in ((1.0, "One"), (1.4, "AFour")):
        r_ = npv(e, incidence=inc)
        num(f"LeakStar{tag_inc}{tag_e}", 100 * (1 - r_["w_dc"] / r_["w_rp"]), 0)
num("AStarOwnOne", A_STAR[("owners", 1.0)] / 1e6); num("AStarOwnAFour", A_STAR[("owners", 1.4)] / 1e6)
num("AStarPassedOne", A_STAR[("passed", 1.0)] / 1e6); num("AStarPassedAFour", A_STAR[("passed", 1.4)] / 1e6)
num("JointPASwitch", switch_eta(**PA), 2); num("JointAdminPV", ADMIN_PV_HI / 1e6)
num("JointAdminShare", 100 * ADMIN_PV_HI / base0["PV_T"], 0)
num("NPVNoRamp", npv(ETA_C, ramp=())["total"] / 1e6); num("NPVSlowRamp", npv(ETA_C, ramp=(0.0, 0.25, 0.50, 0.75))["total"] / 1e6)
N["TorTop"] = tor.iloc[-1].label
write("numbers.tex", "\n".join(f"\\newcommand{{\\n{k}}}{{{v}}}" for k, v in N.items()))

json.dump(dict(numbers=N, deciles=dec.reset_index().to_dict("records"), us_median=Y_MED,
               owners=own.reset_index().to_dict("records"),
               environmental_switching=dict(
                   eta=RELOCATION_ETA, load_mw=P["Rd"], load_factor=LF,
                   first_year=ENV_START_YEAR, last_year=int(YEARS[-1]),
                   discount_rate=P["r"], discounted_years=env_discounted_years,
                   scc=SCC, origin_ef=P["ef"], destination_ef=relocation_destination_ef,
                   delta_ef=relocation_delta_ef, delta_pct=100 * relocation_delta_ef / P["ef"],
                   domestic_weighted_npv=relocation_base["total"],
                   global_climate_effect=relocation_at_switch["environment"],
                   total_at_switch=relocation_at_switch["total"]),
               params={k: v for k, v in P.items()}, npv={str(e): {k: float(v) for k, v in npv(e).items()} for _, e in COLS}),
          open(os.path.join(OUT, "results.json"), "w"), indent=1, default=float)

back = dict(re.findall(r"\\newcommand\{\\n([A-Za-z]+)\}\{(.*)\}", open(os.path.join(TAB, "numbers.tex")).read()))
assert back == N, "numbers.tex does not read back"
print(f"done: {len(N)} numbers; NPV at eta=0 ${npv(0)['total']/1e6:.1f}m, eta=1 ${npv(1)['total']/1e6:.1f}m, "
      f"eta=1.4 ${npv(1.4)['total']/1e6:.1f}m")
