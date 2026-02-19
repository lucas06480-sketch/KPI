import re
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

st.set_page_config(page_title="KPI e-commerce – Gédimat", layout="wide")

# =============================
# Helpers
# =============================
def parse_fr_number(x):
    """Parse nombres FR (virgule décimale, espaces, €)."""
    if pd.isna(x):
        return np.nan
    if isinstance(x, (int, float, np.number)):
        return float(x)
    s = str(x).strip().replace("\xa0", "").replace(" ", "").replace("€", "").replace(",", ".")
    s = s.replace("=", "").replace('"', "")
    return float(s) if s not in ("", "nan", "None") else np.nan


def extract_date_from_order_id(order_id):
    """
    Dans tes commandes : on observe un bloc YYMMDD dans le numéro.
    Ex: LAB2602026596501 -> 26 02 02 => 2026-02-02
    """
    m = re.search(r"(\d{6})", str(order_id))
    if not m:
        return pd.NaT
    yymmdd = m.group(1)
    yy = int(yymmdd[:2])
    mm = int(yymmdd[2:4])
    dd = int(yymmdd[4:6])
    year = 2000 + yy
    try:
        return pd.Timestamp(year, mm, dd)
    except Exception:
        return pd.NaT


def normalize_text(s):
    if pd.isna(s):
        return ""
    return str(s).strip()


def dept_from_cp(cp):
    """
    Code postal -> département (FR).
    cp peut arriver en float (ex: 51000.0).
    """
    if pd.isna(cp):
        return None
    s = str(cp).replace(".0", "").strip()
    # garde uniquement chiffres
    s = re.sub(r"\D", "", s)
    if len(s) < 2:
        return None
    d2 = s[:2]
    # Corse: 20 (approx) -> on mappera en Corse
    return d2


DEPT_TO_REGION = {
    # Auvergne-Rhône-Alpes
    "01":"Auvergne-Rhône-Alpes","03":"Auvergne-Rhône-Alpes","07":"Auvergne-Rhône-Alpes","15":"Auvergne-Rhône-Alpes",
    "26":"Auvergne-Rhône-Alpes","38":"Auvergne-Rhône-Alpes","42":"Auvergne-Rhône-Alpes","43":"Auvergne-Rhône-Alpes",
    "63":"Auvergne-Rhône-Alpes","69":"Auvergne-Rhône-Alpes","73":"Auvergne-Rhône-Alpes","74":"Auvergne-Rhône-Alpes",
    # Bourgogne-Franche-Comté
    "21":"Bourgogne-Franche-Comté","25":"Bourgogne-Franche-Comté","39":"Bourgogne-Franche-Comté","58":"Bourgogne-Franche-Comté",
    "70":"Bourgogne-Franche-Comté","71":"Bourgogne-Franche-Comté","89":"Bourgogne-Franche-Comté","90":"Bourgogne-Franche-Comté",
    # Bretagne
    "22":"Bretagne","29":"Bretagne","35":"Bretagne","56":"Bretagne",
    # Centre-Val de Loire
    "18":"Centre-Val de Loire","28":"Centre-Val de Loire","36":"Centre-Val de Loire","37":"Centre-Val de Loire",
    "41":"Centre-Val de Loire","45":"Centre-Val de Loire",
    # Corse
    "20":"Corse",
    # Grand Est
    "08":"Grand Est","10":"Grand Est","51":"Grand Est","52":"Grand Est","54":"Grand Est","55":"Grand Est",
    "57":"Grand Est","67":"Grand Est","68":"Grand Est","88":"Grand Est",
    # Hauts-de-France
    "02":"Hauts-de-France","59":"Hauts-de-France","60":"Hauts-de-France","62":"Hauts-de-France","80":"Hauts-de-France",
    # Île-de-France
    "75":"Île-de-France","77":"Île-de-France","78":"Île-de-France","91":"Île-de-France","92":"Île-de-France","93":"Île-de-France","94":"Île-de-France","95":"Île-de-France",
    # Normandie
    "14":"Normandie","27":"Normandie","50":"Normandie","61":"Normandie","76":"Normandie",
    # Nouvelle-Aquitaine
    "16":"Nouvelle-Aquitaine","17":"Nouvelle-Aquitaine","19":"Nouvelle-Aquitaine","23":"Nouvelle-Aquitaine","24":"Nouvelle-Aquitaine",
    "33":"Nouvelle-Aquitaine","40":"Nouvelle-Aquitaine","47":"Nouvelle-Aquitaine","64":"Nouvelle-Aquitaine","79":"Nouvelle-Aquitaine",
    "86":"Nouvelle-Aquitaine","87":"Nouvelle-Aquitaine",
    # Occitanie
    "09":"Occitanie","11":"Occitanie","12":"Occitanie","30":"Occitanie","31":"Occitanie","32":"Occitanie","34":"Occitanie",
    "46":"Occitanie","48":"Occitanie","65":"Occitanie","66":"Occitanie","81":"Occitanie","82":"Occitanie",
    # Pays de la Loire
    "44":"Pays de la Loire","49":"Pays de la Loire","53":"Pays de la Loire","72":"Pays de la Loire","85":"Pays de la Loire",
    # Provence-Alpes-Côte d'Azur
    "04":"Provence-Alpes-Côte d'Azur","05":"Provence-Alpes-Côte d'Azur","06":"Provence-Alpes-Côte d'Azur","13":"Provence-Alpes-Côte d'Azur",
    "83":"Provence-Alpes-Côte d'Azur","84":"Provence-Alpes-Côte d'Azur",
    # Guadeloupe / Martinique / Guyane / Réunion / Mayotte (si jamais)
    "97":"Outre-mer","98":"Outre-mer",
}

def region_from_cp(cp):
    d = dept_from_cp(cp)
    if d is None:
        return "Inconnu"
    return DEPT_TO_REGION.get(d, "Inconnu")


def pct(x):
    if pd.isna(x):
        return "—"
    return f"{x:.2%}"


def euro(x, digits=0):
    if pd.isna(x):
        return "—"
    fmt = f"{{:,.{digits}f}}".format(x).replace(",", " ")
    return f"{fmt} €"


# =============================
# Load data
# =============================
@st.cache_data
def load_data(magasin_csv, visites_csv, pages_csv, commandes_file, magasins_ref_file):
    magasin = pd.read_csv(magasin_csv, sep=None, engine="python")
    visites = pd.read_csv(visites_csv, sep=None, engine="python")
    pages = pd.read_csv(pages_csv, sep=None, engine="python")

    # commandes : souvent TSV encodé latin1 même si extension .xls
    try:
        cmd = pd.read_csv(commandes_file, sep="\t", encoding="latin1")
    except Exception:
        cmd = pd.read_excel(commandes_file)

    # ref magasins : idem (souvent TSV)
    try:
        mag_ref = pd.read_csv(magasins_ref_file, sep="\t", encoding="latin1", index_col=False)
    except Exception:
        mag_ref = pd.read_excel(magasins_ref_file)

    # Nettoyage commandes
    num_cols = ["TTC CA hors frais", "HT CA hors frais", "HT Frais", "HT Avoir/Promo", "HT CA total"]
    for c in num_cols:
        if c in cmd.columns:
            cmd[c] = cmd[c].apply(parse_fr_number)

    cmd["Adhérent"] = cmd["Adhérent"].apply(normalize_text)
    cmd["Magasin"] = cmd["Magasin"].apply(normalize_text)
    cmd["order_id"] = cmd["Numéro de commande"].astype(str).str.replace('="', "", regex=False).str.replace('"', "", regex=False)

    cmd["date"] = cmd["order_id"].apply(extract_date_from_order_id)
    cmd["Mois"] = cmd["date"].dt.to_period("M").astype(str)

    # Nettoyage ref magasins + Région
    if "Adhérent" in mag_ref.columns:
        mag_ref["Adhérent"] = mag_ref["Adhérent"].apply(normalize_text)
    if "Magasin" in mag_ref.columns:
        mag_ref["Magasin"] = mag_ref["Magasin"].apply(normalize_text)

    # Région depuis Code postal
    if "Code postal" in mag_ref.columns:
        mag_ref["Région"] = mag_ref["Code postal"].apply(region_from_cp)
    else:
        mag_ref["Région"] = "Inconnu"

    return magasin, visites, pages, cmd, mag_ref


# =============================
# Sidebar
# =============================
st.sidebar.title("Paramètres fichiers")

magasin_path = st.sidebar.text_input("CSV – Magasin e-commerce", "Magasin_ecommerce_-_Gedimat.csv")
visites_path = st.sidebar.text_input("CSV – Visites magasins adhérents", "Visites_Magasins__Adhérents_-_Gedimat.csv")
pages_path = st.sidebar.text_input("CSV – Pages famille", "Pages_famille_-_Gedimat.csv")
cmd_path = st.sidebar.text_input("Commandes (.xls/.csv)", "commandes.xls")
mag_ref_path = st.sidebar.text_input("Référentiel magasins (.xls)", "magasins.xls")

magasin, visites, pages, cmd, mag_ref = load_data(
    magasin_path, visites_path, pages_path, cmd_path, mag_ref_path
)

st.title("Dashboard KPI e-commerce – Gédimat")

# =============================
# Construire le périmètre "e-commerce"
# =============================
# Ici on considère qu'un adhérent est "e-commerce" s'il a au moins 1 magasin Type = 'Site e-commerce'
if "Type" in mag_ref.columns and "Adhérent" in mag_ref.columns:
    adh_ecommerce = set(
        mag_ref.loc[mag_ref["Type"].astype(str).str.contains("e-commerce", case=False, na=False), "Adhérent"]
        .dropna()
        .unique()
        .tolist()
    )
else:
    adh_ecommerce = set()

# Ajout infos ref sur commandes via Adhérent
ref_cols = ["Adhérent"]
for c in ["Région", "Type"]:
    if c in mag_ref.columns:
        ref_cols.append(c)

ref_unique = mag_ref[ref_cols].drop_duplicates(subset=["Adhérent"])
cmd2 = cmd.merge(ref_unique, on="Adhérent", how="left")

# =============================
# Filtres (sidebar)
# =============================
st.sidebar.divider()
st.sidebar.subheader("Filtres")

only_ecom = st.sidebar.checkbox("Magasins e-commerce uniquement", value=True)

# Région (depuis ref)
regions = sorted([r for r in cmd2["Région"].dropna().unique().tolist() if r != ""])
region_sel = st.sidebar.multiselect("Région", options=regions, default=regions)

# Adhérent
adh_options = sorted([a for a in cmd2["Adhérent"].dropna().unique().tolist() if a != ""])
adh_sel = st.sidebar.multiselect("Adhérent", options=adh_options, default=[])

# Seuils alertes
st.sidebar.divider()
st.sidebar.subheader("Alertes (chute)")

drop_ca_pct = st.sidebar.slider("Chute CA vs M-1 (en %)", min_value=5, max_value=80, value=20, step=5) / 100.0
drop_conv_pct = st.sidebar.slider("Chute conversion vs M-1 (en %)", min_value=5, max_value=80, value=20, step=5) / 100.0

# =============================
# Appliquer filtres sur commandes
# =============================
filtered = cmd2.copy()

if only_ecom and len(adh_ecommerce) > 0:
    filtered = filtered[filtered["Adhérent"].isin(adh_ecommerce)]

if region_sel:
    filtered = filtered[filtered["Région"].isin(region_sel)]

if adh_sel:
    filtered = filtered[filtered["Adhérent"].isin(adh_sel)]

# =============================
# Choix mois (MTD)
# =============================
available_months = (
    filtered.dropna(subset=["date"])
    .assign(Mois=lambda d: d["date"].dt.to_period("M").astype(str))
    ["Mois"]
    .unique()
)
available_months = sorted(available_months)

st.sidebar.divider()
st.sidebar.subheader("Période")

if len(available_months) == 0:
    st.error("Aucune date exploitable trouvée dans les commandes (vérifie le format des numéros de commande).")
    st.stop()

default_month = available_months[-1]
month_sel = st.sidebar.selectbox("Mois (référence)", options=available_months, index=len(available_months)-1)

# Définir MTD et M-1 (même fenêtre de jours si mois courant)
max_date = filtered["date"].max()
sel_period = pd.Period(month_sel)

sel_start = sel_period.start_time.normalize()
sel_end_full = sel_period.end_time.normalize()

# Si le mois sélectionné correspond au dernier mois de données, on fait un vrai MTD jusqu'à max_date (sinon mois plein)
if pd.notna(max_date) and sel_period == max_date.to_period("M"):
    mtd_end = max_date.normalize()
    mtd_days = mtd_end.day
else:
    mtd_end = sel_end_full
    mtd_days = sel_end_full.day

prev_period = (sel_period - 1)
prev_start = prev_period.start_time.normalize()

# On prend la même fenêtre de jours pour M-1 (si possible), sinon fin du mois M-1
prev_end_candidate = prev_start + pd.Timedelta(days=mtd_days - 1)
prev_end = min(prev_end_candidate, prev_period.end_time.normalize())

# =============================
# KPI cards (global)
# =============================
# KPIs trafic (issus du CSV "Magasin_ecommerce") restent globaux (pas de mapping fiable Magasin <-> trafic ici)
total_sessions = magasin["Sessions"].sum() if "Sessions" in magasin.columns else np.nan
total_visitors = magasin["Visiteurs"].sum() if "Visiteurs" in magasin.columns else np.nan
total_orders_ga = magasin["Commandes"].sum() if "Commandes" in magasin.columns else np.nan
bounce_weighted = (
    (magasin["Taux de rebond"] * magasin["Sessions"]).sum() / max(total_sessions, 1)
    if ("Taux de rebond" in magasin.columns and "Sessions" in magasin.columns)
    else np.nan
)
conv_sessions = total_orders_ga / max(total_sessions, 1)

# KPIs ventes (filtrés)
orders_sales = filtered["order_id"].nunique()
ca_ttc = filtered["TTC CA hors frais"].sum() if "TTC CA hors frais" in filtered.columns else np.nan
aov_ttc = ca_ttc / max(orders_sales, 1)

# MTD vs M-1 (ventes)
mtd_df = filtered[(filtered["date"] >= sel_start) & (filtered["date"] <= mtd_end)]
m1_df  = filtered[(filtered["date"] >= prev_start) & (filtered["date"] <= prev_end)]

mtd_orders = mtd_df["order_id"].nunique()
m1_orders  = m1_df["order_id"].nunique()

mtd_ca = mtd_df["TTC CA hors frais"].sum() if "TTC CA hors frais" in mtd_df.columns else np.nan
m1_ca  = m1_df["TTC CA hors frais"].sum() if "TTC CA hors frais" in m1_df.columns else np.nan

def delta_pct(curr, prev):
    if pd.isna(curr) or pd.isna(prev) or prev == 0:
        return np.nan
    return (curr - prev) / prev

d_ca = delta_pct(mtd_ca, m1_ca)
d_orders = delta_pct(mtd_orders, m1_orders)

st.caption(
    f"Fenêtre MTD : {sel_start.date()} → {mtd_end.date()} | "
    f"Comparatif M-1 : {prev_start.date()} → {prev_end.date()} | "
    f"Périmètre : {'e-commerce' if only_ecom else 'tous types'}"
)

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Sessions (trafic global)", f"{int(total_sessions):,}".replace(",", " ") if pd.notna(total_sessions) else "—")
c2.metric("Conversion (trafic global)", pct(conv_sessions))
c3.metric("CA TTC (filtré) – MTD", euro(mtd_ca), delta=pct(d_ca) if pd.notna(d_ca) else None)
c4.metric("Commandes (filtré) – MTD", f"{int(mtd_orders):,}".replace(",", " "), delta=pct(d_orders) if pd.notna(d_orders) else None)
c5.metric("Panier moyen (filtré)", euro(aov_ttc, 0))

st.divider()

# =============================
# Alertes "chute magasin e-commerce"
# =============================
# Alerte CA par magasin (sur ventes : fiable)
mag_mtd = (
    mtd_df.groupby("Magasin", as_index=False)
    .agg(Commandes=("order_id", "nunique"), CA_TTC=("TTC CA hors frais", "sum"))
)
mag_m1 = (
    m1_df.groupby("Magasin", as_index=False)
    .agg(Commandes_M1=("order_id", "nunique"), CA_TTC_M1=("TTC CA hors frais", "sum"))
)

alerts = mag_mtd.merge(mag_m1, on="Magasin", how="left")

alerts["ΔCA%"] = alerts.apply(lambda r: delta_pct(r["CA_TTC"], r["CA_TTC_M1"]), axis=1)
alerts["ΔCmd%"] = alerts.apply(lambda r: delta_pct(r["Commandes"], r["Commandes_M1"]), axis=1)

# Conversion : seulement si tu as une source conversion par mois.
# Ici, on tente de la calculer depuis "Magasin_ecommerce" si une colonne Mois existe (sinon on désactive).
conversion_alerts_enabled = False
if "Mois" in magasin.columns and "Nom Magasin" in magasin.columns and "Sessions" in magasin.columns and "Commandes" in magasin.columns:
    conversion_alerts_enabled = True

if conversion_alerts_enabled:
    # On suppose que "magasin" contient une ligne par magasin et mois (rare). Si non: cette partie ne s'applique pas.
    # Conversion actuelle / M-1
    mag_conv = magasin.copy()
    mag_conv["Mois"] = mag_conv["Mois"].astype(str)

    cur_conv = mag_conv[mag_conv["Mois"] == month_sel].copy()
    prev_conv = mag_conv[mag_conv["Mois"] == str(prev_period)].copy()

    cur_conv["Conv"] = cur_conv["Commandes"] / cur_conv["Sessions"].replace(0, np.nan)
    prev_conv["Conv_M1"] = prev_conv["Commandes"] / prev_conv["Sessions"].replace(0, np.nan)

    conv_join = cur_conv[["Nom Magasin", "Conv"]].merge(
        prev_conv[["Nom Magasin", "Conv_M1"]],
        on="Nom Magasin",
        how="left"
    )
    conv_join["ΔConv%"] = (conv_join["Conv"] - conv_join["Conv_M1"]) / conv_join["Conv_M1"].replace(0, np.nan)

    # Si tu arrives à aligner "Nom Magasin" (trafic) avec "Magasin" (ventes), on peut merger ici.
    # En l'état, nomenclatures différentes => on ne merge pas automatiquement.
else:
    conv_join = None

# Filtrer alertes (CA)
alerts_ca = alerts[(alerts["ΔCA%"].notna()) & (alerts["ΔCA%"] <= -drop_ca_pct)].copy()
alerts_ca = alerts_ca.sort_values("ΔCA%", ascending=True)

st.subheader("🚨 Alertes (chute)")

if len(alerts_ca) == 0:
    st.success(f"Aucune chute CA > {int(drop_ca_pct*100)}% détectée sur la fenêtre MTD vs M-1.")
else:
    st.warning(f"{len(alerts_ca)} magasin(s) avec chute CA ≥ {int(drop_ca_pct*100)}% (MTD vs M-1).")
    show = alerts_ca.copy()
    show["CA_TTC"] = show["CA_TTC"].round(2)
    show["CA_TTC_M1"] = show["CA_TTC_M1"].round(2)
    show["ΔCA%"] = (show["ΔCA%"]*100).round(1)
    show["ΔCmd%"] = (show["ΔCmd%"]*100).round(1)
    st.dataframe(show[["Magasin", "CA_TTC", "CA_TTC_M1", "ΔCA%", "Commandes", "Commandes_M1", "ΔCmd%"]], use_container_width=True)

if not conversion_alerts_enabled:
    st.info("Alerte conversion : non activée car ton export trafic ne contient pas d’historique par mois (colonne 'Mois'). "
            "Si tu peux exporter le trafic au format mensuel (Mois, Sessions, Commandes), je l’active automatiquement.")

st.divider()

# =============================
# Tabs
# =============================
tab1, tab2, tab3 = st.tabs(["📈 Évolution mensuelle (ventes)", "🏬 Réseau (adhérents/magasins)", "🧱 Catalogue (rayons)"])

with tab1:
    st.subheader("Évolution mensuelle (CA & commandes) – sur ventes filtrées")

    monthly = (
        filtered.dropna(subset=["date"])
        .groupby("Mois", as_index=False)
        .agg(Commandes=("order_id", "nunique"),
             CA_TTC=("TTC CA hors frais", "sum"))
        .sort_values("Mois")
    )
    monthly["Panier_moyen_TTC"] = monthly["CA_TTC"] / monthly["Commandes"].clip(lower=1)

    cc1, cc2 = st.columns(2)
    with cc1:
        fig = px.line(monthly, x="Mois", y="CA_TTC", markers=True, title="CA TTC (hors frais) par mois")
        st.plotly_chart(fig, use_container_width=True)
    with cc2:
        fig = px.bar(monthly, x="Mois", y="Commandes", title="Commandes par mois")
        st.plotly_chart(fig, use_container_width=True)

    fig = px.line(monthly, x="Mois", y="Panier_moyen_TTC", markers=True, title="Panier moyen TTC par mois")
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(monthly, use_container_width=True)

with tab2:
    st.subheader("Réseau : performance par adhérent / magasin (ventes filtrées)")

    col1, col2 = st.columns(2)

    with col1:
        top_adh = (
            filtered.groupby(["Adhérent", "Région"], as_index=False)
            .agg(Commandes=("order_id", "nunique"),
                 CA_TTC=("TTC CA hors frais", "sum"))
        )
        top_adh["Panier_moyen_TTC"] = top_adh["CA_TTC"] / top_adh["Commandes"].clip(lower=1)
        top_adh = top_adh.sort_values("CA_TTC", ascending=False)

        st.markdown("### Top adhérents (CA TTC)")
        st.dataframe(top_adh.head(30), use_container_width=True)

        fig = px.bar(top_adh.head(15), x="Adhérent", y="CA_TTC", title="Top 15 adhérents – CA TTC")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        top_mag = (
            filtered.groupby(["Magasin", "Adhérent", "Région"], as_index=False)
            .agg(Commandes=("order_id", "nunique"),
                 CA_TTC=("TTC CA hors frais", "sum"))
        )
        top_mag["Panier_moyen_TTC"] = top_mag["CA_TTC"] / top_mag["Commandes"].clip(lower=1)
        top_mag = top_mag.sort_values("CA_TTC", ascending=False)

        st.markdown("### Top magasins (CA TTC)")
        st.dataframe(top_mag.head(30), use_container_width=True)

        fig = px.bar(top_mag.head(15), x="Magasin", y="CA_TTC", title="Top 15 magasins – CA TTC")
        st.plotly_chart(fig, use_container_width=True)

with tab3:
    st.subheader("Catalogue : rayons / pages famille")

    if "rayon" in pages.columns and "Sessions" in pages.columns:
        tmp = pages.copy()
        if "Taux de rebond des pages" in tmp.columns:
            rayon = (
                tmp.groupby("rayon")
                .apply(lambda g: pd.Series({
                    "Sessions": g["Sessions"].sum(),
                    "Taux_rebond_pondere": np.average(g["Taux de rebond des pages"], weights=g["Sessions"])
                }))
                .reset_index()
                .sort_values("Sessions", ascending=False)
            )
        else:
            rayon = (
                tmp.groupby("rayon", as_index=False)
                .agg(Sessions=("Sessions", "sum"))
                .sort_values("Sessions", ascending=False)
            )

        st.dataframe(rayon.head(30), use_container_width=True)

        fig = px.bar(rayon.head(15), x="rayon", y="Sessions", title="Top 15 rayons – Sessions")
        st.plotly_chart(fig, use_container_width=True)

        if "Taux_rebond_pondere" in rayon.columns:
            fig = px.bar(rayon.head(15), x="rayon", y="Taux_rebond_pondere", title="Top 15 rayons – Taux de rebond pondéré")
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Colonnes attendues manquantes dans Pages_famille (au moins 'rayon' et 'Sessions').")

#cd C:\Users\lucas.gonzales\Desktop\KPI
#python -m pip install -U streamlit pandas numpy plotly openpyxl xlrd
#python -m streamlit run app.py


