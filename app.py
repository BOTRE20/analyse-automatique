import re
import warnings
from io import BytesIO

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

warnings.filterwarnings("ignore")

st.set_page_config(page_title="Analyse automatique des données", page_icon="📊", layout="wide")

MOTS_MONTANT = ["montant", "chiffre", "ca", "total", "vente", "ventes", "prix",
                "revenue", "sales", "amount", "price", "valeur"]
MOIS = ["Janv", "Févr", "Mars", "Avr", "Mai", "Juin",
        "Juil", "Août", "Sept", "Oct", "Nov", "Déc"]
MOIS_LONG = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet",
             "août", "septembre", "octobre", "novembre", "décembre"]
AGREGATS = {"Somme": "sum", "Moyenne": "mean", "Nombre de lignes": "count"}
INDICES_DATE = ["date", "jour", "day", "periode", "période", "month", "time"]
MOTS_A_EVITER = ["commission", "quantite", "quantité", "unitaire", "taux", "id"]


# ----------------------------------------------------------------------------
# Chargement des données
# ----------------------------------------------------------------------------
def lire_contenu(contenu: bytes, nom: str) -> pd.DataFrame:
    if nom.lower().endswith((".xlsx", ".xlsm", ".xls")):
        return pd.read_excel(BytesIO(contenu))
    for encodage in ("utf-8", "latin-1"):
        try:
            return pd.read_csv(BytesIO(contenu), sep=None, engine="python", encoding=encodage)
        except Exception:
            continue
    raise ValueError("Impossible de lire ce fichier CSV.")


@st.cache_data(show_spinner="Téléchargement des données...")
def charger_url(url: str) -> pd.DataFrame:
    url = url.strip()
    m = re.search(r"docs\.google\.com/spreadsheets/d/([^/]+)", url)
    if m:  # Google Sheets -> export CSV
        url = f"https://docs.google.com/spreadsheets/d/{m.group(1)}/export?format=csv"
        nom = "donnees.csv"
    else:
        nom = url.split("?")[0].split("/")[-1] or "donnees.csv"
    rep = requests.get(url, timeout=30)
    rep.raise_for_status()
    return lire_contenu(rep.content, nom)


@st.cache_data(show_spinner="Lecture du fichier...")
def charger_fichier(contenu: bytes, nom: str) -> pd.DataFrame:
    return lire_contenu(contenu, nom)


# ----------------------------------------------------------------------------
# Détection automatique des colonnes
# ----------------------------------------------------------------------------
def convertir_dates(s: pd.Series) -> pd.Series:
    """Convertit une colonne en dates (formats AAAA-MM-JJ, JJ/MM/AAAA, Excel...)."""
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    if pd.api.types.is_numeric_dtype(s):
        return pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    t = s.astype(str).str.strip()
    iso = t.str.match(r"^\d{4}-\d{1,2}-\d{1,2}")
    res = pd.to_datetime(t.str[:10].where(iso), format="%Y-%m-%d", errors="coerce")
    reste = t.where(~iso)
    try:
        autre = pd.to_datetime(reste, errors="coerce", dayfirst=True, format="mixed")
    except Exception:
        autre = pd.to_datetime(reste, errors="coerce", dayfirst=True)
    return res.fillna(autre)


def detecter_colonnes(df: pd.DataFrame):
    dates, numeriques, categories = [], [], []
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_datetime64_any_dtype(s):
            dates.append(c)
        elif pd.api.types.is_numeric_dtype(s):
            est_id = s.nunique() == len(s.dropna()) and pd.api.types.is_integer_dtype(s)
            if not est_id:
                numeriques.append(c)
        else:
            propre = s.dropna()
            if len(propre) == 0:
                continue
            echantillon = propre.iloc[:: max(1, len(propre) // 500)]
            chiffres = echantillon.astype(str).str.fullmatch(r"\d+(\.\d+)?").mean()
            taux = convertir_dates(echantillon).notna().mean() if chiffres < 0.5 else 0
            if taux > 0.8:
                dates.append(c)
            elif s.nunique() <= 50 or s.nunique() < 0.5 * len(s):
                categories.append(c)
    return dates, numeriques, categories


def choisir_montant(numeriques):
    """Choisit en priorité une colonne 'montant', 'chiffre d'affaires', 'ventes'..."""
    for mot in MOTS_MONTANT:
        for c in numeriques:
            mots = re.split(r"[^a-zA-Zéèêàùç]+", str(c).lower())
            if mot in mots:
                return c
    for c in numeriques:
        if not any(m in str(c).lower() for m in MOTS_A_EVITER):
            return c
    return numeriques[0] if numeriques else None


def fmt(x, dec=0):
    if pd.isna(x):
        return "-"
    return f"{x:,.{dec}f}".replace(",", " ")


# ----------------------------------------------------------------------------
# Interface : source des données
# ----------------------------------------------------------------------------
st.title("📊 Analyse automatique des données")
st.caption("Chargez un fichier ou collez un lien : les graphiques et résumés sont générés automatiquement.")

onglet_fichier, onglet_lien = st.tabs(["📁 Charger un fichier", "🔗 Utiliser un lien en ligne"])
df = None

with onglet_fichier:
    fichier = st.file_uploader("Fichier CSV ou Excel", type=["csv", "xlsx", "xls", "xlsm"])
    if fichier is not None:
        try:
            df = charger_fichier(fichier.getvalue(), fichier.name)
        except Exception as e:
            st.error(f"Erreur de lecture : {e}")

with onglet_lien:
    url = st.text_input("Lien vers un CSV, un Excel ou une feuille Google Sheets (partagée par lien)")
    if url:
        try:
            df = charger_url(url)
        except Exception as e:
            st.error(f"Impossible de récupérer les données : {e}")

if df is None or df.empty:
    st.info("En attente de données. Chargez un fichier ou collez un lien pour lancer l'analyse.")
    st.stop()

df = df.dropna(how="all").dropna(axis=1, how="all")
cols_dates, cols_num, cols_cat = detecter_colonnes(df)

# ----------------------------------------------------------------------------
# Paramètres (pré-remplis automatiquement, modifiables)
# ----------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Paramètres")
    st.caption("Détectés automatiquement, vous pouvez les modifier.")

    autres = [c for c in df.columns if c not in cols_dates and c not in cols_num]
    options_date = cols_dates + autres + ["(aucune)"]
    idx_date = 0 if cols_dates else len(options_date) - 1
    col_date = st.selectbox("Colonne de date", options_date, index=idx_date)
    col_date = None if col_date == "(aucune)" else col_date

    if cols_num:
        defaut = choisir_montant(cols_num)
        col_montant = st.selectbox("Colonne de valeur (ex. montant)", cols_num, index=cols_num.index(defaut))
    else:
        col_montant = None
        st.warning("Aucune colonne numérique détectée.")

    nom_agregat = st.selectbox("Calcul", list(AGREGATS), index=0)
    agregat = AGREGATS[nom_agregat]

    cats = st.multiselect("Colonnes de catégories", cols_cat, default=cols_cat[:4])

    unite = st.text_input("Unité (facultatif)", value="")

if col_montant is None:
    st.error("Il faut au moins une colonne numérique pour générer les analyses.")
    st.dataframe(df.head(100))
    st.stop()

d = df.copy()
if col_date:
    d[col_date] = convertir_dates(d[col_date])
    d = d.dropna(subset=[col_date])
    if d.empty:
        st.error(f"La colonne « {col_date} » ne contient pas de dates lisibles. Choisissez une autre colonne.")
        st.stop()
    d["_annee"] = d[col_date].dt.year
    d["_mois"] = d[col_date].dt.month
    d["_periode"] = d[col_date].dt.to_period("M").dt.to_timestamp()

etiquette = f"{col_montant}" + (f" ({unite})" if unite else "")
suffixe = f" {unite}" if unite else ""


def agg_serie(data, par):
    return data.groupby(par)[col_montant].agg(agregat).reset_index()


# ----------------------------------------------------------------------------
# Calculs de croissance annuelle (même période pour être comparable)
# ----------------------------------------------------------------------------
croissance = None
annee_cour = annee_prec = None
if col_date and d["_annee"].nunique() >= 2:
    annees = sorted(d["_annee"].unique())
    annee_cour, annee_prec = annees[-1], annees[-2]
    mois_max = d.loc[d["_annee"] == annee_cour, "_mois"].max()
    v_cour = d[(d["_annee"] == annee_cour)][col_montant].agg(agregat)
    v_prec = d[(d["_annee"] == annee_prec) & (d["_mois"] <= mois_max)][col_montant].agg(agregat)
    if v_prec not in (0, None) and not pd.isna(v_prec):
        croissance = (v_cour / v_prec - 1) * 100

# ----------------------------------------------------------------------------
# Onglets d'analyse
# ----------------------------------------------------------------------------
t_resume, t_evol, t_annee, t_cat, t_distrib, t_data = st.tabs(
    ["📋 Résumé", "📈 Évolution", "🆚 Année vs précédente", "🏷️ Par catégorie",
     "📊 Distribution", "🗂️ Données"]
)

# ---- Résumé ----------------------------------------------------------------
with t_resume:
    c1, c2, c3, c4 = st.columns(4)
    total = d[col_montant].agg(agregat)
    c1.metric(f"{nom_agregat} de {col_montant}", fmt(total, 2 if agregat == "mean" else 0) + suffixe)
    c2.metric("Nombre de lignes", fmt(len(d)))
    c3.metric("Moyenne par ligne", fmt(d[col_montant].mean(), 2) + suffixe)
    if croissance is not None:
        c4.metric(f"{annee_cour} vs {annee_prec}", f"{croissance:+.1f} %")
    elif col_date:
        c4.metric("Période", f"{d[col_date].min():%m/%Y} → {d[col_date].max():%m/%Y}")
    else:
        c4.metric("Colonnes", len(df.columns))

    if col_date:
        st.subheader("Comparaisons clés")
        periodes = sorted(pd.Timestamp(p) for p in d["_periode"].unique())
        choix = st.selectbox("Mois à analyser", periodes[::-1],
                             format_func=lambda p: f"{MOIS_LONG[p.month - 1]} {p.year}")

        def lib(p):
            return f"{MOIS_LONG[p.month - 1]} {p.year}"

        def valeur(mask):
            x = d.loc[mask, col_montant]
            return x.agg(agregat) if len(x) else None

        def evol(a, b):
            if a is None or b is None or pd.isna(a) or pd.isna(b) or b == 0:
                return None
            return (a / b - 1) * 100

        def carte(col, titre, a, b):
            pct = evol(a, b)
            if pct is None:
                col.metric(titre, "-")
            else:
                col.metric(titre, f"{pct:+.1f} %", f"{fmt(a - b)}{suffixe}")

        prec = choix - pd.DateOffset(months=1)
        v_mois = valeur((d["_annee"] == choix.year) & (d["_mois"] == choix.month))
        v_prec = valeur((d["_annee"] == prec.year) & (d["_mois"] == prec.month))
        v_an1 = valeur((d["_annee"] == choix.year - 1) & (d["_mois"] == choix.month))
        cumul = valeur((d["_annee"] == choix.year) & (d["_mois"] <= choix.month))
        cumul_an1 = valeur((d["_annee"] == choix.year - 1) & (d["_mois"] <= choix.month))

        k1, k2, k3 = st.columns(3)
        k1.metric(f"{lib(choix).capitalize()}", fmt(v_mois) + suffixe if v_mois is not None else "-")
        carte(k2, f"vs mois précédent ({lib(prec)})", v_mois, v_prec)
        carte(k3, f"vs même mois de l'an dernier ({lib(choix - pd.DateOffset(years=1))})", v_mois, v_an1)

        k4, k5, k6 = st.columns(3)
        k4.metric(f"Cumul {choix.year} (janvier à {MOIS_LONG[choix.month - 1]})",
                  fmt(cumul) + suffixe if cumul is not None else "-")
        k5.metric(f"Cumul {choix.year - 1} (même période)",
                  fmt(cumul_an1) + suffixe if cumul_an1 is not None else "-")
        carte(k6, f"Évolution {choix.year} vs {choix.year - 1}", cumul, cumul_an1)

        phrases = []
        for ref, a, b in [(f"{lib(prec)}", v_mois, v_prec), (f"{lib(choix - pd.DateOffset(years=1))}", v_mois, v_an1)]:
            e = evol(a, b)
            if e is not None:
                phrases.append(f"{'une hausse' if e >= 0 else 'une baisse'} de **{abs(e):.1f} %** par rapport à {ref}")
        if v_mois is not None and phrases:
            st.info(f"En **{lib(choix)}**, le résultat est de **{fmt(v_mois)}{suffixe}**, soit " + " et ".join(phrases) + ".")
        e = evol(cumul, cumul_an1)
        if e is not None:
            plus = "plus" if e >= 0 else "moins"
            st.info(f"Depuis janvier {choix.year}, vous avez réalisé **{fmt(cumul)}{suffixe}**, "
                    f"soit **{abs(e):.1f} % de {plus}** que sur la même période de {choix.year - 1} "
                    f"({fmt(cumul_an1)}{suffixe}).")

    st.subheader("Synthèse automatique")
    lignes = [
        f"Le jeu de données contient **{fmt(len(df))} lignes** et **{len(df.columns)} colonnes**.",
        f"{nom_agregat} de **{col_montant}** : **{fmt(total, 2 if agregat == 'mean' else 0)}{suffixe}**.",
    ]
    if col_date:
        lignes.append(f"Période couverte : du **{d[col_date].min():%d/%m/%Y}** au **{d[col_date].max():%d/%m/%Y}**.")
        mensuel = agg_serie(d, "_periode")
        if len(mensuel) > 0:
            haut = mensuel.loc[mensuel[col_montant].idxmax()]
            bas = mensuel.loc[mensuel[col_montant].idxmin()]
            lignes.append(f"Meilleur mois : **{haut['_periode']:%m/%Y}** ({fmt(haut[col_montant])}{suffixe}) ; "
                          f"mois le plus faible : **{bas['_periode']:%m/%Y}** ({fmt(bas[col_montant])}{suffixe}).")
    if croissance is not None:
        sens = "hausse" if croissance >= 0 else "baisse"
        lignes.append(f"**{annee_cour}** est en **{sens} de {abs(croissance):.1f} %** par rapport à "
                      f"**{annee_prec}** (sur les mêmes mois).")
    for c in cats[:3]:
        top = d.groupby(c)[col_montant].agg(agregat).sort_values(ascending=False)
        if len(top) > 0:
            part = top.iloc[0] / top.sum() * 100 if agregat != "mean" else None
            texte = f"Par **{c}**, le premier est **{top.index[0]}** ({fmt(top.iloc[0])}{suffixe}"
            texte += f", soit {part:.1f} % du total)." if part is not None else ")."
            lignes.append(texte)
    manquants = df.isna().mean().mul(100)
    if (manquants > 0).any():
        pires = manquants[manquants > 0].sort_values(ascending=False).head(3)
        lignes.append("Valeurs manquantes : " + ", ".join(f"**{k}** ({v:.1f} %)" for k, v in pires.items()) + ".")
    else:
        lignes.append("Aucune valeur manquante détectée.")
    st.markdown("\n".join(f"- {l}" for l in lignes))

    st.subheader("Statistiques descriptives")
    if cols_num:
        st.dataframe(df[cols_num].describe().T.round(2))

# ---- Évolution -------------------------------------------------------------
with t_evol:
    if not col_date:
        st.info("Aucune colonne de date : sélectionnez-en une dans la barre latérale pour voir l'évolution.")
    else:
        mensuel = agg_serie(d, "_periode")
        fig = px.line(mensuel, x="_periode", y=col_montant, markers=True,
                      title=f"Évolution mensuelle : {etiquette}",
                      labels={"_periode": "Mois", col_montant: etiquette})
        st.plotly_chart(fig)

        mensuel["cumul"] = mensuel[col_montant].cumsum()
        if agregat == "sum":
            fig2 = px.area(mensuel, x="_periode", y="cumul", title="Cumul dans le temps",
                           labels={"_periode": "Mois", "cumul": etiquette})
            st.plotly_chart(fig2)

        mensuel["variation_%"] = mensuel[col_montant].pct_change() * 100
        fig3 = px.bar(mensuel.dropna(), x="_periode", y="variation_%",
                      title="Variation d'un mois à l'autre (%)",
                      labels={"_periode": "Mois", "variation_%": "Variation (%)"})
        st.plotly_chart(fig3)

        trimestre = d.assign(T=d[col_date].dt.to_period("Q").astype(str)).groupby("T")[col_montant].agg(agregat).reset_index()
        st.plotly_chart(px.bar(trimestre, x="T", y=col_montant, title="Par trimestre",
                               labels={"T": "Trimestre", col_montant: etiquette}))

# ---- Année vs précédente ---------------------------------------------------
with t_annee:
    if not col_date:
        st.info("Aucune colonne de date détectée.")
    else:
        par_am = d.groupby(["_annee", "_mois"])[col_montant].agg(agregat).reset_index()
        par_am["Mois"] = par_am["_mois"].apply(lambda m: MOIS[m - 1])
        par_am["Année"] = par_am["_annee"].astype(str)
        fig = px.line(par_am, x="Mois", y=col_montant, color="Année", markers=True,
                      category_orders={"Mois": MOIS},
                      title="Comparaison mensuelle par année", labels={col_montant: etiquette})
        st.plotly_chart(fig)

        annuel = d.groupby("_annee")[col_montant].agg(agregat).reset_index()
        annuel["Variation vs année précédente (%)"] = annuel[col_montant].pct_change() * 100
        annuel["Année"] = annuel["_annee"].astype(str)
        c1, c2 = st.columns(2)
        c1.plotly_chart(px.bar(annuel, x="Année", y=col_montant, text_auto=".3s",
                               title="Total par année", labels={col_montant: etiquette}))
        c2.plotly_chart(px.bar(annuel.dropna(), x="Année", y="Variation vs année précédente (%)",
                               text_auto=".1f", title="Croissance annuelle (%)"))

        if annee_cour is not None:
            pivot = d.groupby(["_mois", "_annee"])[col_montant].agg(agregat).unstack()
            if annee_cour in pivot.columns and annee_prec in pivot.columns:
                var = ((pivot[annee_cour] / pivot[annee_prec] - 1) * 100).dropna().reset_index()
                var.columns = ["_mois", "var"]
                var["Mois"] = var["_mois"].apply(lambda m: MOIS[m - 1])
                st.plotly_chart(
                    px.bar(var, x="Mois", y="var", category_orders={"Mois": MOIS}, text_auto=".1f",
                           title=f"Variation de chaque mois : {annee_cour} vs {annee_prec} (%)",
                           labels={"var": "Variation (%)"}))
        st.dataframe(annuel.drop(columns="_annee").round(2))

# ---- Par catégorie ---------------------------------------------------------
with t_cat:
    if not cats:
        st.info("Aucune colonne de catégorie sélectionnée.")
    for c in cats:
        st.subheader(f"Par {c}")
        top = d.groupby(c)[col_montant].agg(agregat).sort_values(ascending=False).head(10).reset_index()
        g1, g2 = st.columns(2)
        g1.plotly_chart(px.bar(top, x=col_montant, y=c, orientation="h", text_auto=".3s",
                               title=f"Top 10 : {c}", labels={col_montant: etiquette})
                        .update_yaxes(autorange="reversed"))
        if agregat != "mean":
            g2.plotly_chart(px.pie(top, names=c, values=col_montant, hole=0.45,
                                   title=f"Répartition : {c}"))
        if col_date and agregat != "mean":
            principaux = top[c].head(5).tolist()
            evo = d[d[c].isin(principaux)].groupby(["_periode", c])[col_montant].agg(agregat).reset_index()
            st.plotly_chart(px.bar(evo, x="_periode", y=col_montant, color=c,
                                   title=f"Évolution des 5 premiers ({c})",
                                   labels={"_periode": "Mois", col_montant: etiquette}))

# ---- Distribution ----------------------------------------------------------
with t_distrib:
    st.plotly_chart(px.histogram(d, x=col_montant, nbins=40, title=f"Distribution de {col_montant}"))
    if cats:
        st.plotly_chart(px.box(d, x=cats[0], y=col_montant, title=f"{col_montant} selon {cats[0]}"))
    if len(cols_num) >= 2:
        corr = d[cols_num].corr().round(2)
        st.plotly_chart(px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                                  title="Corrélations entre colonnes numériques"))

# ---- Données ---------------------------------------------------------------
with t_data:
    st.dataframe(df.head(1000))
    st.caption(f"Aperçu des 1000 premières lignes sur {fmt(len(df))}.")
    if col_date:
        export = agg_serie(d, "_periode").rename(columns={"_periode": "Mois"})
        st.download_button("⬇️ Télécharger le résumé mensuel (CSV)",
                           export.to_csv(index=False).encode("utf-8"), "resume_mensuel.csv", "text/csv")