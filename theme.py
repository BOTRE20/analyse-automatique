"""Thème inspiré de deepinfra.com : fond bleu nuit, barre de navigation en pilule,
cartes noires à bord clair, boutons indigo, vagues bleues décoratives.
Couleurs modifiables dans le bloc ci-dessous."""
import math
import urllib.parse

import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

FOND = "#05052E"
FOND_BAS = "#020216"
NAV = "rgba(52,52,132,.62)"        # pilule de navigation
CARTE = "rgba(2,2,18,.78)"         # cartes noires
CARTE_SOLIDE = "#090934"
TRAIT = "rgba(255,255,255,.28)"    # bords clairs des cartes
TRAIT_DOUX = "rgba(255,255,255,.12)"
TEXTE = "#FFFFFF"
TEXTE_2 = "#B4B6E6"
ACCENT = "#4F5BE0"                 # bouton « Log in »
ACCENT_CLAIR = "#8C96FF"
PILULE_FOND, PILULE_TEXTE = "#DADBF7", "#3B46D1"   # pastilles de prix
VAGUE = "#1EA7FF"
PALETTE = ["#6B78FF", "#1EA7FF", "#F5B84B", "#4ADE9B", "#FF6B8A", "#B28DFF", "#7FD6FF", "#9EA3D8"]


def _vagues_svg() -> str:
    """Lignes ondulées bleues (décor du bandeau d'accueil)."""
    chemins = []
    for i in range(36):
        pts = []
        for x in range(0, 901, 20):
            y = 30 + i * 9 + 70 * math.sin(x / 150 + i * 0.11) + 25 * math.sin(x / 55 + i * 0.2)
            pts.append(f"{x},{y:.1f}")
        op = 0.10 + 0.75 * (i / 35)
        chemins.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{VAGUE}" '
                       f'stroke-width="1.1" stroke-opacity="{op:.2f}"/>')
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 420">{"".join(chemins)}</svg>'
    return "data:image/svg+xml," + urllib.parse.quote(svg)


def _logo() -> str:
    pts = [(c, r) for r in range(4) for c in range(4)]
    cercles = "".join(f'<circle cx="{5 + c * 7}" cy="{5 + r * 7}" r="2.2" fill="none" stroke="#fff" stroke-width="1.2"/>'
                      for c, r in pts)
    return f'<svg width="30" height="30" viewBox="0 0 26 26">{cercles}</svg>'


def _css() -> str:
    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stApp, button, input, textarea {{ font-family: 'Manrope', system-ui, sans-serif !important; }}
.stApp {{ color:{TEXTE};
  background: radial-gradient(1200px 700px at 20% 8%, #0D0D5C 0%, transparent 65%),
              linear-gradient(180deg, {FOND} 0%, {FOND_BAS} 100%); background-attachment: fixed; }}
#MainMenu, footer {{ visibility:hidden; }}
header[data-testid="stHeader"] {{ background:transparent; }}
.block-container {{ padding-top:1.4rem; padding-bottom:4rem; max-width:1280px; }}

/* Barre de navigation en pilule */
.nav {{ display:flex; align-items:center; justify-content:space-between; gap:1rem; background:{NAV};
  backdrop-filter: blur(10px); border-radius:999px; padding:.85rem 1.8rem; }}
.nav .marque {{ display:flex; align-items:center; gap:.6rem; font-size:1.55rem; font-weight:700; letter-spacing:-.02em; color:#fff; }}
.nav .droite {{ display:flex; align-items:center; gap:.8rem; flex-wrap:wrap; font-weight:600; font-size:.95rem; }}
.nav .lien {{ color:#fff; padding:0 .4rem; }}
.nav .contour {{ border:1.5px solid #fff; border-radius:10px; padding:.5rem 1rem; }}
.nav .plein {{ background:{ACCENT}; border-radius:10px; padding:.55rem 1rem; }}

/* Bandeau d'accueil */
.hero {{ position:relative; padding:3.2rem 0 2.2rem; min-height:260px; overflow:hidden; }}
.hero::before {{ content:""; position:absolute; inset:0; background:url("{_vagues_svg()}") no-repeat right center / 62% auto;
  opacity:.55; pointer-events:none; -webkit-mask-image:linear-gradient(to left,#000 40%,transparent); mask-image:linear-gradient(to left,#000 40%,transparent); }}
.hero > * {{ position:relative; }}
.hero .mots {{ display:flex; flex-direction:column; gap:.05rem; font-weight:800; font-size:.95rem; letter-spacing:.16em; color:{ACCENT_CLAIR}; margin-bottom:.9rem; }}
.hero h1 {{ font-size:clamp(2.2rem,5vw,3.8rem); font-weight:800; letter-spacing:-.035em; line-height:1.04; margin:0 0 1rem; padding:0; color:#fff; }}
.hero p {{ color:#fff; font-size:1.2rem; line-height:1.55; max-width:640px; margin:0; font-weight:500; }}
.meta {{ display:flex; gap:.6rem; flex-wrap:wrap; margin-top:1.4rem; }}
.meta span {{ background:{PILULE_FOND}; color:{PILULE_TEXTE}; padding:.35rem .95rem; border-radius:999px; font-size:.88rem; font-weight:700; }}

h2, h3 {{ color:#fff; font-weight:700; letter-spacing:-.02em; }}
h3 {{ font-size:1.25rem; margin-top:1.8rem; }}

/* Cartes d'indicateurs */
[data-testid="stMetric"] {{ background:{CARTE}; border:1px solid {TRAIT}; border-radius:22px; padding:1.2rem 1.4rem; }}
[data-testid="stMetricLabel"] p {{ color:{TEXTE_2}; font-size:.88rem; font-weight:600; }}
[data-testid="stMetricValue"] {{ color:#fff; font-weight:700; font-variant-numeric:tabular-nums; }}

/* Onglets */
.stTabs [data-baseweb="tab-list"] {{ gap:.3rem; border-bottom:1px solid {TRAIT_DOUX}; }}
.stTabs [data-baseweb="tab"] {{ height:46px; padding:0 1rem; color:{TEXTE_2}; font-weight:600; }}
.stTabs [aria-selected="true"] {{ color:#fff; }}
.stTabs [data-baseweb="tab-highlight"] {{ background:{ACCENT}; height:3px; border-radius:3px; }}

/* Graphiques, tableaux, alertes */
[data-testid="stPlotlyChart"] {{ background:{CARTE}; border:1px solid {TRAIT}; border-radius:22px; padding:.7rem; }}
[data-testid="stDataFrame"] {{ border:1px solid {TRAIT}; border-radius:16px; overflow:hidden; }}
[data-testid="stAlert"] {{ background:{CARTE}; border:1px solid {TRAIT}; border-radius:16px; color:#fff; }}
[data-testid="stExpander"] {{ background:{CARTE}; border:1px solid {TRAIT}; border-radius:16px; }}

/* Barre latérale */
section[data-testid="stSidebar"] {{ background:{CARTE_SOLIDE}; border-right:1px solid {TRAIT_DOUX}; }}

/* Champs */
[data-baseweb="input"], [data-baseweb="select"] > div, [data-baseweb="textarea"], textarea {{
  background:{FOND_BAS} !important; border-color:{TRAIT_DOUX} !important; border-radius:12px !important; }}
[data-testid="stFileUploaderDropzone"] {{ background:{CARTE}; border:1.5px dashed {TRAIT}; border-radius:22px; }}

/* Boutons : principal = indigo ; secondaire = contour blanc */
.stButton > button, .stDownloadButton > button {{ border-radius:10px; font-weight:700; padding:.6rem 1.4rem;
  background:transparent; color:#fff; border:1.5px solid #fff; }}
.stButton > button:hover, .stDownloadButton > button:hover {{ background:rgba(255,255,255,.1); border-color:#fff; color:#fff; }}
.stButton > button[kind="primary"] {{ background:{ACCENT}; border:1.5px solid {ACCENT}; }}
.stButton > button[kind="primary"]:hover {{ background:#6470F0; border-color:#6470F0; }}
:focus-visible {{ outline:2px solid {ACCENT_CLAIR} !important; outline-offset:2px; }}

.rapport {{ background:{CARTE}; border:1px solid {TRAIT}; border-radius:22px; padding:1.6rem 2rem; line-height:1.7; }}

/* Taille des écritures (augmentée) */
html {{ font-size: 18px; }}
.stApp, .stMarkdown p, .stMarkdown li, label, [data-testid="stWidgetLabel"] p, [data-baseweb="select"] *,
input, textarea, .stTextInput input, .stTextArea textarea {{ font-size: 1.05rem !important; line-height: 1.6; }}
[data-testid="stCaptionContainer"], .stCaption, small {{ font-size: .95rem !important; }}
h1 {{ font-size: 2.4rem !important; }}
h2 {{ font-size: 1.9rem !important; }}
h3 {{ font-size: 1.5rem !important; }}
[data-testid="stMetricLabel"] p {{ font-size: 1.05rem !important; }}
[data-testid="stMetricValue"] {{ font-size: 2.2rem !important; }}
[data-testid="stMetricDelta"] {{ font-size: 1rem !important; }}
.stTabs [data-baseweb="tab"] {{ font-size: 1.05rem !important; height: 52px; }}
.stButton > button, .stDownloadButton > button {{ font-size: 1.05rem !important; }}
[data-testid="stDataFrame"] {{ font-size: 1rem; }}
.nav .marque {{ font-size: 1.8rem; }}
.nav .droite {{ font-size: 1.05rem; }}
.hero p {{ font-size: 1.35rem; }}
.meta span {{ font-size: 1rem; }}
.hero .mots {{ font-size: 1.05rem; }}
</style>
"""


def appliquer_theme():
    """À appeler juste après st.set_page_config()."""
    st.markdown(_css(), unsafe_allow_html=True)
    grille = "rgba(255,255,255,.08)"
    gabarit = go.layout.Template()
    gabarit.layout = go.Layout(
        font=dict(family="Manrope, sans-serif", color=TEXTE, size=15),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", colorway=PALETTE,
        title=dict(font=dict(size=19, color="#fff"), x=0.01, xanchor="left"),
        margin=dict(l=40, r=20, t=55, b=40),
        xaxis=dict(gridcolor=grille, linecolor=grille, zeroline=False, tickfont=dict(color=TEXTE_2, size=14)),
        yaxis=dict(gridcolor=grille, linecolor=grille, zeroline=False, tickfont=dict(color=TEXTE_2, size=14)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title_text="", font=dict(color=TEXTE, size=14)),
        hoverlabel=dict(bgcolor=CARTE_SOLIDE, font_color="#fff", font_family="Manrope", bordercolor=ACCENT),
    )
    pio.templates["deepinfra"] = gabarit
    px.defaults.template = "deepinfra"
    px.defaults.color_discrete_sequence = PALETTE
    px.defaults.height = 400


def navbar(nom="Analyse de données", liens=("Résumé", "Évolution", "Catégories", "Rapport IA"), action="Données"):
    """Barre en pilule (décorative). liens = textes affichés, action = bouton bleu à droite."""
    l = "".join(f'<span class="lien">{x}</span>' for x in liens)
    st.markdown(f'<div class="nav"><div class="marque">{_logo()}{nom}</div>'
                f'<div class="droite">{l}<span class="plein">{action}</span></div></div>', unsafe_allow_html=True)


def entete(titre: str, sous_titre: str, pastilles=(), mots=("RAPIDE", "SIMPLE", "FIABLE")):
    m = "".join(f"<span>{x}</span>" for x in mots)
    p = "".join(f"<span>{x}</span>" for x in pastilles)
    st.markdown(f'<div class="hero"><div class="mots">{m}</div><h1>{titre}</h1><p>{sous_titre}</p>'
                f'<div class="meta">{p}</div></div>', unsafe_allow_html=True)