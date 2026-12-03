"""Habillage visuel de l'application : CSS, thème Plotly, composants."""
import plotly.graph_objects as go
import plotly.io as pio
import plotly.express as px
import streamlit as st

ENCRE, TEXTE_2, FOND, CARTE, TRAIT = "#1B2A41", "#5B6B82", "#F4F6F9", "#FFFFFF", "#E2E7EE"
ACCENT, OR, ROUGE, VERT = "#0E7C7B", "#D9A441", "#B5483A", "#2E8B57"
PALETTE = [ACCENT, "#1B2A41", OR, "#6C8EBF", ROUGE, "#8A9BB0", "#4F9D8F", "#B38B59"]

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stApp {{ font-family: 'IBM Plex Sans', system-ui, sans-serif; }}
.stApp {{ background: {FOND}; }}
#MainMenu, footer {{ visibility: hidden; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 2rem; padding-bottom: 4rem; max-width: 1280px; }}

/* En-tête */
.entete {{ background: {ENCRE}; color: #fff; padding: 1.6rem 2rem; border-radius: 14px;
  margin-bottom: 1.4rem; border-left: 6px solid {OR}; }}
.entete h1 {{ color: #fff; font-size: 1.75rem; font-weight: 600; margin: 0 0 .25rem; padding: 0; letter-spacing: -.01em; }}
.entete p {{ color: #B9C4D4; margin: 0; font-size: .98rem; }}
.meta {{ display:flex; gap:.6rem; flex-wrap:wrap; margin-top:.9rem; }}
.meta span {{ background: rgba(255,255,255,.10); color:#E8EDF4; padding:.2rem .7rem;
  border-radius: 999px; font-size:.82rem; }}

/* Titres */
h2, h3 {{ color: {ENCRE}; font-weight: 600; letter-spacing: -.01em; }}
h3 {{ font-size: 1.15rem; margin-top: 1.6rem; padding-bottom: .35rem; border-bottom: 1px solid {TRAIT}; }}

/* Indicateurs */
[data-testid="stMetric"] {{ background: {CARTE}; border: 1px solid {TRAIT}; border-radius: 12px;
  padding: 1rem 1.15rem; box-shadow: 0 1px 2px rgba(27,42,65,.04); }}
[data-testid="stMetricLabel"] p {{ color: {TEXTE_2}; font-size: .85rem; font-weight: 500; }}
[data-testid="stMetricValue"] {{ color: {ENCRE}; font-weight: 600; font-variant-numeric: tabular-nums; }}

/* Onglets */
.stTabs [data-baseweb="tab-list"] {{ gap: .25rem; border-bottom: 1px solid {TRAIT}; }}
.stTabs [data-baseweb="tab"] {{ height: 44px; padding: 0 1rem; color: {TEXTE_2}; font-weight: 500;
  border-radius: 8px 8px 0 0; }}
.stTabs [aria-selected="true"] {{ color: {ACCENT}; }}
.stTabs [data-baseweb="tab-highlight"] {{ background: {ACCENT}; height: 3px; }}

/* Graphiques, tableaux, encadrés */
[data-testid="stPlotlyChart"] {{ background: {CARTE}; border: 1px solid {TRAIT}; border-radius: 12px; padding: .5rem; }}
[data-testid="stDataFrame"] {{ border: 1px solid {TRAIT}; border-radius: 10px; overflow: hidden; }}
[data-testid="stAlert"] {{ border-radius: 10px; border: 1px solid {TRAIT}; }}

/* Barre latérale */
section[data-testid="stSidebar"] {{ background: {CARTE}; border-right: 1px solid {TRAIT}; }}
section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 {{ border: none; margin-top: .5rem; }}

/* Boutons */
.stButton > button, .stDownloadButton > button {{ border-radius: 8px; font-weight: 600; padding: .55rem 1.2rem; }}
.stButton > button[kind="primary"] {{ background: {ACCENT}; border: 1px solid {ACCENT}; }}
.stButton > button[kind="primary"]:hover {{ background: #0A6362; border-color: #0A6362; }}
.stDownloadButton > button {{ border: 1px solid {ACCENT}; color: {ACCENT}; background: {CARTE}; }}
:focus-visible {{ outline: 2px solid {ACCENT} !important; outline-offset: 2px; }}

/* Rapport IA */
.rapport {{ background: {CARTE}; border: 1px solid {TRAIT}; border-radius: 12px; padding: 1.5rem 2rem; line-height: 1.65; }}
</style>
"""


def appliquer_theme():
    """À appeler juste après st.set_page_config()."""
    st.markdown(CSS, unsafe_allow_html=True)
    gabarit = go.layout.Template()
    gabarit.layout = go.Layout(
        font=dict(family="IBM Plex Sans, sans-serif", color=ENCRE, size=13),
        paper_bgcolor=CARTE, plot_bgcolor=CARTE, colorway=PALETTE,
        title=dict(font=dict(size=16, color=ENCRE), x=0.01, xanchor="left"),
        margin=dict(l=40, r=20, t=55, b=40),
        xaxis=dict(gridcolor="#EDF0F5", linecolor=TRAIT, zeroline=False, ticks="outside", tickcolor=TRAIT),
        yaxis=dict(gridcolor="#EDF0F5", linecolor=TRAIT, zeroline=False),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title_text=""),
        hoverlabel=dict(bgcolor=ENCRE, font_color="#fff", font_family="IBM Plex Sans"),
    )
    pio.templates["pro"] = gabarit
    px.defaults.template = "pro"
    px.defaults.color_discrete_sequence = PALETTE
    px.defaults.height = 400


def entete(titre: str, sous_titre: str, pastilles=()):
    meta = "".join(f"<span>{p}</span>" for p in pastilles)
    st.markdown(f'<div class="entete"><h1>{titre}</h1><p>{sous_titre}</p>'
                f'<div class="meta">{meta}</div></div>', unsafe_allow_html=True)
