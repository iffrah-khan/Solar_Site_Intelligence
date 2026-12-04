"""Visual identity for the Solar Site Intelligence dashboard."""

from __future__ import annotations

from pathlib import Path

NAVY = "#06283A"
TEAL = "#11485F"
GOLD = "#F5A823"
ORANGE = "#FF7A3D"
GREEN = "#75B77A"
AMBER = "#F5D066"
CREAM = "#F5F0E6"
MIST = "#91AF92"
MIDNIGHT = NAVY
PEARL = CREAM
LIME = GOLD
FOREST = GREEN
SAGE = AMBER
SAND = MIST
INK = CREAM
TEXT = CREAM
MUTED = MIST
PAPER = TEAL
# Names still used by the chart code.
FJORD = NAVY
LIMESTONE = TEAL
TERRACOTTA = AMBER
OLIVE = GREEN
OCHRE = GOLD
EARTH = GOLD

HIGH_RGB = [245, 168, 35, 220]
MEDIUM_RGB = [117, 183, 122, 215]
LOW_RGB = [245, 208, 102, 200]

_ASSET = Path(__file__).resolve().parent / "assets" / "cover_mark.svg"

CSS = """
<style>
html, body, [data-testid="stAppViewContainer"] {
  background-color: #06283A;
  color: #F5F0E6;
}
[data-testid="stMain"] [data-testid="stMarkdownContainer"] p,
[data-testid="stMain"] li,
[data-testid="stMain"] label {
  color: #F5F0E6;
}
section[data-testid="stSidebar"] {
  background-color: #041E2C;
  border-right: 1px solid rgba(245, 168, 35, 0.28);
}
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
  color: #F5F0E6 !important;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] label {
  padding: 0.32rem 0.55rem;
  border-radius: 8px;
}
section[data-testid="stSidebar"] label:has(input:checked),
section[data-testid="stSidebar"] label:has(input:checked) span,
section[data-testid="stSidebar"] label:has(input:checked) p {
  box-shadow: inset 3px 0 0 #F5A823;
  background: rgba(245, 168, 35, 0.16);
  color: #F5A823 !important;
}
section[data-testid="stSidebar"] .stButton > button {
  width: 100%;
  background: transparent;
  color: #F5F0E6;
  border: 1px solid rgba(245, 168, 35, 0.65);
  border-radius: 999px;
}
section[data-testid="stSidebar"] .stButton > button:hover,
section[data-testid="stSidebar"] .stButton > button:hover span,
section[data-testid="stSidebar"] .stButton > button:hover p {
  background: #F5A823;
  border-color: #F5A823;
  color: #06283A !important;
}
[data-testid="stMain"] .block-container { padding-top: 1.25rem; }
[data-testid="stMain"] h1,
[data-testid="stMain"] h2,
[data-testid="stMain"] h3 {
  color: #F5F0E6;
}
[data-testid="stMain"] h3 {
  font-size: 1.28rem;
  font-weight: 640;
  letter-spacing: -0.015em;
  margin-top: 1.15rem;
}
[data-testid="stMain"] [data-testid="stMarkdownContainer"] > p > strong:only-child {
  display: inline-block;
  margin-top: 0.85rem;
  padding-bottom: 0.18rem;
  border-bottom: 1px solid rgba(245, 168, 35, 0.55);
  color: #F5A823;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  font-size: 0.78rem;
  font-weight: 650;
}
[data-testid="stCaptionContainer"] { color: #91AF92; }
[data-testid="stExpander"] details {
  background: #11485F;
  border: 1px solid rgba(245, 168, 35, 0.28);
  border-radius: 12px;
}
[data-testid="stDataFrame"] {
  border: 1px solid rgba(245, 168, 35, 0.28);
  border-radius: 12px;
}
div[data-testid="stMetric"] {
  background: #11485F;
  border: 1px solid rgba(245, 168, 35, 0.28);
  border-radius: 12px;
  padding: 10px 14px 6px 14px;
  transition: transform 0.18s ease, border-color 0.18s ease;
}
div[data-testid="stMetric"]:hover {
  transform: translateY(-2px);
  border-color: #F5A823;
}
div[data-testid="stMetric"] [data-testid="stMetricValue"] {
  color: #F5A823;
  font-size: 1.65rem;
  font-weight: 680;
}
div[data-testid="stMetric"] label,
div[data-testid="stMetric"] [data-testid="stMetricLabel"] { color: #91AF92; }
[data-testid="stMain"] .stButton > button {
  background-color: #F5A823;
  color: #06283A !important;
  border: none;
  border-radius: 999px;
  font-weight: 680;
  transition: background-color 0.18s ease, color 0.18s ease;
}
[data-testid="stMain"] .stButton > button p,
[data-testid="stMain"] .stButton > button span { color: #06283A !important; }
[data-testid="stMain"] .stButton > button:hover {
  background-color: #FF7A3D;
  color: #06283A !important;
}
[data-testid="stMain"] .stButton > button:focus-visible {
  outline: 2px solid #F5D066;
  outline-offset: 2px;
}
[data-testid="stColumn"] .stButton > button,
[data-testid="stColumn"] .stButton > button p,
[data-testid="stColumn"] .stButton > button span {
  width: 100%;
  background: transparent;
  color: #F5F0E6 !important;
  border: 1px solid rgba(245, 168, 35, 0.55);
  border-radius: 999px;
  font-size: 0.86rem;
  font-weight: 600;
  min-height: 2.1rem;
}
[data-testid="stColumn"] .stButton > button:hover,
[data-testid="stColumn"] .stButton > button:hover p,
[data-testid="stColumn"] .stButton > button:hover span {
  background: #F5A823;
  color: #06283A !important;
  border-color: #F5A823;
}
.ssi-hero {
  background: #11485F;
  color: #F5F0E6;
  padding: 1.45rem 1.6rem 1.25rem 1.6rem;
  margin: 0 0 1rem 0;
  border: 1px solid rgba(245, 168, 35, 0.28);
  border-radius: 16px;
  border-bottom: 3px solid #F5A823;
}
.ssi-kicker {
  color: #F5A823 !important;
  letter-spacing: 0.16em;
  font-size: 0.74rem;
  text-transform: uppercase;
  margin: 0 0 0.35rem 0;
}
.ssi-hero h1 {
  color: #F5F0E6;
  font-size: 2.15rem;
  font-weight: 650;
  line-height: 1.12;
  margin: 0 0 0.4rem 0;
}
.ssi-hero p { color: #91AF92 !important; font-size: 1.02rem; max-width: 46rem; margin: 0; }
.ssi-legend span { display: inline-block; margin-right: 0.95rem; color: #F5F0E6; font-size: 0.9rem; }
.ssi-swatch { display: inline-block; width: 0.75rem; height: 0.75rem; margin-right: 0.35rem; vertical-align: -1px; border-radius: 2px; }
.ssi-stage {
  background: #11485F;
  border: 1px solid rgba(245, 168, 35, 0.28);
  border-top: 3px solid #F5A823;
  border-radius: 12px;
  padding: 0.75rem 0.8rem 0.35rem 0.8rem;
  min-height: 9.5rem;
  transition: transform 0.18s ease, border-color 0.18s ease;
}
.ssi-stage:hover {
  transform: translateY(-2px);
  border-color: #F5A823;
}
.ssi-stage-no { color: #F5A823; letter-spacing: 0.14em; font-size: 0.72rem; margin: 0; }
.ssi-stage h3 { color: #F5F0E6; font-size: 1.05rem; margin: 0.15rem 0 0.35rem 0; }
.ssi-stage p { color: #91AF92 !important; font-size: 0.86rem; margin: 0 0 0.28rem 0; }
[data-testid="stVegaLiteChart"],
[data-testid="stArrowVegaLiteChart"],
[data-testid="stImage"] {
  background: #11485F;
  border: 1px solid rgba(245, 168, 35, 0.22);
  border-radius: 12px;
  transition: border-color 0.18s ease;
}
[data-testid="stVegaLiteChart"]:hover,
[data-testid="stArrowVegaLiteChart"]:hover,
[data-testid="stImage"]:hover {
  border-color: rgba(245, 168, 35, 0.7);
}
@media (prefers-reduced-motion: reduce) {
  div[data-testid="stMetric"], .ssi-stage, [data-testid="stMain"] .stButton > button,
  [data-testid="stVegaLiteChart"], [data-testid="stArrowVegaLiteChart"], [data-testid="stImage"] {
    transition: none;
  }
  div[data-testid="stMetric"]:hover, .ssi-stage:hover { transform: none; }
}
[data-baseweb="tag"] {
  background-color: #F5A823 !important;
  border-radius: 999px !important;
}
[data-baseweb="tag"] span { color: #06283A !important; }
</style>
"""

COVER_CSS = """
<style>
section[data-testid="stSidebar"],
[data-testid="stSidebarCollapsedControl"],
header[data-testid="stHeader"],
[data-testid="stFooter"],
[data-testid="stBottom"],
footer { display: none !important; }
html, body,
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
[data-testid="stMain"] .block-container,
[data-testid="stVerticalBlock"] {
  background: #06283A !important;
  color: #F5F0E6;
}
[data-testid="stAppViewContainer"] > .main,
section[data-testid="stMain"] { margin-left: 0 !important; }
[data-testid="stMain"] .block-container {
  max-width: 100% !important;
  padding: 0 !important;
}
[data-testid="stMain"] [data-testid="stVerticalBlock"] {
  position: relative;
  gap: 0 !important;
  min-height: 100vh;
}
.st-key-cover-overview,
.st-key-cover-method,
.st-key-cover-map,
.st-key-enter-platform,
.st-key-cover-learn {
  position: absolute !important;
  z-index: 7;
  width: max-content !important;
  margin: 0 !important;
}
.st-key-cover-overview { top: 1.15rem; left: 34vw; }
.st-key-cover-method { top: 1.15rem; left: 44vw; }
.st-key-cover-map { top: 0.95rem; right: 3vw; }
.st-key-enter-platform { left: 7.7vw; bottom: 7.15rem; }
.st-key-cover-learn { left: 23.5vw; bottom: 7.15rem; }
[data-testid="stMain"] .stButton { width: max-content; }
[data-testid="stMain"] .stButton > button {
  width: auto !important;
  white-space: nowrap !important;
  background: #F5A823 !important;
  color: #06283A !important;
  border: none !important;
  border-radius: 999px !important;
  min-height: 3rem;
  padding: 0.45rem 1.45rem !important;
  font-family: Bahnschrift, "Segoe UI", "Avenir Next", sans-serif;
  font-size: 0.98rem !important;
  font-weight: 700;
  letter-spacing: 0.01em;
  text-transform: none;
}
[data-testid="stMain"] .stButton > button p,
[data-testid="stMain"] .stButton > button span { color: #06283A !important; }
[data-testid="stMain"] .stButton > button:hover {
  background: #FF7A3D !important;
  color: #06283A !important;
  border: none !important;
}
[data-testid="stMain"] .st-key-cover-overview button,
[data-testid="stMain"] .st-key-cover-method button,
[data-testid="stMain"] .st-key-cover-learn button {
  background: transparent !important;
  border: none !important;
  border-radius: 0 !important;
  min-height: 0 !important;
  padding: 0.4rem 0.15rem 0.45rem !important;
  box-shadow: none !important;
}
[data-testid="stMain"] .st-key-cover-overview button,
[data-testid="stMain"] .st-key-cover-overview button p,
[data-testid="stMain"] .st-key-cover-method button,
[data-testid="stMain"] .st-key-cover-method button p,
[data-testid="stMain"] .st-key-cover-learn button,
[data-testid="stMain"] .st-key-cover-learn button p {
  color: #F5F0E6 !important;
  font-size: 1.02rem !important;
  font-weight: 560 !important;
}
[data-testid="stMain"] .st-key-cover-overview button { box-shadow: inset 0 -2px 0 #F5A823 !important; }
[data-testid="stMain"] .st-key-cover-map button {
  background: transparent !important;
  border: 1.5px solid #F5A823 !important;
  min-height: 2.65rem !important;
  padding: 0.3rem 1.2rem !important;
}
[data-testid="stMain"] .st-key-cover-map button,
[data-testid="stMain"] .st-key-cover-map button p,
[data-testid="stMain"] .st-key-cover-map button span { color: #F5A823 !important; }
[data-testid="stMain"] .st-key-cover-map button:hover { background: #F5A823 !important; }
[data-testid="stMain"] .st-key-cover-map button:hover,
[data-testid="stMain"] .st-key-cover-map button:hover p { color: #06283A !important; }
[data-testid="stMain"] .stButton > button:focus-visible {
  outline: 2px solid #F5D066;
  outline-offset: 3px;
}
.ssi-cinema {
  position: relative;
  min-height: 100vh;
  overflow: hidden;
  background: #06283A;
}
.ssi-cinema-nav {
  position: absolute;
  top: 1.35rem;
  left: 3.2vw;
  right: 3vw;
  z-index: 4;
  display: flex;
  align-items: center;
  color: #F5F0E6;
  font-family: Bahnschrift, "Segoe UI", sans-serif;
}
.ssi-brand {
  display: flex;
  align-items: center;
  gap: 0.7rem;
  font-size: 1.02rem;
  line-height: 1.15;
}
.ssi-brand b { color: #F5A823; font-weight: 680; }
.ssi-about {
  position: absolute;
  left: 54vw;
  top: 0.35rem;
  color: #F5F0E6;
  text-decoration: none;
  font-size: 1.02rem;
}
.ssi-cinema-art { position: absolute; inset: 0; z-index: 0; }
.ssi-cinema-art img,
.ssi-cinema-art svg { width: 100%; height: 100%; object-fit: cover; object-position: right center; display: block; }
.ssi-cinema-scrim {
  position: absolute;
  inset: 0;
  z-index: 1;
  background:
    linear-gradient(180deg, rgba(4,16,28,0.45) 0%, rgba(4,16,28,0) 18%, rgba(4,16,28,0) 72%, rgba(4,16,28,0.78) 100%),
    linear-gradient(90deg, rgba(4,16,28,0.9) 0%, rgba(4,16,28,0.72) 30%, rgba(4,16,28,0.22) 52%, rgba(4,16,28,0) 68%);
}
.ssi-cinema-copy {
  position: relative;
  z-index: 2;
  max-width: 46rem;
  padding: 8.2rem 0 0 6.2vw;
}
.ssi-badge {
  display: inline-flex;
  align-items: center;
  gap: 0.45rem;
  margin: 0 0 1.35rem 0 !important;
  padding: 0.38rem 0.8rem;
  border: 1px solid rgba(245, 240, 230, 0.28);
  border-radius: 999px;
  color: #F5F0E6 !important;
  font-family: Bahnschrift, "Segoe UI", sans-serif !important;
  font-size: 0.82rem !important;
  letter-spacing: 0.02em;
}
.ssi-title-mark {
  position: relative;
  padding-left: 1.15rem;
}
.ssi-title-mark::before {
  content: "";
  position: absolute;
  left: 0;
  top: 0.2rem;
  bottom: 0.2rem;
  width: 4px;
  border-radius: 2px;
  background: #F5A823;
}
[data-testid="stMarkdownContainer"] p.ssi-cinema-title {
  margin: 0 !important;
  color: #F5F0E6 !important;
  font-family: Bahnschrift, "Segoe UI", "Avenir Next", sans-serif !important;
  font-size: clamp(3.3rem, 5vw, 5.15rem) !important;
  font-weight: 650 !important;
  line-height: 0.9 !important;
  letter-spacing: -0.03em !important;
}
.ssi-cinema-title,
.ssi-cinema-title span { white-space: nowrap; }
.ssi-cinema-title span { display: block; color: #F5A823; }
[data-testid="stMarkdownContainer"] .ssi-cinema h1 {
  margin: 1.15rem 0 0.75rem 0 !important;
  max-width: 16em;
  color: #F5F0E6 !important;
  font-family: "Palatino Linotype", Palatino, Georgia, serif !important;
  font-size: clamp(1.7rem, 2.35vw, 2.45rem) !important;
  font-weight: 500 !important;
  font-style: italic;
  line-height: 1.05 !important;
  letter-spacing: -0.02em;
}
[data-testid="stMarkdownContainer"] .ssi-cinema h1 a { display: none !important; }
[data-testid="stMarkdownContainer"] .ssi-cinema .sub {
  margin: 0 0 0.55rem 0 !important;
  max-width: 34rem;
  color: #F5F0E6 !important;
  font-family: "Segoe UI", Bahnschrift, sans-serif !important;
  font-size: 1.05rem !important;
  line-height: 1.45 !important;
}
[data-testid="stMarkdownContainer"] .ssi-cinema .problem {
  margin: 0 !important;
  max-width: 36rem;
  color: rgba(245, 240, 230, 0.86) !important;
  font-family: "Segoe UI", sans-serif !important;
  font-size: 0.98rem !important;
  line-height: 1.55 !important;
}
.ssi-cinema-foot {
  position: absolute;
  left: 0;
  right: 0;
  bottom: 0;
  z-index: 3;
  display: flex;
  align-items: center;
  gap: 0;
  padding: 0.85rem 3vw 0.95rem;
  border-top: 1px solid rgba(245, 240, 230, 0.14);
  background: rgba(4, 16, 28, 0.78);
  color: #F5F0E6;
  font-family: Bahnschrift, "Segoe UI", sans-serif;
}
.ssi-foot-item {
  display: flex;
  align-items: center;
  gap: 0.7rem;
  min-width: 11rem;
  padding: 0.35rem 1.3rem 0.35rem 0;
  margin-right: 1.1rem;
  border-right: 1px solid rgba(245, 240, 230, 0.16);
  font-size: 0.84rem;
  line-height: 1.2;
}
.ssi-foot-credit {
  margin-left: auto;
  display: flex;
  align-items: center;
  gap: 0.55rem;
  font-size: 0.84rem;
  color: #F5F0E6;
}
.ssi-foot-credit span { color: #91AF92; }
@keyframes ssi-rise {
  from { opacity: 0; transform: translateY(18px); }
  to { opacity: 1; transform: none; }
}
.rise-a { animation: ssi-rise 0.85s ease both; }
.rise-b { animation: ssi-rise 0.85s ease 0.12s both; }
.rise-c { animation: ssi-rise 0.9s ease 0.24s both; }
@media (prefers-reduced-motion: reduce) {
  .rise-a, .rise-b, .rise-c { animation: none; }
}
@media (max-width: 1100px) {
  .ssi-cinema-scrim {
    background: linear-gradient(180deg, rgba(4,16,28,0.88) 0%, rgba(4,16,28,0.72) 42%, rgba(4,16,28,0.45) 100%);
  }
  [data-testid="stMarkdownContainer"] p.ssi-cinema-title { font-size: clamp(2.4rem, 12vw, 3.6rem) !important; }
  .ssi-cinema-title, .ssi-cinema-title span { white-space: normal; }
  .ssi-cinema-foot { flex-wrap: wrap; gap: 0.6rem; }
  .ssi-foot-item { border-right: none; margin-right: 0; }
  .ssi-foot-credit { margin-left: 0; }
  .st-key-cover-overview { left: 3.2vw; top: 4.6rem; }
  .st-key-cover-method { left: 28vw; top: 4.6rem; }
  .ssi-about { left: 3.2vw; top: 7.4rem; }
  .st-key-cover-learn { left: 3.2vw; bottom: 11rem; }
}
</style>
"""


def inject(cover: bool = False) -> None:
    import streamlit as st

    st.markdown(CSS, unsafe_allow_html=True)
    if cover:
        st.markdown(COVER_CSS, unsafe_allow_html=True)


def hero(kicker: str, title: str, lede: str) -> None:
    import streamlit as st

    st.markdown(
        (
            '<div class="ssi-hero">'
            f'<p class="ssi-kicker">{kicker}</p>'
            f"<h1>{title}</h1>"
            f"<p>{lede}</p>"
            "</div>"
        ),
        unsafe_allow_html=True,
    )


def legend(items: list[tuple[str, str]]) -> None:
    import streamlit as st

    chips = "".join(
        f'<span><i class="ssi-swatch" style="background:{color}"></i>{label}</span>'
        for label, color in items
    )
    st.markdown(f'<div class="ssi-legend">{chips}</div>', unsafe_allow_html=True)


def style_axes(figure, axis) -> None:
    figure.patch.set_facecolor(PAPER)
    axis.set_facecolor(PAPER)
    axis.tick_params(colors=INK)
    axis.xaxis.label.set_color(MUTED)
    axis.yaxis.label.set_color(MUTED)
    axis.title.set_color(INK)
    for spine in axis.spines.values():
        spine.set_color(SAND)
    legend_box = axis.get_legend()
    if legend_box is not None:
        for text in legend_box.get_texts():
            text.set_color(INK)
        legend_box.get_frame().set_facecolor(PAPER)
        legend_box.get_frame().set_edgecolor(SAND)


def _cover_art() -> str:
    import base64

    scene = _ASSET.parent / "cover_scene.jpg"
    if scene.is_file():
        encoded = base64.b64encode(scene.read_bytes()).decode("ascii")
        return (
            '<img class="ssi-scene" alt="Decorative cover art: a glowing map of Pakistan, a sun, '
            'and solar panels. Not a satellite image, not a data map, and not a project measurement." '
            f'src="data:image/jpeg;base64,{encoded}"/>'
        )
    return _cover_svg()


def _cover_svg() -> str:
    if _ASSET.is_file():
        return _ASSET.read_text(encoding="utf-8")
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 900" role="img" '
        'aria-label="Decorative sun and terrain. Not a data map.">'
        '<rect width="1280" height="900" fill="#06283A"/>'
        '<circle cx="1010" cy="210" r="58" fill="#FF7A3D"/>'
        '<path d="M0 760 C300 680 700 820 1280 700 V900 H0 Z" fill="#11485F"/>'
        "</svg>"
    )


def _disc_icon() -> str:
    return (
        '<svg width="26" height="26" viewBox="0 0 26 26" aria-hidden="true">'
        '<g fill="none" stroke="#F5A823" stroke-width="1.5">'
        '<ellipse cx="13" cy="7.5" rx="7" ry="2.6"/>'
        '<path d="M6 7.5 V17.2 C6 18.7 9.1 19.8 13 19.8 S20 18.7 20 17.2 V7.5"/>'
        '<path d="M6 12.3 C6 13.8 9.1 14.9 13 14.9 S20 13.8 20 12.3"/>'
        "</g></svg>"
    )


def _layers_icon() -> str:
    return (
        '<svg width="26" height="26" viewBox="0 0 26 26" aria-hidden="true">'
        '<g fill="none" stroke="#F5A823" stroke-width="1.5">'
        '<path d="M5 9.5 13 5.5 21 9.5 13 13.5 Z"/>'
        '<path d="M5 13.2 13 17.2 21 13.2"/>'
        '<path d="M5 16.8 13 20.8 21 16.8"/>'
        "</g></svg>"
    )


def _chart_icon() -> str:
    return (
        '<svg width="26" height="26" viewBox="0 0 26 26" aria-hidden="true">'
        '<g fill="none" stroke="#F5A823" stroke-width="1.5" stroke-linecap="round">'
        '<path d="M5 20.5 H21"/>'
        '<path d="M7.5 20.5 V14"/>'
        '<path d="M12.5 20.5 V8.5"/>'
        '<path d="M17.5 20.5 V11.5"/>'
        "</g></svg>"
    )


def _enter(page: str | None = None) -> None:
    import streamlit as st

    if page:
        st.session_state["goto"] = page
    st.session_state["entered"] = True
    st.rerun()


def render_cover() -> None:
    import streamlit as st

    sun = (
        '<svg class="ssi-sun" width="34" height="34" viewBox="0 0 34 34" aria-hidden="true">'
        '<circle cx="17" cy="17" r="7" fill="#F5A823"/>'
        '<g stroke="#F5A823" stroke-width="1.6" stroke-linecap="round">'
        '<path d="M17 2.5 V6.5 M17 27.5 V31.5 M2.5 17 H6.5 M27.5 17 H31.5"/>'
        '<path d="M6.4 6.4 L9.2 9.2 M24.8 24.8 L27.6 27.6 M27.6 6.4 L24.8 9.2 M9.2 24.8 L6.4 27.6"/>'
        "</g></svg>"
    )
    pin = (
        '<svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true">'
        '<path fill="#F5A823" d="M8 1.2a4.2 4.2 0 0 0-4.2 4.2c0 3.2 4.2 8.4 4.2 8.4s4.2-5.2 4.2-8.4A4.2 4.2 0 0 0 8 1.2zm0 5.6a1.4 1.4 0 1 1 0-2.8 1.4 1.4 0 0 1 0 2.8z"/>'
        "</svg>"
    )
    st.markdown(
        f"""
<div class="ssi-cinema">
  <div class="ssi-cinema-art">{_cover_art()}</div>
  <div class="ssi-cinema-scrim"></div>
  <div class="ssi-cinema-nav">
    <div class="ssi-brand">{sun}<span>Solar Site<br><b>Intelligence</b></span></div>
    <a class="ssi-about" href="#ssi-cover-foot">About</a>
  </div>
  <div class="ssi-cinema-copy">
    <p class="ssi-badge">{pin} Geospatial solar analysis · Pakistan</p>
    <div class="ssi-title-mark">
      <p class="ssi-cinema-title rise-a">SOLAR SITE<br><span>INTELLIGENCE</span></p>
    </div>
    <h1 class="rise-b">Mapping Pakistan's Solar Potential</h1>
    <p class="sub rise-c">An intelligent geospatial approach to preliminary solar site screening.</p>
    <p class="problem rise-c">Promising sites depend on solar resource, terrain, land cover and access together. This project screens Pakistan by joining those public datasets with explainable multi-criteria evaluation and machine-learning analysis.</p>
  </div>
  <div class="ssi-cinema-foot" id="ssi-cover-foot">
    <div class="ssi-foot-item">{_disc_icon()}<span>Solar resource<br>analysis</span></div>
    <div class="ssi-foot-item">{_layers_icon()}<span>Multi-layer<br>GIS data</span></div>
    <div class="ssi-foot-item">{_chart_icon()}<span>Site<br>evaluation</span></div>
    <div class="ssi-foot-credit">{pin}<span>Developed by Ifrah Khan and Ayesha Muqadas</span><span>|</span><span>FAST NUCES Karachi · Fall 2026</span></div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )
    if st.button("Overview", key="cover-overview"):
        _enter("Overview")
    if st.button("Methodology", key="cover-method"):
        _enter("Methodology")
    if st.button("Explore Map →", key="cover-map"):
        _enter("Overview")
    if st.button("Explore the Platform →", key="enter-platform"):
        _enter()
    if st.button("▶  Learn More", key="cover-learn"):
        _enter("Methodology")
