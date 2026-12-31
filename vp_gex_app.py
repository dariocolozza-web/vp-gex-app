"""
VP + GEX Analyzer - Resonance QuantLab
App Streamlit: l'utente sceglie uno strumento (future ES, future NQ, un ETF o
un'azione) e ottiene Volume Profile + livelli GEX calcolati al volo.
Il calcolo e' in vp_gex_core.py (stessa cartella).
La chiave Massive si legge da st.secrets["MASSIVE_API_KEY"] (o dalla variabile
d'ambiente MASSIVE_API_KEY): non va mai scritta nel codice.
"""

import os
from io import BytesIO

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

import vp_gex_core as core

st.set_page_config(page_title="VP + GEX Analyzer", layout="wide")


# ============================================================
# CHIAVE API E CACHE
# ============================================================

def _api_key():
    try:
        key = st.secrets.get("MASSIVE_API_KEY", "")
    except Exception:
        key = ""
    return key or os.environ.get("MASSIVE_API_KEY", "")


core.set_api_key(_api_key())

# Cache sulle funzioni di download del core (una sola volta per processo):
# lo storico cambia lentamente, prezzi live e catene opzioni in pochi minuti.
if not getattr(core, "_st_cached", False):
    core.load_daily = st.cache_data(ttl=900, show_spinner=False)(core.load_daily)
    core.load_hourly = st.cache_data(ttl=900, show_spinner=False)(core.load_hourly)
    core.load_intraday = st.cache_data(ttl=60, show_spinner=False)(core.load_intraday)
    core.load_live_yf = st.cache_data(ttl=60, show_spinner=False)(core.load_live_yf)
    core.massive_index_live = st.cache_data(ttl=60, show_spinner=False)(core.massive_index_live)
    core.fetch_chain = st.cache_data(ttl=300, show_spinner=False)(core.fetch_chain)
    core._st_cached = True


# ============================================================
# INPUT
# ============================================================

KINDS = {
    "Future ES (GEX SPX)": "ES",
    "Future NQ (GEX NDX)": "NQ",
    "ETF": "ETF",
    "Stock": "STOCK",
}

st.title("📊 Volume Profile + GEX Analyzer")
st.caption("Resonance QuantLab — Volume Profile and dealer gamma exposure levels "
           "for ES/NQ futures, ETFs and stocks")

c1, c2, c3, c5, c4 = st.columns([2.2, 1.5, 2.2, 1.4, 1])
with c1:
    kind_label = st.selectbox("Instrument", list(KINDS.keys()))
kind = KINDS[kind_label]
with c2:
    needs_ticker = kind in ("ETF", "STOCK")
    ticker = st.text_input(
        "Ticker", value="GLD" if kind == "ETF" else ("NVDA" if kind == "STOCK" else ""),
        disabled=not needs_ticker, key=f"ticker_{kind}",
        placeholder="e.g. GLD, SPY" if kind == "ETF" else "e.g. NVDA, AAPL",
        help="Yahoo Finance ticker; it must have US-listed options.",
    )

# Sedute del profilo: slider e casella numerica sincronizzati (il valore si puo' anche scrivere)
for _k in ("vp_days_sl", "vp_days_num"):
    st.session_state.setdefault(_k, core.VP_DAYS)


def _vp_from_slider():
    st.session_state["vp_days_num"] = st.session_state["vp_days_sl"]


def _vp_from_number():
    st.session_state["vp_days_sl"] = st.session_state["vp_days_num"]


with c3:
    s3a, s3b = st.columns([3, 1.2])
    with s3a:
        st.slider("Volume profile sessions", core.VP_MIN_DAYS, core.VP_MAX_DAYS, step=1,
                  key="vp_days_sl", on_change=_vp_from_slider,
                  help="Number of sessions used to build the Volume Profile. In Auto mode: "
                       "5-minute bars up to 20 sessions, 15-minute bars up to 40, hourly bars "
                       "up to about 500 sessions (Yahoo Finance limits: 60 days for 5m/15m, "
                       "730 days for 1h), daily bars beyond that.")
    with s3b:
        st.number_input("Sessions", core.VP_MIN_DAYS, core.VP_MAX_DAYS, step=1, key="vp_days_num",
                        on_change=_vp_from_number,
                        help=f"Type the number of sessions ({core.VP_MIN_DAYS}-{core.VP_MAX_DAYS}); "
                             "the slider follows.")
vp_days = int(st.session_state["vp_days_sl"])

# Giorni di scadenze: finche' l'utente non li cambia vale il default dello strumento;
# dal primo cambio in poi il valore scelto resta anche passando a un altro strumento.
if not st.session_state.get("exp_days_touched") and st.session_state.get("exp_days_kind") != kind:
    st.session_state["exp_days_num"] = core.make_instrument(kind, "X")["exp_days_long"]
    st.session_state["exp_days_kind"] = kind


def _exp_days_changed():
    st.session_state["exp_days_touched"] = True


with c5:
    exp_days_long = st.number_input(
        "Expiries within (days)", 1, core.MAX_EXP_DAYS, step=1, key="exp_days_num",
        on_change=_exp_days_changed,
        help="Second chart: sums all expiries within this number of calendar days "
             f"(max {core.MAX_EXP_DAYS}), weighted 1/√(DTE+1). "
             "More days = more data to download and a slower analysis. "
             "Once changed, your value is kept when you switch instrument.")
with c4:
    st.write("")
    st.write("")
    run = st.button("Analyze", type="primary", width="stretch")

LAYOUTS = {
    "Price panel + profile": "panel",
    "Overlay (price, profile and GEX together)": "overlay",
    "Profile + GEX only": "profile",
}
layout_label = st.radio("Chart layout", list(LAYOUTS.keys()), horizontal=True,
                        help="Price panel: price on the left, same price scale as the profile. "
                             "Overlay: price, volume profile (from the left) and net GEX (centered) "
                             "in one plot.")

defaults = core.make_instrument(kind, ticker or "X")
with st.expander("Advanced settings (windows)"):
    a1, a2, a3 = st.columns(3)
    with a1:
        strike_pct = st.number_input("Strikes considered (± % from spot)", 1.0, 30.0,
                                     defaults["strike_pct"] * 100, 0.5, key=f"sp_{kind}") / 100
    with a2:
        magnet_short = st.number_input("Gamma magnet, nearest expiry (± %)", 0.25, 15.0,
                                       defaults["magnet_short"] * 100, 0.25, key=f"ms_{kind}") / 100
    with a3:
        magnet_long = st.number_input("Gamma magnet, second chart (± %)", 0.25, 20.0,
                                      defaults["magnet_long"] * 100, 0.25, key=f"ml_{kind}") / 100

BARS = {
    "Auto (finest bar size that covers all sessions)": "auto",
    "Mixed (1h where available, daily for older sessions)": "mixed",
    "Daily bars only": "daily",
}
with st.expander("Volume profile and clusters"):
    b1, b2, b3, b4 = st.columns([2.2, 1.3, 1.3, 1.3])
    with b1:
        bars_label = st.selectbox(
            "Bars used for the profile", list(BARS.keys()),
            help="Auto: 5m bars up to 20 sessions, 15m up to 40, then 1h, as long as they cover at "
                 f"least {core.VP_HOURLY_MIN_COVERAGE:.0%} of the sessions; otherwise the next bar size, "
                 "and daily bars for all sessions as a last resort, so the profile never mixes two bar "
                 "sizes. Mixed: previous behaviour (1h + daily).")
    with b2:
        cl_prom = st.slider(
            "Cluster sensitivity", 0.02, 0.25, core.VP_CLUSTER_PROMINENCE, 0.01,
            help="Minimum prominence of a peak (share of the smoothed profile maximum). "
                 "Lower = more, smaller clusters; higher = only the most marked ones.")
    with b3:
        cl_smooth = st.slider(
            "Profile smoothing (rows)", 1, 15, core.VP_CLUSTER_SMOOTH, 2,
            help="Moving average applied before looking for peaks. High values merge nearby clusters.")
    with b4:
        cl_min_share = st.slider(
            "Show clusters with at least (% of volume)", 0, 25,
            int(round(core.VP_CLUSTER_MIN_SHARE * 100)), 1,
            help="Smaller clusters are left out of the chart and the table.") / 100


# ============================================================
# ANALISI
# ============================================================

def fig_to_png(fig):
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=120)
    plt.close(fig)
    return buf.getvalue()


def strike_table(ch, ctx, top=15):
    """Strike con |net GEX| maggiore, nell'unita' del grafico."""
    div, unit = ch["unit"]
    bs = ch["by_strike"]
    t = bs.loc[bs["net"].abs().sort_values(ascending=False).index[:top]].copy()
    out = pd.DataFrame({f"Strike {ctx['under']}": t.index.values})
    if ctx["is_future"]:
        out[f"{ctx['name']} level"] = core.to_px(t.index.values, ctx)
    out[f"Call GEX ($ {unit})"] = t["call"].values / div
    out[f"Put GEX ($ {unit})"] = t["put"].values / div
    out[f"Net GEX ($ {unit})"] = t["net"].values / div
    return out.sort_values(out.columns[0], ascending=False).reset_index(drop=True)


if run:
    if needs_ticker and not ticker.strip():
        st.warning("Enter the ETF or stock ticker.")
    elif not core.MASSIVE_API_KEY:
        st.error("Massive API key not configured: add MASSIVE_API_KEY to the app secrets.")
    else:
        inst = core.make_instrument(kind, ticker, strike_pct=strike_pct,
                                    magnet_short=magnet_short, magnet_long=magnet_long)
        try:
            with st.spinner(f"Downloading data and running the analysis for {inst['name']}..."):
                res = core.analyze(inst, vp_days=vp_days, exp_days_long=exp_days_long,
                                   layout=LAYOUTS[layout_label], vp_bars=BARS[bars_label],
                                   cluster_params=dict(prominence=cl_prom, smooth=cl_smooth,
                                                       min_share=cl_min_share),
                                   zoom_charts=False)  # lo zoom lo disegna l'app, con i suoi controlli
            for ch in res["charts"]:
                ch["png"] = fig_to_png(ch.pop("fig"))
            st.session_state["result"] = res
            st.session_state["result_id"] = st.session_state.get("result_id", 0) + 1
            st.session_state["zoom_png"] = {}
            st.session_state["inst"] = inst
            st.session_state["exp_days_used"] = exp_days_long
        except Exception as e:
            st.session_state.pop("result", None)
            st.error(f"Analysis failed for {inst['name']}: {e}")


# ============================================================
# RISULTATI (restano visibili anche dopo un download)
# ============================================================

res = st.session_state.get("result")
if res is None:
    if not run:
        st.info("Choose an instrument and press **Analyze** to run the analysis.")
else:
    inst = st.session_state["inst"]
    ctx, px = res["ctx"], res["px"]
    edges, vol, poc, val, vah = res["vp"]
    name, under = inst["name"], inst["under"]

    def lvl(x):
        if x is None or (isinstance(x, float) and np.isnan(x)):
            return "n/a"
        if inst["is_future"]:
            return f"{core.to_px(x, ctx):.2f}"
        return f"{x:.2f}"

    def lvl_help(x):
        if inst["is_future"] and not np.isnan(x):
            return f"{under} {x:.0f}"
        return None

    st.subheader(f"{name} — {ctx['now'].strftime('%Y-%m-%d %H:%M')} ET")
    m1, m2, m3a, m3b, m4, m5 = st.columns(6)
    m1.metric(f"Last {name}", f"{px['last']:.2f}")
    m2.metric("POC", f"{poc:.2f}", f"price {px['last'] - poc:+.2f} vs POC", delta_color="off")
    m3a.metric("VAL", f"{val:.2f}", help="Value Area Low: lower edge of the 70% value area.")
    m3b.metric("VAH", f"{vah:.2f}", help="Value Area High: upper edge of the 70% value area.")
    if inst["is_future"]:
        m4.metric(f"Basis {name}-{under}", f"{px['basis']:+.2f}",
                  f"{name}/{under} {px.get('ratio', 1.0):.5f}", delta_color="off",
                  help=px["basis_src"])
    else:
        m4.metric("Spot used for GEX", f"{px['spot']:.2f}", help=px["spot_src"])
    m5.metric("Market state", res["state"], f"ref. expiry {res['ref_date']:%b %d}", delta_color="off")
    if px.get("roll_warning"):
        st.warning("⚠ " + px["roll_warning"])

    # --- Controlli dello zoom: il grafico zoom si ridisegna dai dati gia' scaricati
    rid = st.session_state.get("result_id", 0)
    auto_win = {ch["tag"]: core.zoom_window(core.chart_gex(ch), ctx) for ch in res["charts"]}
    strikes_all = core.to_px(np.concatenate([ch["by_strike"].index.values for ch in res["charts"]]), ctx)
    full_lo = float(min(edges[0], strikes_all.min(), ctx["price"]["Low"].min(), px["last"]))
    full_hi = float(max(edges[-1], strikes_all.max(), ctx["price"]["High"].max(), px["last"]))
    raw_step = (full_hi - full_lo) / 500
    zstep = float(10 ** np.floor(np.log10(raw_step))) if raw_step > 0 else 0.01
    ZMODES = ["GEX zone (auto)", "± % around last price", "Custom range"]
    with st.expander("Price zoom (zoomed chart)", expanded=True):
        z1, z2, z3, z4 = st.columns([1.6, 2.4, 1.3, 1.3])
        with z1:
            zmode = st.radio("Zoom window", ZMODES, key=f"zmode_{rid}",
                             help="GEX zone: last price, gamma flip, call/put walls, magnet and the most "
                                  "significant strikes, with a small margin. Each tab uses its own strikes.")
        with z2:
            if zmode == ZMODES[1]:
                zpct = st.slider("± % around last price", 0.5, 20.0, 3.0, 0.25, key=f"zpct_{rid}") / 100
            elif zmode == ZMODES[2]:
                d_lo, d_hi = auto_win[res["charts"][-1]["tag"]]
                zrange = st.slider("Price range", full_lo, full_hi,
                                   (max(full_lo, d_lo), min(full_hi, d_hi)), zstep, key=f"zrange_{rid}")
            else:
                st.caption("The window adapts to each tab's GEX levels. Choose another mode to set it "
                           "by hand.")
        with z3:
            zrenorm = st.checkbox("Rescale profile to the window", core.ZOOM_RENORM, key=f"zrn_{rid}",
                                  help="On: the largest bar inside the window is full width, so the profile "
                                       "near price is readable. Off: same scale as the full profile.")
        with z4:
            ztop = st.slider("Labelled GEX bars", 5, 40, core.ZOOM_TOP_N, 1, key=f"ztop_{rid}",
                             help="Strikes with the largest |net GEX| inside the window, labelled with "
                                  "strike and value.")

    def zoom_png(ch):
        if zmode == ZMODES[1]:
            lo, hi = core.zoom_window(None, ctx, mode="pct", pct=zpct)
        elif zmode == ZMODES[2]:
            lo, hi = zrange
        else:
            lo, hi = core.zoom_window(core.chart_gex(ch), ctx, top_n=ztop)
        key = (rid, ch["tag"], round(lo, 6), round(hi, 6), zrenorm, ztop)
        cache = st.session_state.setdefault("zoom_png", {})
        if key not in cache:
            fig = core.render_chart(res, ch, zoom=dict(lo=lo, hi=hi, renorm=zrenorm, top_n=ztop))
            cache[key] = fig_to_png(fig)
        return cache[key]

    tabs = st.tabs([f"Nearest expiry ({res['charts'][0]['label'].split(', ')[1]})",
                    f"Expiries within {st.session_state.get('exp_days_used', '')} days "
                    f"({len(res['charts'][1]['exps'])}, weight 1/√(DTE+1))"])
    for tab, ch in zip(tabs, res["charts"]):
        with tab:
            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Gamma flip", lvl(ch["flip"]), help=lvl_help(ch["flip"]))
            k2.metric("Call wall", lvl(ch["call_wall"]), help=lvl_help(ch["call_wall"]))
            k3.metric("Put wall", lvl(ch["put_wall"]), help=lvl_help(ch["put_wall"]))
            mk, msign = ch["magnet"]
            k4.metric(f"Gamma magnet ({'+ pin' if msign > 0 else '− accelerator'})" if not np.isnan(mk)
                      else "Gamma magnet", lvl(mk), help=lvl_help(mk))
            div, unit = ch["unit"]
            k5.metric("Regime", ch["regime"],
                      f"net GEX {ch['by_strike']['net'].sum() / div:+.2f} $ {unit}/1%", delta_color="off")

            for note in core.wall_warnings(ch, ctx):
                st.warning("⚠ " + note)

            v_zoom, v_full = st.tabs(["🔍 Zoom on price", "Full profile"])
            with v_zoom:
                zpng = zoom_png(ch)
                st.image(zpng, width="stretch")
                st.download_button("Download zoomed chart (PNG)", zpng,
                                   file_name=f"{name.lower()}_vp_gex_{ch['tag']}_zoom.png",
                                   mime="image/png", key=f"dlz_{ch['tag']}")
            with v_full:
                st.image(ch["png"], width="stretch")
                st.download_button("Download chart (PNG)", ch["png"],
                                   file_name=f"{name.lower()}_vp_gex_{ch['tag']}.png",
                                   mime="image/png", key=f"dl_{ch['tag']}")
            st.caption("Expiries: " + ", ".join(e.strftime("%d %b %Y") for e in ch["exps"]))

            st.markdown("**Strikes with the largest GEX**")
            tbl = strike_table(ch, ctx)
            st.dataframe(tbl.style.format({c: "{:.2f}" for c in tbl.columns}),
                         hide_index=True, width="stretch")

    shown = res.get("clusters_shown") or []
    if shown:
        st.markdown(f"**Volume clusters ({len(shown)})**")
        ct = pd.DataFrame({
            "Cluster": [f"C{i + 1}" for i in range(len(shown))],
            "Lower tail": [c["va_low"] for c in shown],
            "Local POC": [c["poc"] for c in shown],
            "Upper tail": [c["va_high"] for c in shown],
            "Range from": [c["price_min"] for c in shown],
            "Range to": [c["price_max"] for c in shown],
            "Volume share": [c["volume_share"] for c in shown],
        }).iloc[::-1]  # prezzi piu' alti in alto, come nel grafico
        fmt = {c: "{:.2f}" for c in ct.columns if c not in ("Cluster", "Volume share")}
        fmt["Volume share"] = "{:.1%}"
        st.dataframe(ct.style.format(fmt), hide_index=True, width="stretch")
        n_all = len(res.get("clusters") or [])
        if n_all > len(shown):
            st.caption(f"{n_all - len(shown)} smaller cluster(s) below the display threshold are not shown.")

    with st.expander("Methodology notes"):
        fut_note = (
            f"- **Futures**: the volume profile uses the unadjusted continuous series `{inst['vp_ticker']}` "
            f"(prices actually traded, as on TradingView). {under} strikes are mapped onto the future "
            f"proportionally, K × {name}/{under}, with the ratio measured at the same minute: 1-minute "
            f"closes of both during the cash session (so a delay in the futures feed does not enter the "
            f"basis), 4:00 pm closes outside it. A warning appears when the continuous contract rolls. "
            f"In the weeks after a quarterly roll, the older part of the profile can be offset by a few "
            f"tens of points versus the current contract.\n"
            if inst["is_future"] else
            "- **ETFs/stocks**: profile and GEX are on the same instrument; spot is the last available "
            "price, including pre- and after-market. Gamma is computed with Black-Scholes (European "
            "approximation, also for American options).\n"
        )
        st.markdown(
            f"- **Volume profile**: last {ctx['vp_days']} sessions ({ctx['vp_src']}), {core.VP_ROWS} rows. "
            "In Auto mode the profile uses 5-minute bars up to 20 sessions, 15-minute bars up to 40 and "
            "hourly bars beyond (Yahoo Finance keeps 60 days of 5m/15m and ~730 days of 1h history); if a "
            "bar size doesn't cover almost all sessions the next one is used, down to daily bars. "
            "With one session the price panel is hidden. Each bar's volume is "
            "spread over the rows it spans in proportion to the part of its range in each row "
            "(uniform volume within the bar), so every bar counts exactly its volume. "
            "70% value area around the POC.\n"
            "- **Volume clusters**: peaks of the smoothed profile; boundaries at the low-volume valleys "
            "between peaks; for each cluster the tails are the "
            f"{core.VP_CLUSTER_LOWER:.0%} and {core.VP_CLUSTER_UPPER:.0%} percentiles of its own "
            "cumulative volume, with its local POC and share of total volume. The valleys between "
            "clusters are low-volume nodes where price tends to move faster.\n"
            "- **Zoomed chart**: same data, narrower price axis. Levels outside the window are listed on "
            "the edge with ▲/▼. The price panel shows the last "
            f"{core.ZOOM_PRICE_SESSIONS} sessions; GEX bars are scaled to the largest bar in the window.\n"
            "- **GEX**: open interest and implied volatility from Massive; gamma recomputed at the current "
            "spot; dealer long call / short put convention; values in $ per 1% move.\n"
            "- **Expiries**: until 4:00 pm ET the reference is today's expiry, afterwards the next one "
            "(weekends and NYSE holidays excluded).\n"
            "- **Gamma flip**: level where total GEX changes sign. **Call/Put wall**: strike with the "
            "largest call/put GEX. **Gamma magnet**: strike with the largest |net GEX| near spot; if "
            "positive it tends to pin price, if negative it tends to accelerate moves.\n"
            + fut_note +
            "- Data may be delayed depending on the Massive plan and Yahoo Finance limits. "
            "Analysis tool only, not investment advice."
        )
