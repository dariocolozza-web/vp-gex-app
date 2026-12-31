# =============================================================================
#  vp_gex_core.py - motore di calcolo Volume Profile + GEX
# -----------------------------------------------------------------------------
#  Usato da:
#    - vp_gex_multi.py : script giornaliero multi-strumento con invio su Telegram
#    - vp_gex_app.py   : app Streamlit per analizzare un singolo strumento
#  Questo file NON contiene token o chiavi: la chiave Massive si imposta con
#  set_api_key() oppure con la variabile d'ambiente MASSIVE_API_KEY.
# -----------------------------------------------------------------------------
#  - Volume profile: yfinance, serie continua NON aggiustata per i future (prezzi
#    realmente scambiati, come ES1!/NQ1! su TradingView). Tutte le chiamate a yfinance
#    usano auto_adjust=False (niente aggiustamento per dividendi; gli split restano
#    aggiustati da Yahoo). Barre 5m/15m/1h (fallback daily,
#    senza mescolare le due granularita' salvo VP_BARS = "mixed").
#    200 righe; il volume di ogni barra e' ripartito tra le righe in proporzione
#    al tratto del suo range che cade in ciascuna; POC al centro del plateau in
#    caso di pari merito; value area 70% attorno al POC.
#  - Cluster di volume (value area multiple, dal Volume Profile Analyzer): picchi
#    del profilo smussato, confini nelle valli, code al 10%-90% del volume interno.
#  - GEX: catene opzioni da Massive (API), scadenze scelte in base all'orario di NY:
#       * prima dell'apertura e durante la sessione cash -> scadenza di oggi
#       * dopo le 16:00 ET, weekend e festivita NYSE -> giorno di borsa successivo
#    (se in quella data non c'e' una scadenza si usa la prima disponibile dopo).
#  - Due grafici per strumento: (A) scadenza piu prossima, (B) N scadenze pesate
#    1/sqrt(DTE+1) (N = 7 di default, parametro n_exp_long di analyze).
#  - Gamma magnet: strike con |net GEX| massimo entro una finestra attorno allo
#    spot; + = pinning, - = accelerazione.
#  - Tutti i testi delle immagini sono in inglese.
# =============================================================================

import os
from datetime import datetime, date, time, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import yfinance as yf
import matplotlib
matplotlib.use("Agg")  # nessuna finestra: adatto a Task Scheduler e Streamlit
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.signal import find_peaks
from scipy.stats import norm

# =============================
#  CONFIG
# =============================
MASSIVE_API_KEY = os.environ.get("MASSIVE_API_KEY", "")
MASSIVE_BASE_URL = "https://api.massive.com"

VP_DAYS = 62               # sedute nel volume profile (default)
VP_MIN_DAYS = 1            # minimo delle sedute selezionabili per il volume profile
VP_MAX_DAYS = 750          # massimo delle sedute selezionabili per il volume profile
VP_ROWS = 200              # righe del profilo (come nel Volume Profile Analyzer)
HOURLY_MAX_DAYS = 728      # yfinance fornisce barre 1h solo per gli ultimi 730 giorni di calendario
VP_USE_HOURLY = True       # False equivale a VP_BARS = "daily" (compatibilita' con le versioni precedenti)
VP_MIN_BARS_PER_SESSION = 4  # sedute con meno barre orarie di queste -> barra daily
                             # (per 5m/15m la soglia equivalente in ore: 48 e 16 barre)
# Profili brevi, modalita' "auto": barre piu' fini (yfinance le da' per gli ultimi 60 giorni).
# (fino a N sedute, intervallo); se non coprono le sedute si passa a 1h, poi a daily.
VP_FINE_BARS = [(20, "5m"), (40, "15m")]
INTRADAY_MAX_DAYS = {"1h": 728, "15m": 59, "5m": 59}
# Barre usate per il profilo:
#   "auto"  : barre 1h se coprono almeno VP_HOURLY_MIN_COVERAGE delle sedute (le poche
#             sedute senza orarie entrano con la barra daily); altrimenti barre daily
#             per TUTTE le sedute, cosi' il profilo non mescola due granularita'
#   "mixed" : comportamento della versione precedente: 1h dove ci sono, daily per il resto
#   "daily" : solo barre daily
VP_BARS = "auto"
VP_HOURLY_MIN_COVERAGE = 0.95
VALUE_AREA_PCT = 0.70

# Cluster di volume (value area multiple)
VP_CLUSTER_PROMINENCE = 0.04   # prominenza minima di un picco, quota del massimo del profilo smussato
VP_CLUSTER_SMOOTH = 5          # media mobile (righe) prima della ricerca dei picchi
VP_CLUSTER_MIN_DIST = 0.03     # distanza minima fra picchi, quota delle righe
VP_CLUSTER_LOWER = 0.10        # coda inferiore di ogni cluster (percentile del volume interno)
VP_CLUSTER_UPPER = 0.90        # coda superiore
VP_CLUSTER_MIN_SHARE = 0.05    # grafico e messaggio: solo i cluster con almeno questa quota del volume
VP_CLUSTER_COLORS = ["#e07a5f", "#3d9970", "#9b5de5", "#f2a65a", "#2a9d8f", "#c1121f"]

N_EXP_SHORT = 1            # grafico A: solo la scadenza piu prossima
N_EXP_LONG = 7             # grafico B: 7 scadenze
MAX_EXP_DAYS = 60          # massimo dei giorni per il grafico B nella modalita' 'entro N giorni'
TOP_N_STRIKES = 8          # strike con |GEX| maggiore da etichettare
GEX_BAR_ALPHA = 0.45       # trasparenza barre GEX (0 = invisibili, 1 = piene)
FLIP_GRID_POINTS = 401     # punti della griglia per il gamma flip
SHOW_PRICE_PANEL = True    # mostra l'andamento del prezzo nel grafico (False: solo profilo + GEX)
CHART_LAYOUT = "panel"     # "panel": prezzo in un pannello a sinistra; "overlay": tutto sovrapposto
VP_OVERLAY_WIDTH = 0.35    # overlay: larghezza massima del volume profile (quota del grafico, da sinistra)
GEX_OVERLAY_WIDTH = 0.60   # overlay: ampiezza totale delle barre GEX centrate (quota del grafico)
CANDLE_MAX_SESSIONS = 150  # fino a queste sedute candele daily; oltre, linea delle chiusure + range high-low

# Grafico zoom sulla zona GEX (asse dei prezzi ristretto)
ZOOM_CHARTS = True         # analyze(): aggiunge in coda a "charts" un grafico zoom per ogni grafico GEX
ZOOM_TOP_N = 20            # zoom: barre GEX con |net GEX| maggiore etichettate con strike e valore
ZOOM_RENORM = True         # zoom: profilo normalizzato sul volume massimo dentro la finestra
ZOOM_PRICE_SESSIONS = 60   # zoom: sedute mostrate nel pannello del prezzo
ZOOM_MIN_SPAN = 0.02       # zoom automatico: ampiezza minima della finestra (quota del prezzo)
ZOOM_PAD = 0.06            # zoom automatico: margine sopra e sotto (quota dell'ampiezza)

ET = ZoneInfo("America/New_York")
SESSION_OPEN = time(9, 30)
SESSION_CLOSE = time(16, 0)
# Roll dei future: salto del rapporto future/indice oltre questa quota = cambio di contratto
ROLL_JUMP_PCT = 0.0025
ROLL_WINDOW_DAYS = 8       # avviso "settimana del roll" da 8 giorni prima della scadenza trimestrale


def set_api_key(key):
    global MASSIVE_API_KEY
    MASSIVE_API_KEY = key


# =============================
#  STRUMENTI
# =============================
#   name            nome mostrato sul grafico
#   vp_ticker       ticker yfinance per il volume profile
#   under           nome del sottostante delle opzioni
#   opt_underlying  sottostante per lo snapshot opzioni di Massive (indici con prefisso I:)
#   under_yf        ticker yfinance del sottostante (chiusure per il basis)
#   is_future       True: strike traslati con il basis future - indice
#   pm_prefixes     prefissi dei ticker opzione PM-settled (scadenza 16:00); gli altri
#                   scadono all'apertura (AM-settled). None: tutte alle 16:00 (azioni/ETF)
#   strike_pct      strike considerati entro +/- questa quota dallo spot
#   magnet_short    finestra gamma magnet, grafico scadenza piu prossima
#   magnet_long     finestra gamma magnet, grafico 7 scadenze
#   exp_search_days giorni di calendario in cui cercare le scadenze
#   exp_days_long   default dell'app: scadenze entro N giorni nel secondo grafico
FUTURE_ES = dict(name="ES", vp_ticker="ES=F", under="SPX", opt_underlying="I:SPX", under_yf="^GSPC",
                 is_future=True, pm_prefixes=("O:SPXW",), strike_pct=0.05,
                 magnet_short=0.01, magnet_long=0.02, exp_search_days=21, exp_days_long=10)
FUTURE_NQ = dict(name="NQ", vp_ticker="NQ=F", under="NDX", opt_underlying="I:NDX", under_yf="^NDX",
                 is_future=True, pm_prefixes=("O:NDXP",), strike_pct=0.05,
                 magnet_short=0.01, magnet_long=0.02, exp_search_days=21, exp_days_long=10)
ETF_DEFAULTS = dict(strike_pct=0.05, magnet_short=0.015, magnet_long=0.03, exp_search_days=60,
                    exp_days_long=21)
STOCK_DEFAULTS = dict(strike_pct=0.10, magnet_short=0.02, magnet_long=0.04, exp_search_days=60,
                      exp_days_long=45)


def make_instrument(kind, ticker=None, **overrides):
    """
    kind: "ES", "NQ", "ETF" oppure "STOCK".
    Per ETF e azioni il ticker e' lo stesso per volume profile e opzioni (es. GLD, NVDA).
    """
    kind = kind.upper()
    if kind == "ES":
        inst = dict(FUTURE_ES)
    elif kind == "NQ":
        inst = dict(FUTURE_NQ)
    elif kind in ("ETF", "STOCK"):
        if not ticker:
            raise ValueError("a ticker is required for ETFs and stocks")
        t = ticker.strip().upper()
        inst = dict(name=t, vp_ticker=t, under=t, opt_underlying=t, under_yf=t,
                    is_future=False, pm_prefixes=None,
                    **(ETF_DEFAULTS if kind == "ETF" else STOCK_DEFAULTS))
    else:
        raise ValueError(f"unknown instrument type: {kind}")
    inst.update({k: v for k, v in overrides.items() if v is not None})
    return inst

# =============================
#  CALENDARIO NYSE (algoritmico)
# =============================
def _easter(year):
    """Domenica di Pasqua (calendario gregoriano, algoritmo anonimo)."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def _nth_weekday(year, month, weekday, n):
    """n-esimo giorno della settimana del mese (weekday: lun=0). n=-1 -> ultimo."""
    if n > 0:
        d = date(year, month, 1)
        d += timedelta(days=(weekday - d.weekday()) % 7)
        return d + timedelta(weeks=n - 1)
    d = date(year + (month == 12), month % 12 + 1, 1) - timedelta(days=1)
    return d - timedelta(days=(d.weekday() - weekday) % 7)


def _observed(d):
    if d.weekday() == 5:
        return d - timedelta(days=1)
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d


def nyse_holidays(year):
    hol = set()
    ny = date(year, 1, 1)
    if ny.weekday() != 5:          # se Capodanno cade di sabato la NYSE non recupera
        hol.add(_observed(ny))
    hol.add(_nth_weekday(year, 1, 0, 3))    # Martin Luther King
    hol.add(_nth_weekday(year, 2, 0, 3))    # Presidents Day
    hol.add(_easter(year) - timedelta(days=2))  # Good Friday
    hol.add(_nth_weekday(year, 5, 0, -1))   # Memorial Day
    if year >= 2022:
        hol.add(_observed(date(year, 6, 19)))   # Juneteenth
    hol.add(_observed(date(year, 7, 4)))    # Independence Day
    hol.add(_nth_weekday(year, 9, 0, 1))    # Labor Day
    hol.add(_nth_weekday(year, 11, 3, 4))   # Thanksgiving
    hol.add(_observed(date(year, 12, 25)))  # Natale
    return hol


def is_trading_day(d):
    return d.weekday() < 5 and d not in nyse_holidays(d.year)


def next_trading_day(d):
    d += timedelta(days=1)
    while not is_trading_day(d):
        d += timedelta(days=1)
    return d


def prev_trading_day(d):
    d -= timedelta(days=1)
    while not is_trading_day(d):
        d -= timedelta(days=1)
    return d


def trading_days_between(d0, d1):
    """Numero di giorni di borsa in (d0, d1]. 0 se d1 <= d0."""
    n, d = 0, d0
    while d < d1:
        d = next_trading_day(d)
        n += 1
    return n


def market_context(now_et):
    """
    Ritorna (stato, data_riferimento_scadenze, ultima_sessione_chiusa_o_in_corso).
    Le mezze sedute non sono gestite.
    """
    today = now_et.date()
    t = now_et.time()
    if is_trading_day(today):
        if t < SESSION_OPEN:
            return "pre-market", today, prev_trading_day(today)
        if t < SESSION_CLOSE:
            return "cash session open", today, today
        return "after the close", next_trading_day(today), today
    return "market closed", next_trading_day(today), prev_trading_day(today)


# =============================
#  DATI YFINANCE
# =============================
def _to_et(h):
    idx = pd.to_datetime(h.index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    h.index = idx.tz_convert(ET)
    return h[~h.index.duplicated(keep="last")]


def load_daily(ticker, period="1y"):
    h = yf.Ticker(ticker).history(period=period, interval="1d", auto_adjust=False)
    if h is None or h.empty or "Close" not in h:
        raise ValueError(f"no Yahoo Finance data for ticker '{ticker}'")
    h = h[["Open", "High", "Low", "Close", "Volume"]].copy()
    h.index = pd.to_datetime(h.index).tz_localize(None).normalize()
    h = h[~h.index.duplicated(keep="last")]
    return h


def load_intraday(ticker):
    """Barre 1m degli ultimi giorni, comprese le fasce pre/after market per le azioni."""
    h = yf.Ticker(ticker).history(period="5d", interval="1m", prepost=True, auto_adjust=False)
    return h if h.empty else _to_et(h)


def load_live_yf(ticker):
    h = yf.Ticker(ticker).history(period="1d", interval="1m", auto_adjust=False)
    return float(h["Close"].iloc[-1]) if not h.empty else np.nan


def load_hourly(ticker, days=180, interval="1h"):
    """
    Barre intraday (default 1h) degli ultimi `days` giorni di calendario. yfinance le
    fornisce per gli ultimi 730 giorni (1h) o 60 giorni (5m, 15m): days e' limitato a
    INTRADAY_MAX_DAYS. Per le azioni solo sessione regolare.
    """
    days = int(min(days, INTRADAY_MAX_DAYS.get(interval, HOURLY_MAX_DAYS)))
    start = (datetime.now(ET) - timedelta(days=days)).date()
    try:
        h = yf.Ticker(ticker).history(start=start.isoformat(), interval=interval, auto_adjust=False)
    except Exception as e:
        print(f"[yfinance] barre {interval} {ticker} non disponibili ({e})")
        return pd.DataFrame()
    if h.empty:
        return h
    return _to_et(h[["Open", "High", "Low", "Close", "Volume"]].copy())


def add_session_date(h):
    """
    Sessione CME: 18:00 ET del giorno prima -> 17:00 ET.
    Spostando l'orario di +6h, ogni barra cade nella data della sua sessione
    (la domenica sera finisce nel lunedi). Per le azioni (9:30-16:00) resta la data.
    """
    h = h.copy()
    h["session"] = pd.to_datetime((h.index + pd.Timedelta(hours=6)).date)
    return h


# =============================
#  VOLUME PROFILE
# =============================
def build_volume_profile(bars, rows, method="proportional"):
    """
    Il range high-low del periodo e' diviso in `rows` righe uguali e il volume di
    ogni barra e' distribuito sulle righe che il suo range attraversa, ipotizzando
    volume uniforme lungo il range della barra:
      - "proportional" (default): ogni riga riceve la quota del volume pari al tratto
        del range della barra che cade nella riga (una riga toccata appena al bordo
        riceve poco, una attraversata per intero riceve la quota piena);
      - "equal": parti uguali fra tutte le righe toccate (versione precedente).
    In entrambi i casi ogni barra pesa esattamente il suo volume (la somma del profilo
    e' il volume totale). Barre con high == low: tutto il volume alla riga del prezzo.
    E' una stima OHLCV-based, non un volume-at-price tick-by-tick.
    """
    lowest = bars["Low"].min()
    highest = bars["High"].max()
    edges = np.linspace(lowest, highest, rows + 1)

    highs = bars["High"].to_numpy(dtype=float)
    lows = bars["Low"].to_numpy(dtype=float)
    vols = bars["Volume"].to_numpy(dtype=float)
    lo_e, hi_e = edges[:-1][None, :], edges[1:][None, :]

    rng = highs - lows
    flat = rng <= 0
    if method == "equal":
        w = ((highs[:, None] > lo_e) & (lows[:, None] < hi_e)).astype(float)
    else:
        w = np.clip(np.minimum(highs[:, None], hi_e) - np.maximum(lows[:, None], lo_e), 0, None)
    w[flat] = 0.0
    if flat.any():
        i = np.clip(np.searchsorted(edges, highs[flat], side="right") - 1, 0, rows - 1)
        w[np.where(flat)[0], i] = 1.0
    tot = w.sum(axis=1)
    tot[tot == 0] = 1.0
    vol = ((w / tot[:, None]) * vols[:, None]).sum(axis=0)
    return edges, vol


def poc_index(vol):
    """Riga del POC; con pari merito sulle righe contigue prende il centro del plateau."""
    i = int(np.argmax(vol))
    vmax = vol[i]
    lo = hi = i
    while lo - 1 >= 0 and np.isclose(vol[lo - 1], vmax, rtol=1e-9):
        lo -= 1
    while hi + 1 < len(vol) and np.isclose(vol[hi + 1], vmax, rtol=1e-9):
        hi += 1
    return lo, hi


def value_area(edges, vol, pct):
    n = len(vol)
    plat_lo, plat_hi = poc_index(vol)
    total = vol.sum()
    lo, hi = plat_lo, plat_hi
    acc = vol[lo:hi + 1].sum()
    while acc < pct * total:
        up = vol[hi + 1] if hi + 1 < n else -1
        dn = vol[lo - 1] if lo - 1 >= 0 else -1
        if up < 0 and dn < 0:
            break
        if up >= dn:
            hi += 1
            acc += up
        else:
            lo -= 1
            acc += dn
    poc = (edges[plat_lo] + edges[plat_hi + 1]) / 2
    return poc, edges[lo], edges[hi + 1]


def _smooth(x, window):
    """Media mobile centrata; ai bordi media sulle sole righe disponibili."""
    window = int(window)
    if window <= 1:
        return x.astype(float).copy()
    k = np.ones(window)
    return np.convolve(x, k, mode="same") / np.convolve(np.ones_like(x, dtype=float), k, mode="same")


def _cum_level(seg_edges, seg_vol, pct):
    """Prezzo in cui il volume cumulato del segmento raggiunge pct (interpolato nella riga)."""
    cum = np.cumsum(seg_vol)
    target = pct * cum[-1]
    j = min(int(np.searchsorted(cum, target)), len(seg_vol) - 1)
    prev = cum[j - 1] if j > 0 else 0.0
    frac = (target - prev) / seg_vol[j] if seg_vol[j] > 0 else 0.0
    return seg_edges[j] + frac * (seg_edges[j + 1] - seg_edges[j])


def detect_volume_clusters(edges, vol, prominence=None, smooth=None, min_dist=None,
                           lower=None, upper=None):
    """
    Cluster di volume (value area multiple), metodo del Volume Profile Analyzer:
      1. profilo smussato con una media mobile di `smooth` righe;
      2. picchi con prominenza minima `prominence` (quota del massimo smussato) e
         distanza minima `min_dist` (quota delle righe);
      3. i confini fra cluster sono le valli (minimi) fra picchi consecutivi; la riga
         di valle va al cluster superiore, cosi' nessuna riga e' contata due volte;
      4. per ogni cluster: code ai percentili `lower`/`upper` del volume interno
         (interpolati sui bordi delle righe, coerenti con VAL/VAH), POC locale e quota
         del volume totale. I percentili sono sul volume reale, non su un fit gaussiano.
    Restituisce una lista di dict ordinata per prezzo crescente.
    """
    prominence = VP_CLUSTER_PROMINENCE if prominence is None else prominence
    smooth = VP_CLUSTER_SMOOTH if smooth is None else smooth
    min_dist = VP_CLUSTER_MIN_DIST if min_dist is None else min_dist
    lower = VP_CLUSTER_LOWER if lower is None else lower
    upper = VP_CLUSTER_UPPER if upper is None else upper

    vol = np.asarray(vol, dtype=float)
    n = len(vol)
    total_all = vol.sum()
    if n == 0 or total_all <= 0:
        return []

    sm = _smooth(vol, smooth)
    peaks, _ = find_peaks(sm, prominence=prominence * sm.max(), distance=max(1, int(n * min_dist)))
    if len(peaks) == 0:
        peaks = np.array([int(np.argmax(sm))])

    bounds = [0] + [int(p0 + np.argmin(sm[p0:p1 + 1])) for p0, p1 in zip(peaks[:-1], peaks[1:])] + [n]

    clusters = []
    for start, end in zip(bounds[:-1], bounds[1:]):
        if end <= start:
            continue
        seg_vol, seg_edges = vol[start:end], edges[start:end + 1]
        total = seg_vol.sum()
        if total <= 0:
            continue
        plo, phi = poc_index(seg_vol)
        clusters.append(dict(
            price_min=float(seg_edges[0]), price_max=float(seg_edges[-1]),
            va_low=float(_cum_level(seg_edges, seg_vol, lower)),
            va_high=float(_cum_level(seg_edges, seg_vol, upper)),
            poc=float((seg_edges[plo] + seg_edges[phi + 1]) / 2),
            volume_total=float(total), volume_share=float(total / total_all),
        ))
    return clusters


def main_clusters(clusters, min_share=None, max_n=8):
    """
    Cluster da mostrare in grafico e messaggio: quota di volume >= min_share, al massimo
    i max_n con la quota maggiore (la didascalia Telegram ha un limite di 1024 caratteri),
    in ordine di prezzo crescente.
    """
    min_share = VP_CLUSTER_MIN_SHARE if min_share is None else min_share
    keep = [c for c in clusters if c["volume_share"] >= min_share]
    keep = sorted(keep, key=lambda c: c["volume_share"], reverse=True)[:max_n]
    return sorted(keep, key=lambda c: c["price_min"])


def _intraday_for_sessions(inst, sessions, vp_days, interval):
    """
    Barre `interval` delle sedute richieste e sedute coperte. Una seduta e' coperta se ha
    almeno l'equivalente di VP_MIN_BARS_PER_SESSION ore di barre; la seduta in corso con
    almeno una barra (subito dopo l'apertura ne ha poche, ma valgono piu' della sua barra
    daily parziale). La prima seduta scaricata e' esclusa perche' puo' essere parziale.
    """
    minutes = {"1h": 60, "15m": 15, "5m": 5}[interval]
    min_bars = int(np.ceil(VP_MIN_BARS_PER_SESSION * 60 / minutes))
    # giorni di calendario necessari: ~7/5 per i weekend, piu' festivita' e margine
    bars = load_hourly(inst["vp_ticker"], int(np.ceil(vp_days * 1.5)) + 10, interval=interval)
    if bars is None or bars.empty:
        return pd.DataFrame(), pd.DatetimeIndex([])
    bars = add_session_date(bars)
    first_dl = bars["session"].min()
    bars = bars[(bars["Volume"] > 0) & bars["session"].isin(sessions) & (bars["session"] > first_dl)]
    counts = bars.groupby("session").size()
    ok = counts >= min_bars
    if len(counts) and counts.index.max() == sessions[-1]:
        ok.iloc[-1] = counts.iloc[-1] >= 1
    covered = pd.DatetimeIndex(counts[ok].index)
    return bars[bars["session"].isin(covered)], covered


def volume_profile_for(inst, vp_days=None, bars_mode=None):
    """
    Profilo delle ultime vp_days sedute (da VP_MIN_DAYS a VP_MAX_DAYS).
    bars_mode (default VP_BARS):
      "auto"  - la barra piu' fine che copre almeno VP_HOURLY_MIN_COVERAGE delle sedute:
                5m fino a 20 sedute, 15m fino a 40 (VP_FINE_BARS), poi 1h, altrimenti daily
                per tutte (oltre i ~730 giorni delle orarie di yfinance, circa 500 sedute).
                Le poche sedute non coperte entrano con la barra daily;
      "mixed" - 1h dove disponibili, daily per le sedute piu' vecchie;
      "daily" - solo barre daily.
    """
    vp_days = int(min(max(vp_days or VP_DAYS, VP_MIN_DAYS), VP_MAX_DAYS))
    mode = (bars_mode or VP_BARS) if VP_USE_HOURLY else "daily"
    if mode not in ("auto", "mixed", "daily"):
        raise ValueError(f"bars_mode must be 'auto', 'mixed' or 'daily', not {mode!r}")
    # storico daily sufficiente a coprire le sedute richieste (~252 sedute l'anno)
    period = "1y" if vp_days <= 240 else ("2y" if vp_days <= 490 else "5y")
    daily = load_daily(inst["vp_ticker"], period)
    daily = daily[daily["Volume"] > 0]
    sessions = daily.index[-vp_days:]

    if mode == "auto":
        candidates = [iv for n, iv in VP_FINE_BARS if vp_days <= n][:1] + ["1h"]
    elif mode == "mixed":
        candidates = ["1h"]
    else:
        candidates = []

    intra, covered, interval, note = pd.DataFrame(), pd.DatetimeIndex([]), None, ""
    for iv in candidates:
        bars_iv, cov_iv = _intraday_for_sessions(inst, sessions, vp_days, iv)
        coverage = len(cov_iv) / len(sessions) if len(sessions) else 0.0
        if mode == "mixed" or coverage >= VP_HOURLY_MIN_COVERAGE:
            intra, covered, interval = bars_iv, cov_iv, iv
            break
        if len(cov_iv):
            note = f" ({iv} bars cover only {coverage:.0%} of sessions)"
            print(f"[VP {inst['name']}] barre {iv} solo su {coverage:.0%} delle sedute")

    daily_sessions = sessions.difference(covered)
    n_h, n_d = len(intra), len(daily_sessions)
    cols = ["Open", "High", "Low", "Close", "Volume"]
    if n_h and n_d:
        bars = pd.concat([daily.loc[daily_sessions, cols], intra[cols]], ignore_index=True)
        src = f"{interval} bars ({n_h}) + daily bars ({n_d} sessions)"
        print(f"[VP {inst['name']}] {len(covered)} sedute su barre {interval}, {n_d} su barre daily")
    elif n_h:
        bars, src = intra[cols], f"{interval} bars ({n_h})"
    else:
        bars = daily.loc[sessions, cols]
        src = "daily bars" + (note or (" (intraday unavailable)" if mode != "daily" else ""))

    edges, vol = build_volume_profile(bars, VP_ROWS)
    poc, val, vah = value_area(edges, vol, VALUE_AREA_PCT)
    return daily, sessions, (edges, vol, poc, val, vah), src


# =============================
#  MASSIVE
# =============================
def massive_index_live(ticker):
    """Valore live di un indice dallo snapshot di Massive (serve il piano Indices)."""
    try:
        r = requests.get(f"{MASSIVE_BASE_URL}/v3/snapshot",
                         params={"ticker.any_of": ticker, "apiKey": MASSIVE_API_KEY},
                         timeout=20)
        r.raise_for_status()
        res = r.json().get("results", [])
        if res and res[0].get("value"):
            return float(res[0]["value"])
    except Exception as e:
        print(f"[Massive] {ticker} live non disponibile ({e}), uso yfinance")
    return np.nan


def fetch_chain(inst, spot, ref_date):
    if not MASSIVE_API_KEY:
        raise RuntimeError("Massive API key not set (MASSIVE_API_KEY)")
    url = f"{MASSIVE_BASE_URL}/v3/snapshot/options/{inst['opt_underlying']}"
    pct = inst["strike_pct"]
    params = {
        "expiration_date.gte": ref_date.isoformat(),
        "expiration_date.lte": (ref_date + timedelta(days=inst["exp_search_days"])).isoformat(),
        "strike_price.gte": round(spot * (1 - pct), 2),
        "strike_price.lte": round(spot * (1 + pct), 2),
        "limit": 250,
        "apiKey": MASSIVE_API_KEY,
    }
    rows = []
    while url:
        r = requests.get(url, params=params, timeout=30)
        r.raise_for_status()
        js = r.json()
        for res in js.get("results", []):
            det = res.get("details", {}) or {}
            gk = res.get("greeks", {}) or {}
            rows.append({
                "ticker": det.get("ticker", ""),
                "type": det.get("contract_type"),
                "expiration": det.get("expiration_date"),
                "strike": det.get("strike_price"),
                "gamma_massive": gk.get("gamma", np.nan),
                "iv": res.get("implied_volatility", np.nan),
                "oi": res.get("open_interest", 0) or 0,
            })
        url = js.get("next_url")
        params = {"apiKey": MASSIVE_API_KEY}
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError(f"Massive returned no options for {inst['opt_underlying']} "
                           f"(no listed options, or not included in your plan)")
    df["expiration"] = pd.to_datetime(df["expiration"]).dt.date
    df["strike"] = df["strike"].astype(float)
    return df


def prepare_chain(df, inst, now_et):
    df = df.copy()
    if inst["pm_prefixes"]:
        # indici: PM-settled alle 16:00, mensili AM-settled all'apertura
        is_pm = df["ticker"].str.startswith(tuple(inst["pm_prefixes"]))
        exp_time = np.where(is_pm, "16:00", "09:30")
    else:
        exp_time = np.full(len(df), "16:00")
    df["expiry_dt"] = [
        datetime.combine(e, time.fromisoformat(t), tzinfo=ET)
        for e, t in zip(df["expiration"], exp_time)
    ]
    df = df[df["expiry_dt"] > now_et]
    df = df[df["oi"] > 0]
    return df


# =============================
#  GEX
# =============================
T_MIN_YEARS = 15 / (365 * 24 * 60)   # minimo 15 minuti a scadenza


def bs_gamma(S, K, T, iv):
    S = np.asarray(S, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(S / K) + 0.5 * iv ** 2 * T) / (iv * np.sqrt(T))
        g = norm.pdf(d1) / (S * iv * np.sqrt(T))
    return np.nan_to_num(g)


def compute_gex(chain, spot, now_et, ref_date, weighted, magnet_window, grid_pct):
    df = chain.copy()
    df["T"] = [max((e - now_et).total_seconds() / (365 * 86400), T_MIN_YEARS)
               for e in df["expiry_dt"]]
    has_iv = df["iv"].notna() & (df["iv"] > 0)
    df["gamma"] = df["gamma_massive"]
    df.loc[has_iv, "gamma"] = bs_gamma(spot, df.loc[has_iv, "strike"],
                                       df.loc[has_iv, "T"], df.loc[has_iv, "iv"])
    df = df[df["gamma"].notna()]

    df["dte"] = [trading_days_between(ref_date, e) for e in df["expiration"]]
    df["w"] = 1 / np.sqrt(df["dte"] + 1) if weighted else 1.0
    df["sign"] = np.where(df["type"] == "call", 1.0, -1.0)
    # $ di gamma per 1% di movimento dello spot (convenzione dealer long call / short put)
    df["gex"] = df["sign"] * df["w"] * df["gamma"] * df["oi"] * 100 * spot ** 2 * 0.01

    by_strike = df.pivot_table(index="strike", columns="type", values="gex",
                               aggfunc="sum", fill_value=0.0)
    for col in ("call", "put"):
        if col not in by_strike:
            by_strike[col] = 0.0
    by_strike["net"] = by_strike["call"] + by_strike["put"]
    by_strike = by_strike.sort_index()

    # Gamma flip: zero del GEX totale ricalcolato su una griglia di spot ipotetici
    flip = np.nan
    iv_rows = df[df["iv"].notna() & (df["iv"] > 0)]
    if not iv_rows.empty:
        grid = spot * (1 + np.linspace(-grid_pct, grid_pct, FLIP_GRID_POINTS))
        K = iv_rows["strike"].values
        T = iv_rows["T"].values
        iv = iv_rows["iv"].values
        coef = (iv_rows["sign"] * iv_rows["w"] * iv_rows["oi"] * 100).values
        G = bs_gamma(grid[:, None], K[None, :], T[None, :], iv[None, :])
        total = (G * coef[None, :]).sum(axis=1) * grid ** 2 * 0.01
        sc = np.where(np.diff(np.sign(total)) != 0)[0]
        if len(sc):
            cands = [grid[i] - total[i] * (grid[i + 1] - grid[i]) / (total[i + 1] - total[i])
                     for i in sc]
            flip = float(min(cands, key=lambda x: abs(x - spot)))

    call_wall = float(by_strike["call"].idxmax()) if by_strike["call"].max() > 0 else np.nan
    put_wall = float(by_strike["put"].idxmin()) if by_strike["put"].min() < 0 else np.nan
    # Gamma magnet: strike con |net GEX| massimo entro la finestra attorno allo spot.
    # Segno +: dealer long gamma -> pinning. Segno -: dealer short gamma -> accelerazione.
    near = by_strike[np.abs(by_strike.index.values / spot - 1) <= magnet_window]
    if near.empty or (near["net"] == 0).all():
        magnet = (np.nan, 0.0)
    else:
        k = float(near["net"].abs().idxmax())
        magnet = (k, float(np.sign(by_strike.loc[k, "net"])))

    # Regime: segno del GEX totale allo spot attuale (sopra il flip -> positivo)
    regime = "positive gamma" if by_strike["net"].sum() > 0 else "negative gamma"
    return by_strike, flip, call_wall, put_wall, magnet, regime


# =============================
#  FORMATTAZIONE
# =============================
def gex_unit(values):
    """Unita' di misura del GEX in base all'ordine di grandezza: miliardi o milioni."""
    m = np.abs(values).max() if len(values) else 0.0
    return (1e9, "bn") if m >= 1e9 else (1e6, "mn")


def fmt_strike(k):
    return f"{k:.0f}" if abs(k - round(k)) < 1e-9 else f"{k:.1f}"


def to_px(k, ctx):
    """
    Livello dell'indice (strike, flip, wall...) nel prezzo del grafico. Per i future
    K * F/S, con F/S misurato nello stesso istante (proporzionale: il future vale
    indice x fattore di carry); per azioni/ETF il livello resta invariato.
    """
    return k * ctx.get("ratio", 1.0)


def fmt_level(k, ctx):
    """Livello GEX: 'SPX 6700 | ES 6725' per i future, solo il prezzo per azioni/ETF."""
    if ctx["is_future"]:
        return f"{ctx['under']} {k:.0f} | {ctx['name']} {to_px(k, ctx):.0f}"
    return fmt_strike(k)


# =============================
#  GRAFICO
# =============================
def _spread_labels(ys, min_gap):
    """Sposta le etichette per non sovrapporle (ys ordinati per valore)."""
    order = np.argsort(ys)
    out = np.array(ys, dtype=float)
    for j in range(1, len(order)):
        prev, cur = order[j - 1], order[j]
        if out[cur] - out[prev] < min_gap:
            out[cur] = out[prev] + min_gap
    return out


def _plot_price(axp, price, last):
    """
    Andamento del prezzo sulle sedute del profilo, su asse x a posizioni intere
    (niente buchi per weekend e festivita'): candele daily se le sedute sono poche,
    altrimenti linea delle chiusure con il range high-low ombreggiato.
    """
    n = len(price)
    x = np.arange(n)
    o, h, l, c = (price[k].to_numpy(dtype=float) for k in ("Open", "High", "Low", "Close"))
    if n <= CANDLE_MAX_SESSIONS:
        col = np.where(c >= o, "seagreen", "indianred")
        axp.vlines(x, l, h, color=col, linewidth=0.8)
        body = np.abs(c - o)
        body = np.where(body > 0, body, (h - l).mean() * 0.01)  # doji visibili
        axp.bar(x, body, bottom=np.minimum(o, c), width=0.6, color=col, edgecolor=col, linewidth=0.5)
    else:
        axp.fill_between(x, l, h, color="gray", alpha=0.3, linewidth=0, label="Daily high-low")
        axp.plot(x, c, color="black", linewidth=1.0, label="Daily close")
    # ultimo prezzo (live) a destra dell'ultima seduta
    axp.plot([n - 1 + 0.8], [last], marker="<", color="black", markersize=7, clip_on=False)
    axp.set_xlim(-1, n + 1)

    # etichette delle date: ~8 tacche
    step = max(1, int(np.ceil(n / 8)))
    ticks = list(range(0, n, step))
    fmt = "%b %d" if n <= 260 else "%b '%y"
    axp.set_xticks(ticks)
    axp.set_xticklabels([price.index[i].strftime(fmt) for i in ticks], rotation=30, ha="right",
                        fontsize=8)
    axp.grid(axis="y", color="lightgray", linewidth=0.5, alpha=0.6)


def zoom_window(gex, ctx, top_n=None, mode="auto", pct=None, lo=None, hi=None):
    """
    Finestra di prezzo (lo, hi) per il grafico zoom, in prezzi del grafico (per i future
    gli strike sono gia' convertiti con to_px).
      mode="auto": zona GEX = ultimo prezzo, gamma flip, call/put wall, magnet e i top_n
                   strike con |net GEX| maggiore; ampiezza minima ZOOM_MIN_SPAN del prezzo,
                   margine ZOOM_PAD;
      mode="pct" : ultimo prezzo +/- pct (quota, es. 0.03);
      mode="range": lo e hi dati.
    """
    last = ctx["last"]
    if mode == "pct":
        return last * (1 - pct), last * (1 + pct)
    if mode == "range":
        return (min(lo, hi), max(lo, hi))
    by_strike, flip, call_wall, put_wall, magnet, _ = gex
    top_n = ZOOM_TOP_N if top_n is None else top_n
    top = by_strike["net"].abs().sort_values(ascending=False).index[:top_n]
    ys = [last] + [to_px(float(k), ctx) for k in top]
    ys += [to_px(v, ctx) for v in (flip, call_wall, put_wall, magnet[0]) if not np.isnan(v)]
    y_lo, y_hi = min(ys), max(ys)
    span = y_hi - y_lo
    min_span = last * ZOOM_MIN_SPAN
    if span < min_span:
        mid = (y_lo + y_hi) / 2
        y_lo, y_hi, span = mid - min_span / 2, mid + min_span / 2, min_span
    pad = span * ZOOM_PAD
    return y_lo - pad, y_hi + pad


def make_chart(vp, gex, ctx, label, exps, layout=None, zoom=None):
    """
    layout: "panel" (prezzo in un pannello a sinistra, stessa scala), "overlay" (prezzo,
    volume profile e GEX sovrapposti nello stesso riquadro) o "profile" (solo profilo + GEX).
    Default: CHART_LAYOUT, oppure "profile" se SHOW_PRICE_PANEL e' False.
    zoom: None (profilo intero) oppure dict con lo, hi (finestra di prezzo, vedi zoom_window)
    e facoltativi renorm (profilo normalizzato nella finestra, default ZOOM_RENORM), top_n
    (barre GEX etichettate con strike e valore, default ZOOM_TOP_N) e price_sessions
    (sedute nel pannello del prezzo, default ZOOM_PRICE_SESSIONS).
    """
    edges, vol, poc, val, vah = vp
    by_strike, flip, call_wall, put_wall, magnet, regime = gex
    basis = ctx["basis"]
    name, under = ctx["name"], ctx["under"]

    price = ctx.get("price")
    if zoom:
        z_lo, z_hi = sorted((float(zoom["lo"]), float(zoom["hi"])))
        z_renorm = zoom.get("renorm", ZOOM_RENORM)
        z_top = int(zoom.get("top_n", ZOOM_TOP_N))
        if price is not None:
            price = price.tail(int(zoom.get("price_sessions", ZOOM_PRICE_SESSIONS)))
    layout = layout or (CHART_LAYOUT if SHOW_PRICE_PANEL else "profile")
    if price is None or len(price) < 2:
        layout = "profile"
    overlay = layout == "overlay"

    axp = None
    if layout == "panel":
        fig, (axp, ax) = plt.subplots(1, 2, sharey=True, figsize=(19, 11),
                                      gridspec_kw=dict(width_ratios=[1.1, 1.0], wspace=0.03))
        fig.subplots_adjust(left=0.055, right=0.80, top=0.89, bottom=0.15)
        ax.tick_params(labelleft=False)
    elif overlay:
        fig, ax = plt.subplots(figsize=(17, 11))
        fig.subplots_adjust(left=0.06, right=0.78, top=0.89, bottom=0.15)
    else:
        fig, ax = plt.subplots(figsize=(13, 11))
        fig.subplots_adjust(left=0.08, right=0.74, top=0.89, bottom=0.15)

    # --- Volume profile (overlay: barre piu' leggere, ancorate a sinistra, larghe al massimo
    #     VP_OVERLAY_WIDTH del grafico)
    mids = (edges[:-1] + edges[1:]) / 2
    row_h = edges[1] - edges[0]
    vref = vol.max()
    norm_txt = "Normalized volume"
    if zoom and z_renorm:
        win = (edges[1:] > z_lo) & (edges[:-1] < z_hi)
        if win.any() and vol[win].max() > 0:
            vref = vol[win].max()
            norm_txt = "Volume normalized to the zoom window"
    vnorm = vol / vref
    in_va = (mids >= val) & (mids <= vah)
    a_out, a_in = (0.18, 0.35) if overlay else (0.25, 0.50)
    ax.barh(mids[~in_va], vnorm[~in_va], height=row_h * 0.9, color="steelblue", alpha=a_out)
    ax.barh(mids[in_va], vnorm[in_va], height=row_h * 0.9, color="steelblue", alpha=a_in)
    n_s = ctx["vp_days"]
    vp_txt = f"{norm_txt} ({n_s} session{'s' if n_s != 1 else ''}, {ctx['vp_src']}, {VP_ROWS} rows)"
    ax.set_ylabel(f"{name} price") if axp is None else axp.set_ylabel(f"{name} price")
    clusters = ctx.get("clusters") or []
    if overlay:
        x_max, x_br = 1 / VP_OVERLAY_WIDTH, 1.04
        ax.set_xlim(0, x_max)
        ax.set_xticks([])
        ax.axhspan(val, vah, color="steelblue", alpha=0.05, linewidth=0)
    else:
        x_max, x_br = (1.2 if clusters else 1.05), 1.08
        ax.set_xlim(0, x_max)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xlabel(vp_txt)
    if axp is not None:
        axp.axhspan(val, vah, color="steelblue", alpha=0.07, linewidth=0)  # value area sul prezzo

    # --- Cluster di volume: banda leggera sul profilo (barre ed etichette dopo il GEX, sopra le barre)
    for i, c in enumerate(clusters):
        col = VP_CLUSTER_COLORS[i % len(VP_CLUSTER_COLORS)]
        ax.axhspan(c["va_low"], c["va_high"], xmin=0, xmax=1.0 / x_max, color=col, alpha=0.08,
                   linewidth=0)

    # --- GEX (asse x superiore). Overlay: barre centrate nel grafico, larghe al massimo
    #     GEX_OVERLAY_WIDTH della larghezza complessiva (meta' per lato)
    ax2 = ax.twiny()
    strikes_px = to_px(by_strike.index.values, ctx)
    div, unit = gex_unit(by_strike["net"].values)
    g = by_strike["net"].values / div
    g_in = g[(strikes_px >= z_lo) & (strikes_px <= z_hi)] if zoom else g  # zoom: scala sulla finestra
    gmax = np.abs(g_in).max() if len(g_in) and np.abs(g_in).max() > 0 else 1.0
    step = np.median(np.diff(by_strike.index.values)) if len(by_strike) > 1 else row_h
    colors = np.where(g >= 0, "green", "red")
    edgecolors = np.where(g >= 0, "darkgreen", "darkred")
    # zoom: piu' spazio ai lati per le etichette con strike e valore
    half = gmax / GEX_OVERLAY_WIDTH if overlay else gmax * (1.7 if zoom else 1.25)
    ax2.set_xlim(-half, half)                     # zero al centro del grafico
    ax2.barh(strikes_px, g, height=step * 0.7, color=colors, alpha=GEX_BAR_ALPHA,
             edgecolor=edgecolors, linewidth=0.6)
    ax2.axvline(0, color="gray", linewidth=0.8, alpha=0.6 if overlay else 1.0)
    ax2.set_xlabel(f"{under} net GEX ($ {unit} per 1% move)")

    # Cluster: barra colorata fra le code, triangolo sul POC locale, etichetta con la quota.
    # Disegnati su ax2 (stesso asse y, sopra le barre GEX) con x in frazione dell'asse.
    trc = ax2.get_yaxis_transform()
    xf = x_br / x_max
    for i, c in enumerate(clusters):
        col = VP_CLUSTER_COLORS[i % len(VP_CLUSTER_COLORS)]
        c_lo, c_hi = c["va_low"], c["va_high"]
        if zoom:  # nello zoom: solo la parte visibile; numerazione uguale al grafico intero
            if c_hi < z_lo or c_lo > z_hi:
                continue
            c_lo, c_hi = max(c_lo, z_lo), min(c_hi, z_hi)
        ax2.plot([xf, xf], [c_lo, c_hi], transform=trc, color=col, linewidth=3.5,
                 solid_capstyle="butt")
        if c_lo <= c["poc"] <= c_hi:
            ax2.plot([xf], [c["poc"]], transform=trc, marker="<", color=col, markersize=6)
        ax2.text(xf + 0.012, (c_lo + c_hi) / 2, f"C{i + 1} {c['volume_share'] * 100:.0f}%",
                 transform=trc, fontsize=7.5, color=col, fontweight="bold", va="center", ha="left",
                 bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=0.3))

    if zoom:
        # Zoom: i top N strike per |net GEX| dentro la finestra, con strike e valore accanto
        # alla barra (tutti, anche se vicini: le barre adiacenti hanno gia' righe separate)
        vis = by_strike[(strikes_px >= z_lo) & (strikes_px <= z_hi)]
        for k in vis["net"].abs().sort_values(ascending=False).index[:z_top]:
            v = by_strike.loc[k, "net"] / div
            ks = (f"{k:.0f} | {to_px(k, ctx):.0f}" if ctx["is_future"] else fmt_strike(k))
            c = "darkgreen" if v >= 0 else "darkred"
            ax2.text(v + (1 if v >= 0 else -1) * gmax * 0.02, to_px(k, ctx), f"{ks}   {v:+.2f}",
                     fontsize=7.5, ha="left" if v >= 0 else "right", va="center", color=c,
                     fontweight="bold",
                     bbox=dict(facecolor="white", edgecolor="none", alpha=0.7, pad=0.4))
    else:
        # Etichette sugli strike con |GEX| maggiore (scarta quelle troppo vicine fra loro)
        y_span = (max(edges[-1], strikes_px.max()) - min(edges[0], strikes_px.min())
                  if len(strikes_px) else edges[-1] - edges[0])
        min_gap = y_span * 0.02
        top = []
        for k in by_strike["net"].abs().sort_values(ascending=False).index:
            if all(abs(k - t) >= min_gap for t in top):
                top.append(k)
            if len(top) == TOP_N_STRIKES:
                break
        for k in top:
            v = by_strike.loc[k, "net"] / div
            txt = (f"{k:.0f} | {to_px(k, ctx):.0f}" if ctx["is_future"] else fmt_strike(k))
            c = "darkgreen" if v >= 0 else "darkred"
            ax2.text(v + np.sign(v) * gmax * 0.02, to_px(k, ctx), txt, fontsize=7.5,
                     ha="left" if v >= 0 else "right", va="center", color=c,
                     bbox=dict(facecolor="white", edgecolor="none", alpha=0.6, pad=0.5) if overlay else None)

    # --- Prezzo. Overlay: asse creato per ultimo, cosi' la linea resta sopra le barre
    if overlay:
        axp = ax.twiny()
        _plot_price(axp, price, ctx["last"])
        axp.xaxis.set_ticks_position("bottom")
        axp.xaxis.set_label_position("bottom")
        axp.set_xlabel(f"{name} daily price ({len(price)} sessions)  |  {vp_txt}", fontsize=9)
    elif axp is not None:
        _plot_price(axp, price, ctx["last"])
        axp.set_xlabel(f"{name} daily price ({len(price)} sessions)")

    # --- Range verticale
    if zoom:
        y_lo, y_hi, pad = z_lo, z_hi, 0.0
    else:
        y_lo = min(edges[0], strikes_px.min() if len(strikes_px) else edges[0])
        y_hi = max(edges[-1], strikes_px.max() if len(strikes_px) else edges[-1])
        if axp is not None:  # il pannello del prezzo deve restare tutto visibile (anche l'ultimo prezzo)
            y_lo = min(y_lo, float(price["Low"].min()), ctx["last"])
            y_hi = max(y_hi, float(price["High"].max()), ctx["last"])
        pad = (y_hi - y_lo) * 0.02
    ax.set_ylim(y_lo - pad, y_hi + pad)

    # --- Livelli
    levels = [
        (f"Last {name} {ctx['last']:.2f}", ctx["last"], "black", "-", 2.0),
        (f"POC {poc:.2f}", poc, "darkorange", "-", 2.0),
        (f"VAH {vah:.2f}", vah, "dimgray", "--", 1.2),
        (f"VAL {val:.2f}", val, "dimgray", "--", 1.2),
    ]
    if not np.isnan(flip):
        flip_txt = (f"{under} {flip:.0f} | {name} {to_px(flip, ctx):.0f}" if ctx["is_future"]
                    else f"{flip:.2f}")
        levels.append((f"Gamma flip {flip_txt}", to_px(flip, ctx), "purple", "--", 2.0))
    if not np.isnan(call_wall):
        levels.append((f"Call wall {fmt_level(call_wall, ctx)}",
                       to_px(call_wall, ctx), "green", ":", 2.2))
    if not np.isnan(put_wall):
        levels.append((f"Put wall {fmt_level(put_wall, ctx)}",
                       to_px(put_wall, ctx), "red", ":", 2.2))
    mk, msign = magnet
    if not np.isnan(mk):
        tag = "+, pin" if msign > 0 else "-, accelerator"
        levels.append((f"Gamma magnet ({tag}) {fmt_level(mk, ctx)}",
                       to_px(mk, ctx), "darkgreen" if msign > 0 else "darkred", "-.", 2.6))

    for _, y, c, ls, lw in levels:
        if overlay:
            axp.axhline(y, color=c, linestyle=ls, linewidth=lw * 0.8, alpha=0.75)
            continue
        ax.axhline(y, color=c, linestyle=ls, linewidth=lw, alpha=0.9)
        if axp is not None:  # stessi livelli, piu' leggeri, anche sul pannello del prezzo
            axp.axhline(y, color=c, linestyle=ls, linewidth=lw * 0.6, alpha=0.6)

    if zoom:
        # livelli fuori dalla finestra: etichetta sul bordo con la direzione, senza linea
        zl = []
        for txt, y, c, ls, lw in levels:
            if y > y_hi:
                zl.append((f"▲ {txt}", y_hi, c, ls, lw))
            elif y < y_lo:
                zl.append((f"▼ {txt}", y_lo, c, ls, lw))
            else:
                zl.append((txt, y, c, ls, lw))
        levels = zl
    ys = [l[1] for l in levels]
    ylab = _spread_labels(ys, (y_hi - y_lo + 2 * pad) * 0.032)
    if zoom and len(ylab) and ylab.max() > y_hi:  # etichette spinte oltre il bordo alto: scala in giu'
        ylab = ylab - (ylab.max() - y_hi)
    tr = ax.get_yaxis_transform()
    for (txt, y, c, _, _), yl in zip(levels, ylab):
        ax.annotate(txt, xy=(1.0, y), xycoords=tr, xytext=(1.02, yl), textcoords=tr,
                    fontsize=9, color=c, va="center", annotation_clip=False,
                    bbox=dict(facecolor="white", edgecolor=c, alpha=0.85),
                    arrowprops=dict(arrowstyle="-", color=c, lw=0.8))

    # --- Legenda
    handles = [
        mpatches.Patch(color="steelblue", alpha=0.5, label="Volume profile (value area)"),
        mpatches.Patch(color="steelblue", alpha=0.25, label="Volume profile (outside VA)"),
        mpatches.Patch(facecolor="green", edgecolor="darkgreen", alpha=GEX_BAR_ALPHA, label="Net GEX > 0"),
        mpatches.Patch(facecolor="red", edgecolor="darkred", alpha=GEX_BAR_ALPHA, label="Net GEX < 0"),
    ]
    if clusters:
        c_lo, c_hi = ctx.get("cluster_pcts", (VP_CLUSTER_LOWER, VP_CLUSTER_UPPER))
        handles.append(plt.Line2D([], [], color=VP_CLUSTER_COLORS[0], linewidth=3.5,
                                  label=f"Volume clusters ({c_lo:.0%}-{c_hi:.0%} of each, "
                                        f"< = local POC)"))
    if overlay:
        handles.insert(0, plt.Line2D([], [], color="black", linewidth=1.2, label=f"{name} daily price"))
        fig.legend(handles=handles, loc="lower right", bbox_to_anchor=(0.99, 0.015), fontsize=9)
    elif zoom:
        # zoom: legenda fuori dal riquadro, in basso a destra, per non coprire le etichette GEX
        fig.legend(handles=handles, loc="lower right", bbox_to_anchor=(0.99, 0.005), fontsize=8.5,
                   ncol=3 if layout == "panel" else 1)
    else:
        # con i cluster la legenda si sposta a sinistra delle loro barre
        ax.legend(handles=handles, loc="lower right", fontsize=9,
                  bbox_to_anchor=((x_br / x_max) - 0.02, 0.0) if clusters else None)

    # --- Titolo e riquadro informativo
    exp_txt = ", ".join(e.strftime("%b %d") for e in exps)
    gex_name = f"{under} GEX" if ctx["is_future"] else "GEX"
    title = (f"{name} - {ctx['vp_days']}-session Volume Profile + {gex_name} ({label})\n"
             f"Expiries: {exp_txt}   |   {ctx['now'].strftime('%Y-%m-%d %H:%M')} ET")
    if zoom:
        title = (f"{name} - ZOOM {y_lo:.2f} - {y_hi:.2f}  |  {ctx['vp_days']}-session Volume Profile + "
                 f"{gex_name} ({label})\nExpiries: {exp_txt}   |   {ctx['now'].strftime('%Y-%m-%d %H:%M')} ET"
                 f"   |   labels: top {z_top} strikes by |net GEX| ($ {unit}/1%)")
    if layout != "panel":
        ax.set_title(title, fontsize=12, pad=38)
    else:
        fig.suptitle(title, fontsize=13, y=0.975)
    if ctx["is_future"]:
        line2 = (f"Basis {name}-{under}: {basis:+.2f}, {name}/{under} {ctx.get('ratio', 1.0):.5f} "
                 f"({ctx['basis_src']})\n")
        series = f"{ctx['vp_ticker']} continuous, unadjusted  |  Strike labels: {under} | {name}"
    else:
        line2 = ""
        series = f"{ctx['vp_ticker']}  |  Spot: {ctx['spot_src']}"
    info = (f"Market state: {ctx['state']}  |  Reference expiry: {ctx['ref_date'].strftime('%Y-%m-%d')}  |  "
            f"{under} spot used for GEX: {ctx['spot']:.2f}"
            + (f" ({ctx['spot_src']})" if ctx["is_future"] else "") + "\n"
            + line2
            + f"Total net GEX: {by_strike['net'].sum() / div:+.2f} $ {unit}/1%  |  Gamma regime: {regime}  |  "
            f"Magnet window: +/-{ctx['magnet_window'] * 100:g}% of spot\n"
            f"Price series: {series}")
    fig.text(0.055 if axp is not None else 0.08, 0.02, info, fontsize=8.5, family="monospace",
             va="bottom")
    if ctx.get("roll_short"):
        # piu' spazio in basso e avviso breve sopra le note (il testo completo e' nella didascalia/app)
        fig.subplots_adjust(bottom=0.175)
        fig.text(0.055 if axp is not None else 0.08, 0.085, "\u26a0 " + ctx["roll_short"], fontsize=9.5,
                 color="darkred", fontweight="bold", va="bottom")
    return fig


# =============================
#  ANALISI DI UNO STRUMENTO
# =============================
def _third_friday(y, m):
    d = date(y, m, 15)
    return d + timedelta(days=(4 - d.weekday()) % 7)


def _cash_ratios(fut_1m, idx_1m):
    """Rapporto future/indice sui minuti comuni della seduta cash (09:30-16:00 ET)."""
    if fut_1m is None or idx_1m is None or fut_1m.empty or idx_1m.empty:
        return pd.Series(dtype=float)
    common = fut_1m.index.intersection(idx_1m.index)
    common = common[(common.time >= SESSION_OPEN) & (common.time < SESSION_CLOSE)]
    if not len(common):
        return pd.Series(dtype=float)
    r = fut_1m.loc[common, "Close"] / idx_1m.loc[common, "Close"]
    return r[np.isfinite(r) & (r > 0)]


def roll_check(inst, fut_1m, ratios, state, last_session, now_et):
    """
    Avviso sul roll del contratto continuo (ES=F, NQ=F), dai dati e dal calendario:
      - salto del rapporto future/indice fra le sedute degli ultimi giorni (mediana
        dei minuti cash di ciascuna seduta) oltre ROLL_JUMP_PCT: Yahoo ha cambiato contratto;
      - fuori seduta: salto oltre ROLL_JUMP_PCT fra due barre da 1 minuto del future
        dopo la chiusura delle 16:00 usata per il basis (possibile cambio di contratto
        dopo la chiusura: il basis mescolerebbe due contratti);
      - settimana del roll (ROLL_WINDOW_DAYS prima della scadenza trimestrale).
    Restituisce (testo completo, testo breve per il grafico); ("", "") se nulla da segnalare.
    """
    name = inst["name"]
    msgs = []
    if len(ratios):
        by_day = ratios.groupby(ratios.index.date).median()
        jumps = by_day.pct_change().abs()
        hit = jumps[jumps > ROLL_JUMP_PCT]
        if len(hit):
            d = hit.index[-1]
            msgs.append((f"{inst['vp_ticker']} changed contract around {d:%b %d} "
                         f"(future/{inst['under']} ratio jumped {jumps[d]:.2%}): volume profile sessions "
                         f"before that date are on the previous contract",
                         f"Contract roll on {d:%b %d}: profile before it is on the previous contract"))
    if state != "cash session open" and fut_1m is not None and not fut_1m.empty:
        close_ts = datetime.combine(last_session, SESSION_CLOSE, tzinfo=ET)
        after = fut_1m[fut_1m.index >= close_ts - timedelta(minutes=1)]["Close"]
        if len(after) > 1:
            j = after.pct_change().abs()
            if j.max() > ROLL_JUMP_PCT:
                msgs.append((f"{inst['vp_ticker']} jumped {j.max():.2%} in one minute at "
                             f"{j.idxmax():%b %d %H:%M} ET, after the close used for the basis: if it is a "
                             f"contract switch, GEX levels are off by the roll gap",
                             f"Possible contract switch after the close ({j.max():.2%} at "
                             f"{j.idxmax():%H:%M}): GEX levels may be off"))
    if not msgs:
        today = now_et.date()
        for y, m in ((today.year, mm) for mm in (3, 6, 9, 12)):
            exp = _third_friday(y, m)
            if exp - timedelta(days=ROLL_WINDOW_DAYS) <= today <= exp:
                msgs.append((f"Roll week ({name} {exp:%b %d} expiry): Yahoo may switch {inst['vp_ticker']} "
                             f"to the next contract; check the basis",
                             f"Roll week ({exp:%b %d} expiry): {inst['vp_ticker']} may switch contract, "
                             f"check the basis"))
                break
    return "  |  ".join(m[0] for m in msgs), (msgs[0][1] if msgs else "")


def spot_and_basis(inst, daily, state, last_session, now_et=None):
    """
    Future: rapporto future/indice F/S misurato nello STESSO minuto e spot dell'indice.
      - In seduta cash: F/S sull'ultimo minuto comune delle barre da 1 minuto di future
        e indice (yfinance), cosi' un ritardo dei dati del future non entra nel basis;
        spot = indice live (Massive, poi yfinance). Senza minuti comuni: future e indice
        live (possono non essere dello stesso istante; lo dice basis_src).
      - Fuori seduta: chiusure delle 16:00 di future e indice dell'ultima seduta;
        spot = future live / (F/S).
    I livelli dell'indice vanno sul future con to_px: K * F/S. basis = F - S allo spot attuale.
    Azioni/ETF: nessun basis, spot = ultimo prezzo (anche pre/after market).
    """
    now_et = now_et or datetime.now(ET)
    intr = load_intraday(inst["vp_ticker"])
    last = float(intr["Close"].iloc[-1]) if not intr.empty else float(daily["Close"].iloc[-1])

    if not inst["is_future"]:
        return dict(last=last, basis=0.0, ratio=1.0, spot=last, roll_warning="", roll_short="",
                    spot_src="last trade incl. extended hours", basis_src="")

    try:
        idx_1m = load_intraday(inst["under_yf"])
    except Exception as e:
        print(f"[basis {inst['name']}] barre 1m di {inst['under_yf']} non disponibili ({e})")
        idx_1m = pd.DataFrame()
    ratios = _cash_ratios(intr, idx_1m)
    roll_warning, roll_short = roll_check(inst, intr, ratios, state, last_session, now_et)

    if state == "cash session open":
        live = massive_index_live(inst["opt_underlying"])
        src = "Massive"
        if np.isnan(live):
            live, src = load_live_yf(inst["under_yf"]), "yfinance"
        today_r = ratios[ratios.index.date == now_et.date()]
        if len(today_r):
            t = today_r.index[-1]
            ratio = float(today_r.iloc[-1])
            basis_src = f"{inst['name']} and {inst['under']} 1-min closes of {t:%H:%M} ET (same minute)"
        else:
            ratio = last / live
            basis_src = f"live {inst['name']} and {inst['under']} (not the same minute)"
        return dict(last=last, ratio=ratio, basis=live * (ratio - 1), spot=live,
                    spot_src=f"{inst['under']} live {src}", basis_src=basis_src,
                    roll_warning=roll_warning, roll_short=roll_short)

    close16 = np.nan
    if not intr.empty:
        sub = intr[(intr.index.date == last_session) & (intr.index.time < SESSION_CLOSE)]
        if not sub.empty:
            close16 = float(sub["Close"].iloc[-1])
    if np.isnan(close16):
        close16 = float(daily.loc[pd.Timestamp(last_session), "Close"])
    under_close = float(load_daily(inst["under_yf"]).loc[pd.Timestamp(last_session), "Close"])
    ratio = close16 / under_close
    spot = last / ratio
    return dict(last=last, ratio=ratio, basis=last - spot, spot=spot,
                spot_src=f"{inst['under']} implied from live {inst['name']}",
                basis_src=f"4:00 pm closes of {last_session:%Y-%m-%d}",
                roll_warning=roll_warning, roll_short=roll_short)


def analyze(inst, now=None, vp_days=None, n_exp_long=None, exp_days_long=None, layout=None,
            vp_bars=None, cluster_params=None, zoom_charts=None):
    """
    Analizza uno strumento e restituisce un dizionario con:
      state, ref_date, last_session, vp (edges, vol, poc, val, vah), vp_src, sessions,
      clusters (tutti i cluster di volume), clusters_shown (quelli in grafico e messaggio),
      px (last, basis, spot, ...), exps_all e charts: una voce per grafico con
      label, tag, exps, fig, by_strike, flip, call_wall, put_wall, magnet, regime,
      unit (div, nome) e caption (testo riassuntivo in inglese).
    Secondo grafico: se exp_days_long e' indicato, tutte le scadenze entro quei giorni
    di calendario dalla scadenza di riferimento (max MAX_EXP_DAYS); altrimenti le prime
    n_exp_long scadenze (7 di default).
    vp_bars: "auto" | "mixed" | "daily" (default VP_BARS).
    cluster_params: dict opzionale con prominence, smooth, min_dist, lower, upper
    (vedi detect_volume_clusters) e min_share (soglia per grafico e messaggio).
    zoom_charts (default ZOOM_CHARTS): aggiunge in coda a charts un grafico zoom sulla zona
    GEX per ogni grafico (tag "<tag>_zoom", chiave zoom con la finestra lo/hi).
    render_chart(res, ch, zoom=...) ridisegna un grafico con un'altra finestra.
    Le figure matplotlib restano aperte: chi chiama le chiude con plt.close().
    """
    now = now or datetime.now(ET)
    vp_days = int(min(max(vp_days or VP_DAYS, VP_MIN_DAYS), VP_MAX_DAYS))
    n_long = int(n_exp_long or N_EXP_LONG)
    days_long = min(int(exp_days_long), MAX_EXP_DAYS) if exp_days_long else None
    if days_long:
        # la ricerca deve coprire sia la finestra richiesta sia la scadenza piu' prossima
        inst = dict(inst, exp_search_days=max(inst["exp_search_days"], days_long))
    elif n_long > N_EXP_LONG:
        # con piu' scadenze serve una finestra di ricerca piu' ampia (stessa proporzione)
        inst = dict(inst, exp_search_days=int(np.ceil(inst["exp_search_days"] * n_long / N_EXP_LONG)))
    state, ref_date, last_session = market_context(now)
    name = inst["name"]

    daily, sessions, vp, vp_src = volume_profile_for(inst, vp_days, vp_bars)
    edges, vol, poc, val, vah = vp
    cp = dict(cluster_params or {})
    min_share = cp.pop("min_share", None)
    clusters = detect_volume_clusters(edges, vol, **cp)
    shown = main_clusters(clusters, min_share)
    px = spot_and_basis(inst, daily, state, last_session, now)

    chain = prepare_chain(fetch_chain(inst, px["spot"], ref_date), inst, now)
    exps_all = sorted(chain["expiration"].unique())
    if not exps_all:
        raise RuntimeError("no expiries with open interest in the search window")

    ctx = dict(now=now, state=state, ref_date=ref_date, vp_src=vp_src, vp_days=vp_days, **px,
               name=name, under=inst["under"], is_future=inst["is_future"],
               vp_ticker=inst["vp_ticker"],
               price=daily.loc[sessions, ["Open", "High", "Low", "Close"]],
               clusters=shown,
               cluster_pcts=(cp.get("lower", VP_CLUSTER_LOWER), cp.get("upper", VP_CLUSTER_UPPER)))
    cluster_txt = "".join(
        f"C{i + 1} {c['va_low']:.2f} - {c['va_high']:.2f} (POC {c['poc']:.2f}, "
        f"{c['volume_share'] * 100:.0f}%)\n" for i, c in enumerate(shown))
    basis = px["basis"]

    nearest_dte = trading_days_between(ref_date, exps_all[0])
    configs = [
        (f"nearest expiry, {nearest_dte}DTE", N_EXP_SHORT, False, inst["magnet_short"], "nearest"),
        (None, n_long, True, inst["magnet_long"], f"{days_long}d" if days_long else f"{n_long}exp"),
    ]
    charts = []
    for label, n, weighted, mwin, tag in configs:
        ctx["magnet_window"] = mwin
        if label is None and days_long:
            # tutte le scadenze entro days_long giorni; almeno la piu' prossima
            exps = [e for e in exps_all if (e - ref_date).days <= days_long] or exps_all[:1]
            label = f"expiries within {days_long} days ({len(exps)}), weight 1/sqrt(DTE+1)"
        else:
            exps = exps_all[:n]
            if label is None:  # grafico multi-scadenza: numero reale di scadenze trovate
                label = f"{len(exps)} expiries, weight 1/sqrt(DTE+1)"
        sub = chain[chain["expiration"].isin(exps)]
        gex = compute_gex(sub, px["spot"], now, ref_date, weighted, mwin, inst["strike_pct"])
        by_strike, flip, cw, pw, magnet, regime = gex
        fig = make_chart(vp, gex, ctx, label, exps, layout)

        def fmt(x):
            return "n/a" if np.isnan(x) else fmt_level(x, ctx)
        div, unit = gex_unit(by_strike["net"].values)
        caption = (f"{name} - {vp_days}d VP + {inst['under']} GEX ({label})\n"
                   f"Expiries: {', '.join(e.strftime('%b %d') for e in exps)}\n"
                   f"{name} {px['last']:.2f}"
                   + (f" | basis {basis:+.2f}" if inst["is_future"] else "") + "\n"
                   + (f"WARNING: possible {name} contract roll, see the chart\n"
                      if px.get("roll_warning") else "")
                   + f"POC {poc:.2f} | VA {val:.2f} - {vah:.2f}\n"
                   + (f"Volume clusters:\n{cluster_txt}" if cluster_txt else "")
                   + f"Gamma flip: {fmt(flip)}\n"
                   f"Call wall: {fmt(cw)}\n"
                   f"Put wall: {fmt(pw)}\n"
                   f"Gamma magnet ({'+' if magnet[1] > 0 else '-'}): {fmt(magnet[0])}\n"
                   f"Gamma regime: {regime}\n"
                   f"Total net GEX: {by_strike['net'].sum() / div:+.2f} $ {unit}/1%")
        charts.append(dict(label=label, tag=tag, exps=exps, fig=fig, by_strike=by_strike,
                           flip=flip, call_wall=cw, put_wall=pw, magnet=magnet, regime=regime,
                           unit=(div, unit), caption=caption, magnet_window=mwin, zoom=None))

    res = dict(state=state, ref_date=ref_date, last_session=last_session, vp=vp,
               vp_src=vp_src, sessions=sessions, px=px, exps_all=exps_all,
               clusters=clusters, clusters_shown=shown,
               charts=charts, ctx=ctx, layout=layout)

    # Grafici zoom sulla zona GEX, in coda alla lista (chi usa solo charts[0] e charts[1]
    # non cambia comportamento; chi scorre tutta la lista li invia anche su Telegram)
    if ZOOM_CHARTS if zoom_charts is None else zoom_charts:
        for ch in list(charts):
            lo, hi = zoom_window(chart_gex(ch), ctx)
            zch = dict(ch, tag=f"{ch['tag']}_zoom", zoom=dict(lo=lo, hi=hi))
            zch["fig"] = render_chart(res, zch)
            zch["caption"] = (f"{name} - ZOOM {lo:.2f} - {hi:.2f} ({ch['label']})\n"
                              f"Top {ZOOM_TOP_N} strikes by |net GEX| labelled with their value "
                              f"($ {ch['unit'][1]}/1%)")
            charts.append(zch)
    return res


def chart_gex(ch):
    """Tupla GEX (by_strike, flip, call_wall, put_wall, magnet, regime) di un grafico."""
    return ch["by_strike"], ch["flip"], ch["call_wall"], ch["put_wall"], ch["magnet"], ch["regime"]


def wall_warnings(ch, ctx):
    """
    Avvisi quando un wall non si presta alla lettura abituale (call wall = resistenza,
    put wall = supporto): wall dal lato opposto dello spot, oppure net GEX di segno
    contrario sullo stesso strike.
    """
    spot = ctx["spot"]
    div, unit = ch["unit"]
    out = []
    for label, k, side, role in (("Call wall", ch["call_wall"], 1, "resistance"),
                                 ("Put wall", ch["put_wall"], -1, "support")):
        if np.isnan(k):
            continue
        net = float(ch["by_strike"].loc[k, "net"])
        why = []
        if (k - spot) * side < 0:
            why.append(f"is {'below' if side > 0 else 'above'} the current price")
        if net * side < 0:
            why.append(f"has {'negative' if side > 0 else 'positive'} net GEX "
                       f"({net / div:+.2f} {unit} USD/1%)")
        if why:
            out.append(f"{label} ({fmt_level(k, ctx)}) {' and '.join(why)}: "
                       f"do not read it as plain {role}.")
    return out


def render_chart(res, ch, layout=None, zoom="same"):
    """
    Ridisegna un grafico dai risultati di analyze() senza riscaricare nulla (per lo zoom
    nell'app). zoom: "same" usa quello del grafico, None il profilo intero, oppure un dict
    come in make_chart.
    """
    ctx = dict(res["ctx"], magnet_window=ch["magnet_window"])
    z = ch.get("zoom") if zoom == "same" else zoom
    return make_chart(res["vp"], chart_gex(ch), ctx, ch["label"], ch["exps"],
                      layout or res.get("layout"), zoom=z)
