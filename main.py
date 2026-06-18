"""
╔══════════════════════════════════════════════════════════════════╗
║         MISSION 200 — Auto-Compounding Intraday Bot              ║
║         Broker  : Angel One SmartAPI                             ║
║         Framework: Streamlit                                     ║
║         Author  : Jitendra Kumar Saini                           ║
╚══════════════════════════════════════════════════════════════════╝

SETUP INSTRUCTIONS (Replit Secrets):
  ANGEL_API_KEY       → Your Angel One API Key
  ANGEL_CLIENT_ID     → Your Client ID (e.g. A12345)
  ANGEL_PASSWORD      → Your login password
  ANGEL_TOTP_SECRET   → Your TOTP secret key (from Angel One QR)
  TELEGRAM_BOT_TOKEN  → Your Telegram Bot Token
  TELEGRAM_CHAT_ID    → Your Telegram Chat ID
"""

# ─────────────────────────── IMPORTS ────────────────────────────────────────
import streamlit as st
import os, json, time, threading, asyncio, logging
from datetime import datetime, date
from zoneinfo import ZoneInfo
import pyotp
import pandas as pd
import pandas_ta as ta
import numpy as np
import requests
from textblob import TextBlob
import yfinance as yf
from SmartApi import SmartConnect
from SmartApi.smartWebSocketV2 import SmartWebSocketV2

# ─────────────────────────── CONFIG ─────────────────────────────────────────
IST = ZoneInfo("Asia/Kolkata")
TOKEN_FILE = "token.json"
TRADE_LOG_FILE = "trade_log.json"

# Stocks to trade (NSE — highly liquid)
WATCHLIST = {
    "RELIANCE": {"token": "2885",  "exchange": "NSE", "lotsize": 1},
    "SBIN":     {"token": "3045",  "exchange": "NSE", "lotsize": 1},
    "INFY":     {"token": "1594",  "exchange": "NSE", "lotsize": 1},
    "HDFCBANK": {"token": "1333",  "exchange": "NSE", "lotsize": 1},
    "TCS":      {"token": "11536", "exchange": "NSE", "lotsize": 1},
}

VIX_UPPER_LIMIT   = 22.0   # Halt trading above this
VIX_LOWER_LIMIT   = 11.0   # Halt trading below this
SIGNAL_THRESHOLD  = 8      # Minimum indicators that must agree
RISK_PER_TRADE    = 0.01   # 1% of capital per trade
DAILY_TARGET_PCT  = 0.02   # 2% daily profit target
MAX_LOSS_PCT      = 0.01   # 1% max daily loss (kill switch)
SQUAREOFF_TIME    = (15, 14, 59)  # HH, MM, SS in IST
API_RATE_LIMIT    = 0.35   # Sleep between API calls (max ~3/sec)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("Mission200")

# ─────────────────────────── ENV VARIABLES ───────────────────────────────────
def get_env(key: str) -> str:
    val = os.environ.get(key, "")
    if not val:
        st.error(f"❌ Missing secret: **{key}** — Add it to Replit Secrets!")
    return val

# ─────────────────────────── TOKEN CACHE ─────────────────────────────────────
def load_cached_token() -> dict | None:
    """Load today's token from file if it exists and is from today."""
    if not os.path.exists(TOKEN_FILE):
        return None
    try:
        with open(TOKEN_FILE, "r") as f:
            data = json.load(f)
        saved_date = data.get("date", "")
        if saved_date == str(date.today()):
            return data
    except Exception:
        pass
    return None

def save_token(jwt_token: str, feed_token: str, refresh_token: str):
    """Cache auth tokens with today's date."""
    with open(TOKEN_FILE, "w") as f:
        json.dump({
            "date": str(date.today()),
            "jwt_token": jwt_token,
            "feed_token": feed_token,
            "refresh_token": refresh_token
        }, f)

# ─────────────────────────── ANGEL ONE LOGIN ─────────────────────────────────
@st.cache_resource(show_spinner="🔐 Connecting to Angel One...")
def get_smart_connect() -> tuple[SmartConnect, str, str]:
    """
    Returns (SmartConnect obj, feed_token, jwt_token).
    Uses cached token if available (same day). Otherwise does fresh login.
    """
    api_key      = get_env("ANGEL_API_KEY")
    client_id    = get_env("ANGEL_CLIENT_ID")
    password     = get_env("ANGEL_PASSWORD")
    totp_secret  = get_env("ANGEL_TOTP_SECRET")

    smart = SmartConnect(api_key=api_key)

    cached = load_cached_token()
    if cached:
        logger.info("✅ Using cached token from today.")
        smart.setSessionExpiryHook(lambda: None)
        # Inject tokens back manually
        smart._access_token   = cached["jwt_token"]
        smart._refresh_token  = cached["refresh_token"]
        smart._feed_token     = cached["feed_token"]
        return smart, cached["feed_token"], cached["jwt_token"]

    # Fresh login
    totp_code = pyotp.TOTP(totp_secret).now()
    data = smart.generateSession(client_id, password, totp_code)
    time.sleep(API_RATE_LIMIT)

    if not data or data.get("status") is False:
        raise ConnectionError(f"Login failed: {data.get('message', 'Unknown error')}")

    jwt_token     = data["data"]["jwtToken"]
    refresh_token = data["data"]["refreshToken"]
    feed_token    = smart.getfeedToken()

    save_token(jwt_token, feed_token, refresh_token)
    logger.info("✅ Fresh login successful — token cached.")
    return smart, feed_token, jwt_token

# ─────────────────────────── TELEGRAM ────────────────────────────────────────
def send_telegram(message: str):
    """Send a Telegram notification (non-blocking)."""
    token   = get_env("TELEGRAM_BOT_TOKEN")
    chat_id = get_env("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        return
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    try:
        requests.post(url, data={"chat_id": chat_id, "text": message,
                                 "parse_mode": "Markdown"}, timeout=5)
    except Exception as e:
        logger.warning(f"Telegram send failed: {e}")

def tg_notify(msg: str):
    """Fire-and-forget Telegram in background thread."""
    threading.Thread(target=send_telegram, args=(msg,), daemon=True).start()

# ─────────────────────────── LIVE DATA HELPERS ───────────────────────────────
def fetch_vix() -> float:
    """Fetch India VIX from NSE via yfinance (^INDIAVIX)."""
    try:
        vix = yf.Ticker("^INDIAVIX")
        data = vix.history(period="1d", interval="1m")
        if not data.empty:
            return round(float(data["Close"].iloc[-1]), 2)
    except Exception as e:
        logger.warning(f"VIX fetch failed: {e}")
    return 0.0

def fetch_wallet_balance(smart: SmartConnect) -> tuple[float, float]:
    """Returns (available_cash, net_pnl) from Angel One RMS."""
    try:
        rms = smart.rmsLimit()
        time.sleep(API_RATE_LIMIT)
        if rms and rms.get("status"):
            data = rms["data"]
            net = float(data.get("net", 0))
            used = float(data.get("utilisedAmount", 0))
            return net, used
    except Exception as e:
        logger.warning(f"Balance fetch failed: {e}")
    return 0.0, 0.0

def fetch_ltp(smart: SmartConnect, symbol: str, token: str, exchange: str = "NSE") -> float:
    """Fetch Last Traded Price for a symbol."""
    try:
        ltp_data = smart.ltpData(exchange, symbol, token)
        time.sleep(API_RATE_LIMIT)
        if ltp_data and ltp_data.get("status"):
            return float(ltp_data["data"]["ltp"])
    except Exception as e:
        logger.warning(f"LTP fetch failed for {symbol}: {e}")
    return 0.0

def fetch_historical(smart: SmartConnect, token: str, interval: str = "ONE_MINUTE",
                     days: int = 3) -> pd.DataFrame:
    """
    Fetch OHLCV historical data.
    interval options: ONE_MINUTE, FIVE_MINUTE, FIFTEEN_MINUTE, ONE_DAY
    """
    now  = datetime.now(IST)
    from_dt = now.replace(hour=9, minute=15, second=0, microsecond=0)
    if interval == "FIVE_MINUTE":
        from_dt = from_dt  # same day open
    elif interval == "FIFTEEN_MINUTE":
        from_dt = from_dt

    from_str = from_dt.strftime("%Y-%m-%d %H:%M")
    to_str   = now.strftime("%Y-%m-%d %H:%M")

    try:
        params = {
            "exchange": "NSE",
            "symboltoken": token,
            "interval": interval,
            "fromdate": from_str,
            "todate": to_str,
        }
        resp = smart.getCandleData(params)
        time.sleep(API_RATE_LIMIT)
        if resp and resp.get("status") and resp.get("data"):
            cols = ["timestamp", "open", "high", "low", "close", "volume"]
            df = pd.DataFrame(resp["data"], columns=cols)
            df["timestamp"] = pd.to_datetime(df["timestamp"])
            df = df.set_index("timestamp")
            for c in ["open", "high", "low", "close", "volume"]:
                df[c] = df[c].astype(float)
            return df
    except Exception as e:
        logger.warning(f"Historical fetch failed (token={token}, interval={interval}): {e}")
    return pd.DataFrame()

def fetch_market_depth(smart: SmartConnect, symbol: str, token: str) -> dict:
    """Fetch Level 2 market depth (bid/ask pressure)."""
    try:
        depth_data = smart.getMarketData("FULL", "NSE", token)
        time.sleep(API_RATE_LIMIT)
        if depth_data and depth_data.get("status"):
            fetched = depth_data["data"].get(symbol, {})
            depth   = fetched.get("depth", {})
            buy_qty  = sum(d.get("quantity", 0) for d in depth.get("buy", []))
            sell_qty = sum(d.get("quantity", 0) for d in depth.get("sell", []))
            return {"buy_qty": buy_qty, "sell_qty": sell_qty}
    except Exception as e:
        logger.warning(f"Market depth failed for {symbol}: {e}")
    return {"buy_qty": 0, "sell_qty": 0}

# ─────────────────────────── NEWS SENTIMENT ──────────────────────────────────
def get_news_sentiment(symbol: str) -> float:
    """
    Returns polarity score between -1.0 (negative) and +1.0 (positive).
    Uses yfinance news + TextBlob.
    """
    try:
        ticker = yf.Ticker(f"{symbol}.NS")
        news   = ticker.news
        if not news:
            return 0.0
        scores = []
        for article in news[:5]:  # Latest 5 headlines
            title = article.get("title", "") or article.get("content", {}).get("title", "")
            if title:
                blob  = TextBlob(title)
                scores.append(blob.sentiment.polarity)
        return round(np.mean(scores), 3) if scores else 0.0
    except Exception as e:
        logger.warning(f"News sentiment failed for {symbol}: {e}")
    return 0.0

# ─────────────────────────── INDICATOR ENGINE ────────────────────────────────
def calculate_pivot_points(df: pd.DataFrame) -> dict:
    """Classic Pivot Points from previous candle's HLC."""
    if len(df) < 2:
        return {}
    prev = df.iloc[-2]
    p  = (prev["high"] + prev["low"] + prev["close"]) / 3
    r1 = 2 * p - prev["low"]
    s1 = 2 * p - prev["high"]
    r2 = p + (prev["high"] - prev["low"])
    s2 = p - (prev["high"] - prev["low"])
    return {"P": p, "R1": r1, "S1": s1, "R2": r2, "S2": s2}

def calculate_oi_proxy(df: pd.DataFrame) -> float:
    """
    OI Proxy: Volume × (Close - Open) direction as a momentum proxy.
    Positive = bullish OI pressure, Negative = bearish.
    """
    if len(df) < 5:
        return 0.0
    recent = df.tail(5)
    oi_proxy = (recent["volume"] * (recent["close"] - recent["open"])).sum()
    return float(oi_proxy)

def run_confluence_engine(df_1m: pd.DataFrame, df_5m: pd.DataFrame,
                          df_15m: pd.DataFrame) -> dict:
    """
    10-Indicator Confluence Engine.
    Returns dict with individual signals and final verdict.
    Requires >= 8 aligned indicators for a BUY or SELL signal.
    """
    result = {
        "signal": "NEUTRAL",
        "score": 0,
        "details": {},
        "indicators": {}
    }

    if len(df_1m) < 50:
        result["details"]["error"] = "Not enough candle data (need 50+)"
        return result

    df = df_1m.copy()
    votes = []
    indicators = {}

    # ── 1. EMA 9/15 Crossover ──────────────────────────────────────────────
    df.ta.ema(length=9,  append=True)
    df.ta.ema(length=15, append=True)
    ema9  = df["EMA_9"].iloc[-1]
    ema15 = df["EMA_15"].iloc[-1]
    ema_sig = "BUY" if ema9 > ema15 else "SELL"
    votes.append(ema_sig)
    indicators["EMA_9/15"] = {"value": f"{ema9:.2f}/{ema15:.2f}", "signal": ema_sig}

    # ── 2. RSI ─────────────────────────────────────────────────────────────
    df.ta.rsi(length=14, append=True)
    rsi = df["RSI_14"].iloc[-1]
    rsi_sig = "BUY" if rsi < 60 else "SELL" if rsi > 65 else "NEUTRAL"
    if rsi_sig != "NEUTRAL":
        votes.append(rsi_sig)
    indicators["RSI_14"] = {"value": f"{rsi:.1f}", "signal": rsi_sig}

    # ── 3. MACD ────────────────────────────────────────────────────────────
    macd_df = df.ta.macd(fast=12, slow=26, signal=9, append=False)
    if macd_df is not None and not macd_df.empty:
        macd_line = macd_df.iloc[-1, 0]
        signal_line = macd_df.iloc[-1, 1]
        macd_sig = "BUY" if macd_line > signal_line else "SELL"
        votes.append(macd_sig)
        indicators["MACD"] = {"value": f"{macd_line:.3f}", "signal": macd_sig}
    else:
        indicators["MACD"] = {"value": "N/A", "signal": "NEUTRAL"}

    # ── 4. VWAP ────────────────────────────────────────────────────────────
    df.ta.vwap(append=True)
    vwap_col = [c for c in df.columns if "VWAP" in c]
    if vwap_col:
        vwap = df[vwap_col[0]].iloc[-1]
        close = df["close"].iloc[-1]
        vwap_sig = "BUY" if close > vwap else "SELL"
        votes.append(vwap_sig)
        indicators["VWAP"] = {"value": f"{vwap:.2f}", "signal": vwap_sig}

    # ── 5. Bollinger Bands ─────────────────────────────────────────────────
    bb = df.ta.bbands(length=20, std=2, append=False)
    if bb is not None and not bb.empty:
        bb_lower = bb.iloc[-1, 0]
        bb_upper = bb.iloc[-1, 2]
        close = df["close"].iloc[-1]
        bb_sig = "BUY" if close < bb_lower else "SELL" if close > bb_upper else "NEUTRAL"
        if bb_sig != "NEUTRAL":
            votes.append(bb_sig)
        indicators["BB"] = {"value": f"L:{bb_lower:.1f} U:{bb_upper:.1f}", "signal": bb_sig}

    # ── 6. Volume SMA ──────────────────────────────────────────────────────
    df["vol_sma20"] = df["volume"].rolling(20).mean()
    vol_now = df["volume"].iloc[-1]
    vol_sma = df["vol_sma20"].iloc[-1]
    close_prev = df["close"].iloc[-2]
    close_curr = df["close"].iloc[-1]
    vol_sig = "BUY" if (vol_now > vol_sma * 1.5 and close_curr > close_prev) else \
              "SELL" if (vol_now > vol_sma * 1.5 and close_curr < close_prev) else "NEUTRAL"
    if vol_sig != "NEUTRAL":
        votes.append(vol_sig)
    indicators["VOL_SMA"] = {"value": f"{vol_now:.0f}/{vol_sma:.0f}", "signal": vol_sig}

    # ── 7. ADX ─────────────────────────────────────────────────────────────
    adx_df = df.ta.adx(length=14, append=False)
    if adx_df is not None and not adx_df.empty:
        adx   = adx_df.iloc[-1, 0]
        dmp   = adx_df.iloc[-1, 1]
        dmm   = adx_df.iloc[-1, 2]
        adx_sig = "BUY" if (adx > 25 and dmp > dmm) else \
                  "SELL" if (adx > 25 and dmm > dmp) else "NEUTRAL"
        if adx_sig != "NEUTRAL":
            votes.append(adx_sig)
        indicators["ADX"] = {"value": f"{adx:.1f}", "signal": adx_sig}

    # ── 8. Supertrend (1-minute) ───────────────────────────────────────────
    st_df = df.ta.supertrend(length=10, multiplier=3, append=False)
    if st_df is not None and not st_df.empty:
        st_dir_col = [c for c in st_df.columns if "SUPERTd" in c]
        if st_dir_col:
            st_dir = int(st_df[st_dir_col[0]].iloc[-1])
            st_sig = "BUY" if st_dir == 1 else "SELL"
            votes.append(st_sig)
            indicators["SUPERTREND_1m"] = {"value": f"Dir:{st_dir}", "signal": st_sig}

    # ── 9. Pivot Points ────────────────────────────────────────────────────
    pivots = calculate_pivot_points(df)
    if pivots:
        close_p = df["close"].iloc[-1]
        pivot_sig = "BUY" if close_p > pivots["P"] else "SELL"
        votes.append(pivot_sig)
        indicators["PIVOT"] = {"value": f"P:{pivots['P']:.2f}", "signal": pivot_sig}

    # ── 10. OI Proxy ───────────────────────────────────────────────────────
    oi_proxy = calculate_oi_proxy(df)
    oi_sig = "BUY" if oi_proxy > 0 else "SELL"
    votes.append(oi_sig)
    indicators["OI_PROXY"] = {"value": f"{oi_proxy:.0f}", "signal": oi_sig}

    # ── VOTE COUNT ─────────────────────────────────────────────────────────
    buy_count  = votes.count("BUY")
    sell_count = votes.count("SELL")
    total      = len(votes)

    result["indicators"] = indicators
    result["votes_buy"]  = buy_count
    result["votes_sell"] = sell_count
    result["total_indicators"] = total

    # ── MULTI-TIMEFRAME CONFIRMATION ───────────────────────────────────────
    mtfa_confirm = True
    mtfa_note    = "N/A"

    if len(df_5m) >= 20 and len(df_15m) >= 20:
        for tf_df, tf_name in [(df_5m, "5m"), (df_15m, "15m")]:
            st_tf = tf_df.ta.supertrend(length=10, multiplier=3, append=False)
            if st_tf is not None and not st_tf.empty:
                st_dir_cols = [c for c in st_tf.columns if "SUPERTd" in c]
                if st_dir_cols:
                    dir_val = int(st_tf[st_dir_cols[0]].iloc[-1])
                    if buy_count >= SIGNAL_THRESHOLD and dir_val != 1:
                        mtfa_confirm = False
                        mtfa_note = f"❌ {tf_name} Supertrend bearish (blocks BUY)"
                    elif sell_count >= SIGNAL_THRESHOLD and dir_val != -1:
                        mtfa_confirm = False
                        mtfa_note = f"❌ {tf_name} Supertrend bullish (blocks SELL)"

    result["mtfa_ok"]   = mtfa_confirm
    result["mtfa_note"] = mtfa_note

    # ── FINAL DECISION ─────────────────────────────────────────────────────
    if buy_count >= SIGNAL_THRESHOLD and mtfa_confirm:
        result["signal"] = "BUY"
        result["score"]  = buy_count
    elif sell_count >= SIGNAL_THRESHOLD and mtfa_confirm:
        result["signal"] = "SELL"
        result["score"]  = sell_count
    else:
        result["signal"] = "NEUTRAL"
        result["score"]  = max(buy_count, sell_count)

    return result

# ─────────────────────────── RISK & POSITION SIZING ──────────────────────────
def calculate_position_size(capital: float, entry: float, stop_loss: float) -> int:
    """
    Risk exactly 1% of capital on this trade.
    qty = (capital × risk%) / (entry - SL)
    """
    risk_amount = capital * RISK_PER_TRADE
    risk_per_share = abs(entry - stop_loss)
    if risk_per_share <= 0:
        return 0
    qty = int(risk_amount / risk_per_share)
    return max(qty, 1)

def calculate_targets(entry: float, signal: str, atr: float = None) -> dict:
    """
    Calculate SL and Target.
    Default: SL = 0.5% away, Target = 1.0% away (2:1 R:R).
    If ATR available, use ATR-based levels.
    """
    sl_pct     = 0.005  # 0.5%
    target_pct = 0.010  # 1.0%

    if atr and atr > 0:
        sl_pct     = atr / entry
        target_pct = sl_pct * 2  # 2:1 RR

    if signal == "BUY":
        sl     = round(entry * (1 - sl_pct), 2)
        target = round(entry * (1 + target_pct), 2)
    else:
        sl     = round(entry * (1 + sl_pct), 2)
        target = round(entry * (1 - target_pct), 2)

    return {"sl": sl, "target": target, "sl_pct": sl_pct, "target_pct": target_pct}

# ─────────────────────────── ORDER EXECUTION ─────────────────────────────────
def place_order(smart: SmartConnect, symbol: str, token: str, qty: int,
                signal: str, order_type: str = "MARKET",
                price: float = 0.0) -> dict:
    """
    Place an intraday order on Angel One.
    signal: "BUY" or "SELL"
    Returns order response dict.
    """
    transaction = "BUY" if signal == "BUY" else "SELL"
    try:
        order_params = {
            "variety":          "NORMAL",
            "tradingsymbol":    symbol,
            "symboltoken":      token,
            "transactiontype":  transaction,
            "exchange":         "NSE",
            "ordertype":        order_type,
            "producttype":      "INTRADAY",
            "duration":         "DAY",
            "price":            str(price),
            "squareoff":        "0",
            "stoploss":         "0",
            "quantity":         str(qty),
        }
        resp = smart.placeOrder(order_params)
        time.sleep(API_RATE_LIMIT)
        return resp
    except Exception as e:
        logger.error(f"Order placement failed: {e}")
        return {"status": False, "message": str(e)}

def close_all_positions(smart: SmartConnect, positions: list, log_list: list):
    """Square off all open intraday positions at market price."""
    for pos in positions:
        if pos.get("netqty", 0) != 0:
            symbol = pos.get("tradingsymbol", "")
            qty    = abs(int(pos.get("netqty", 0)))
            # If long → SELL, if short → BUY
            close_side = "SELL" if int(pos["netqty"]) > 0 else "BUY"
            token_info = next(
                (v for k, v in WATCHLIST.items() if k == symbol), None
            )
            if not token_info:
                continue
            resp = place_order(smart, symbol, token_info["token"], qty, close_side)
            msg  = f"🔴 SQUARED OFF {symbol} | Qty:{qty} | Resp: {resp}"
            logger.info(msg)
            log_list.append({"time": _now_str(), "msg": msg})
            tg_notify(f"🔴 *Auto Square-Off*\nSymbol: {symbol}\nQty: {qty}")

# ─────────────────────────── TRADE LOG ───────────────────────────────────────
def _now_str() -> str:
    return datetime.now(IST).strftime("%H:%M:%S")

def load_trade_log() -> list:
    if os.path.exists(TRADE_LOG_FILE):
        try:
            with open(TRADE_LOG_FILE, "r") as f:
                data = json.load(f)
            if data.get("date") == str(date.today()):
                return data.get("logs", [])
        except Exception:
            pass
    return []

def save_trade_log(logs: list):
    with open(TRADE_LOG_FILE, "w") as f:
        json.dump({"date": str(date.today()), "logs": logs}, f, indent=2)

# ─────────────────────────── SESSION STATE INIT ──────────────────────────────
def init_session_state():
    defaults = {
        "connected":        False,
        "smart":            None,
        "feed_token":       "",
        "jwt_token":        "",
        "wallet_balance":   0.0,
        "daily_pnl":        0.0,
        "vix":              0.0,
        "signals":          {},
        "trade_log":        load_trade_log(),
        "trading_halted":   False,
        "halt_reason":      "",
        "open_positions":   {},   # symbol → {entry, sl, target, qty, side}
        "initial_balance":  0.0,
        "daily_target":     0.0,
        "max_loss_limit":   0.0,
        "last_refresh":     None,
        "sentiment_scores": {},
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

# ─────────────────────────── MAIN ENGINE LOOP ────────────────────────────────
def run_engine_cycle():
    """
    One full engine cycle:
    1. Fetch balance & VIX
    2. Check kill switch
    3. Check time → square off at 15:14:59
    4. For each symbol → fetch data → run confluence → filters → trade
    5. Monitor open positions → TSL
    """
    if not st.session_state.connected:
        return

    smart = st.session_state.smart
    now   = datetime.now(IST)
    log   = st.session_state.trade_log

    # ── Check square-off time ──────────────────────────────────────────────
    sq_h, sq_m, sq_s = SQUAREOFF_TIME
    if (now.hour, now.minute) >= (sq_h, sq_m):
        if not st.session_state.trading_halted:
            st.session_state.trading_halted = True
            st.session_state.halt_reason    = "⏰ 15:14:59 auto square-off triggered"
            try:
                pos_resp = smart.position()
                positions = pos_resp.get("data", []) if pos_resp else []
                close_all_positions(smart, positions, log)
            except Exception as e:
                log.append({"time": _now_str(), "msg": f"Square-off error: {e}"})
            tg_notify("⏰ *15:15 Square-Off Complete* — All positions closed.")
        save_trade_log(log)
        return

    # ── Fetch wallet balance ───────────────────────────────────────────────
    balance, _ = fetch_wallet_balance(smart)
    if balance > 0:
        if st.session_state.initial_balance == 0:
            st.session_state.initial_balance = balance
            st.session_state.daily_target    = round(balance * DAILY_TARGET_PCT, 2)
            st.session_state.max_loss_limit  = round(balance * MAX_LOSS_PCT, 2)
        st.session_state.wallet_balance = balance

    # ── Fetch VIX ─────────────────────────────────────────────────────────
    vix = fetch_vix()
    st.session_state.vix = vix

    # ── Kill switch checks ─────────────────────────────────────────────────
    if not st.session_state.trading_halted:
        init_bal  = st.session_state.initial_balance
        daily_pnl = balance - init_bal if init_bal > 0 else 0

        if daily_pnl >= st.session_state.daily_target and st.session_state.daily_target > 0:
            st.session_state.trading_halted = True
            st.session_state.halt_reason    = f"🎯 Daily Target Hit! P&L: +₹{daily_pnl:.2f}"
            tg_notify(f"🎯 *Daily Target Hit!* +₹{daily_pnl:.2f} — All trading halted.")

        if daily_pnl <= -st.session_state.max_loss_limit and st.session_state.max_loss_limit > 0:
            st.session_state.trading_halted = True
            st.session_state.halt_reason    = f"💀 Kill Switch! Loss: ₹{daily_pnl:.2f}"
            try:
                pos_resp  = smart.position()
                positions = pos_resp.get("data", []) if pos_resp else []
                close_all_positions(smart, positions, log)
            except Exception as e:
                log.append({"time": _now_str(), "msg": f"Kill switch close error: {e}"})
            tg_notify(f"💀 *Kill Switch Triggered!* Loss: ₹{abs(daily_pnl):.2f}")

        if st.session_state.trading_halted:
            save_trade_log(log)
            return

        if vix > VIX_UPPER_LIMIT:
            msg = f"⚠️ VIX too HIGH ({vix}) — trading halted."
            log.append({"time": _now_str(), "msg": msg})
            save_trade_log(log)
            return

        if 0 < vix < VIX_LOWER_LIMIT:
            msg = f"⚠️ VIX too LOW ({vix}) — trading halted."
            log.append({"time": _now_str(), "msg": msg})
            save_trade_log(log)
            return

    # ── Monitor open positions → TSL ───────────────────────────────────────
    for sym, pos in list(st.session_state.open_positions.items()):
        token_info = WATCHLIST.get(sym)
        if not token_info:
            continue
        ltp = fetch_ltp(smart, sym, token_info["token"])
        if ltp == 0:
            continue

        entry  = pos["entry"]
        target = pos["target"]
        sl     = pos["sl"]
        side   = pos["side"]
        qty    = pos["qty"]

        half_target_profit = abs(target - entry) * 0.5

        # Trail SL to breakeven when 50% of target is achieved
        if side == "BUY":
            profit_so_far = ltp - entry
            if profit_so_far >= half_target_profit and sl < entry:
                st.session_state.open_positions[sym]["sl"] = entry
                log_msg = f"🔒 TSL activated for {sym} — SL moved to breakeven ₹{entry}"
                log.append({"time": _now_str(), "msg": log_msg})
                tg_notify(f"🔒 *TSL Breakeven* | {sym} | SL → ₹{entry}")

            # Check SL hit
            if ltp <= st.session_state.open_positions[sym]["sl"]:
                resp = place_order(smart, sym, token_info["token"], qty, "SELL")
                del st.session_state.open_positions[sym]
                pnl  = (ltp - entry) * qty
                msg  = f"🔴 SL HIT {sym} | Exit:{ltp} | P&L: ₹{pnl:.2f}"
                log.append({"time": _now_str(), "msg": msg})
                tg_notify(f"🔴 *SL Hit* | {sym} | Exit: ₹{ltp} | P&L: ₹{pnl:.2f}")

            # Check Target hit
            elif ltp >= target:
                resp = place_order(smart, sym, token_info["token"], qty, "SELL")
                del st.session_state.open_positions[sym]
                pnl  = (ltp - entry) * qty
                msg  = f"✅ TARGET HIT {sym} | Exit:{ltp} | P&L: +₹{pnl:.2f}"
                log.append({"time": _now_str(), "msg": msg})
                tg_notify(f"✅ *Target Hit!* | {sym} | Exit: ₹{ltp} | P&L: +₹{pnl:.2f}")

        elif side == "SELL":
            profit_so_far = entry - ltp
            if profit_so_far >= half_target_profit and sl > entry:
                st.session_state.open_positions[sym]["sl"] = entry
                log.append({"time": _now_str(),
                             "msg": f"🔒 TSL Breakeven {sym} SL→₹{entry}"})
                tg_notify(f"🔒 *TSL Breakeven* | {sym} | SL → ₹{entry}")

            if ltp >= st.session_state.open_positions[sym]["sl"]:
                resp = place_order(smart, sym, token_info["token"], qty, "BUY")
                del st.session_state.open_positions[sym]
                pnl  = (entry - ltp) * qty
                msg  = f"🔴 SL HIT {sym} | Exit:{ltp} | P&L: ₹{pnl:.2f}"
                log.append({"time": _now_str(), "msg": msg})
                tg_notify(f"🔴 *SL Hit* | {sym} | Exit: ₹{ltp} | P&L: ₹{pnl:.2f}")

            elif ltp <= target:
                resp = place_order(smart, sym, token_info["token"], qty, "BUY")
                del st.session_state.open_positions[sym]
                pnl  = (entry - ltp) * qty
                msg  = f"✅ TARGET HIT {sym} | Exit:{ltp} | P&L: +₹{pnl:.2f}"
                log.append({"time": _now_str(), "msg": msg})
                tg_notify(f"✅ *Target Hit!* | {sym} | Exit: ₹{ltp} | P&L: +₹{pnl:.2f}")

    # ── SIGNAL GENERATION (skip if already in position for that symbol) ────
    if st.session_state.trading_halted:
        save_trade_log(log)
        return

    new_signals = {}

    for symbol, info in WATCHLIST.items():
        if symbol in st.session_state.open_positions:
            continue  # Already have an open trade for this symbol

        # Fetch OHLCV for all 3 timeframes
        df_1m  = fetch_historical(smart, info["token"], "ONE_MINUTE")
        df_5m  = fetch_historical(smart, info["token"], "FIVE_MINUTE")
        df_15m = fetch_historical(smart, info["token"], "FIFTEEN_MINUTE")

        if df_1m.empty or len(df_1m) < 50:
            new_signals[symbol] = {"signal": "NO DATA", "score": 0}
            continue

        # Run confluence engine
        engine_result = run_confluence_engine(df_1m, df_5m, df_15m)
        signal        = engine_result.get("signal", "NEUTRAL")
        new_signals[symbol] = engine_result

        if signal == "NEUTRAL":
            continue

        # ── SENTIMENT FILTER ────────────────────────────────────────────
        sentiment = get_news_sentiment(symbol)
        st.session_state.sentiment_scores[symbol] = sentiment

        if signal == "BUY" and sentiment < -0.3:
            engine_result["blocked_by"] = f"News sentiment too negative ({sentiment:.2f})"
            new_signals[symbol]["signal"] = "BLOCKED"
            continue

        if signal == "SELL" and sentiment > 0.3:
            engine_result["blocked_by"] = f"News sentiment too positive ({sentiment:.2f})"
            new_signals[symbol]["signal"] = "BLOCKED"
            continue

        # ── LEVEL 2 DEPTH CHECK ─────────────────────────────────────────
        depth = fetch_market_depth(smart, symbol, info["token"])
        buy_q  = depth["buy_qty"]
        sell_q = depth["sell_qty"]

        if signal == "BUY" and buy_q <= sell_q:
            engine_result["blocked_by"] = f"Depth pressure bearish (B:{buy_q} < S:{sell_q})"
            new_signals[symbol]["signal"] = "BLOCKED"
            continue

        if signal == "SELL" and sell_q <= buy_q:
            engine_result["blocked_by"] = f"Depth pressure bullish (S:{sell_q} < B:{buy_q})"
            new_signals[symbol]["signal"] = "BLOCKED"
            continue

        # ── EXECUTE TRADE ───────────────────────────────────────────────
        ltp = fetch_ltp(smart, symbol, info["token"])
        if ltp <= 0:
            continue

        # ATR for dynamic SL
        try:
            atr_df = df_1m.ta.atr(length=14, append=False)
            atr_val = float(atr_df.iloc[-1]) if atr_df is not None else None
        except Exception:
            atr_val = None

        levels = calculate_targets(ltp, signal, atr_val)
        qty    = calculate_position_size(balance, ltp, levels["sl"])

        if qty <= 0:
            continue

        # Place order
        resp = place_order(smart, symbol, info["token"], qty, signal)
        time.sleep(API_RATE_LIMIT)

        if resp and resp.get("status") is not False:
            order_id = resp.get("data", {}).get("orderid", "N/A") if isinstance(resp.get("data"), dict) else str(resp.get("data", "N/A"))
            st.session_state.open_positions[symbol] = {
                "entry":  ltp,
                "sl":     levels["sl"],
                "target": levels["target"],
                "qty":    qty,
                "side":   signal,
                "order_id": order_id,
            }
            log_msg = (f"{'🟢' if signal == 'BUY' else '🔴'} {signal} {symbol} | "
                       f"Entry:₹{ltp} | SL:₹{levels['sl']} | Target:₹{levels['target']} | "
                       f"Qty:{qty} | Score:{engine_result['score']}/10")
            log.append({"time": _now_str(), "msg": log_msg})
            tg_notify(
                f"{'🟢' if signal == 'BUY' else '🔴'} *{signal} Signal Executed*\n"
                f"Symbol: {symbol}\nEntry: ₹{ltp}\nSL: ₹{levels['sl']}\n"
                f"Target: ₹{levels['target']}\nQty: {qty}\nScore: {engine_result['score']}/10"
            )
        else:
            err = resp.get("message", "Unknown") if resp else "No response"
            log.append({"time": _now_str(), "msg": f"❌ Order FAILED {symbol}: {err}"})

    st.session_state.signals    = new_signals
    st.session_state.last_refresh = now
    save_trade_log(log)

# ─────────────────────────── STREAMLIT UI ────────────────────────────────────
def render_ui():
    # ── Page Config ──────────────────────────────────────────────────────────
    st.set_page_config(
        page_title="Mission 200 — Auto Bot",
        page_icon="⚡",
        layout="wide",
        initial_sidebar_state="collapsed"
    )

    # ── Custom CSS ────────────────────────────────────────────────────────────
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Space Grotesk', sans-serif;
        background: #0a0e17;
        color: #e2e8f0;
    }

    .main-header {
        background: linear-gradient(135deg, #0f1b2e 0%, #1a2744 50%, #0f1b2e 100%);
        border: 1px solid #1e3a5f;
        border-radius: 16px;
        padding: 24px 32px;
        margin-bottom: 24px;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }

    .metric-card {
        background: #0f1b2e;
        border: 1px solid #1e3a5f;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        transition: border-color 0.2s;
    }
    .metric-card:hover { border-color: #2d6aad; }

    .metric-label {
        font-size: 11px;
        font-weight: 600;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        color: #64748b;
        margin-bottom: 6px;
    }

    .metric-value {
        font-family: 'JetBrains Mono', monospace;
        font-size: 26px;
        font-weight: 700;
        color: #e2e8f0;
        line-height: 1.1;
    }

    .metric-value.positive { color: #22c55e; }
    .metric-value.negative { color: #ef4444; }
    .metric-value.warning  { color: #f59e0b; }
    .metric-value.neutral  { color: #94a3b8; }

    .signal-card {
        background: #0f1b2e;
        border-radius: 10px;
        padding: 14px 18px;
        margin: 6px 0;
        display: flex;
        justify-content: space-between;
        align-items: center;
        border-left: 4px solid transparent;
    }
    .signal-card.buy  { border-left-color: #22c55e; }
    .signal-card.sell { border-left-color: #ef4444; }
    .signal-card.neutral { border-left-color: #475569; }
    .signal-card.blocked { border-left-color: #f59e0b; }

    .badge {
        font-family: 'JetBrains Mono', monospace;
        font-size: 12px;
        font-weight: 700;
        padding: 4px 10px;
        border-radius: 6px;
        letter-spacing: 0.8px;
    }
    .badge-buy     { background: #14532d; color: #22c55e; }
    .badge-sell    { background: #450a0a; color: #ef4444; }
    .badge-neutral { background: #1e293b; color: #64748b; }
    .badge-blocked { background: #451a03; color: #f59e0b; }

    .log-entry {
        font-family: 'JetBrains Mono', monospace;
        font-size: 12px;
        padding: 6px 12px;
        border-radius: 6px;
        margin: 3px 0;
        background: #0a0e17;
        border: 1px solid #1e293b;
        color: #94a3b8;
    }

    .status-connected    { color: #22c55e; font-weight: 700; }
    .status-disconnected { color: #ef4444; font-weight: 700; }
    .status-halted       { color: #f59e0b; font-weight: 700; }

    .section-title {
        font-size: 13px;
        font-weight: 700;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        color: #475569;
        margin: 20px 0 12px 0;
        padding-bottom: 6px;
        border-bottom: 1px solid #1e293b;
    }

    .stButton > button {
        background: linear-gradient(135deg, #1d4ed8, #2563eb);
        color: white;
        border: none;
        border-radius: 8px;
        font-family: 'Space Grotesk', sans-serif;
        font-weight: 600;
        padding: 10px 24px;
        transition: all 0.2s;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #1e40af, #1d4ed8);
        transform: translateY(-1px);
    }

    .halt-banner {
        background: linear-gradient(135deg, #7c2d12, #991b1b);
        border: 1px solid #dc2626;
        border-radius: 12px;
        padding: 16px 24px;
        margin: 16px 0;
        text-align: center;
        font-weight: 700;
        font-size: 16px;
        color: #fca5a5;
    }

    .position-card {
        background: #0d1a2e;
        border: 1px solid #1e3a5f;
        border-radius: 10px;
        padding: 16px;
        margin: 6px 0;
    }

    div[data-testid="stVerticalBlock"] > div { gap: 0.5rem; }
    .stProgress > div > div > div { background-color: #2563eb; }
    footer { display: none !important; }
    #MainMenu { display: none !important; }
    </style>
    """, unsafe_allow_html=True)

    # ── Header ────────────────────────────────────────────────────────────────
    now = datetime.now(IST)
    mkt_open = (now.hour, now.minute) >= (9, 15) and (now.hour, now.minute) < (15, 30)

    st.markdown(f"""
    <div class="main-header">
        <div>
            <div style="font-size:28px; font-weight:700; letter-spacing:-0.5px;">
                ⚡ MISSION 200
            </div>
            <div style="color:#475569; font-size:13px; margin-top:4px;">
                Auto-Compounding Equity Intraday Bot
            </div>
        </div>
        <div style="text-align:right;">
            <div style="font-family:'JetBrains Mono',monospace; font-size:22px; color:#e2e8f0;">
                {now.strftime("%H:%M:%S")}
            </div>
            <div style="font-size:12px; color:{'#22c55e' if mkt_open else '#64748b'}; margin-top:4px;">
                {'● MARKET OPEN' if mkt_open else '● MARKET CLOSED'}
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Control Buttons ───────────────────────────────────────────────────────
    col_c1, col_c2, col_c3, col_c4 = st.columns(4)

    with col_c1:
        if st.button("🔌 Connect Angel One", use_container_width=True,
                     disabled=st.session_state.connected):
            try:
                smart, feed_token, jwt_token = get_smart_connect()
                st.session_state.smart      = smart
                st.session_state.feed_token = feed_token
                st.session_state.jwt_token  = jwt_token
                st.session_state.connected  = True
                st.success("✅ Connected!")
                tg_notify("🚀 *Mission 200 Bot CONNECTED* — Engine starting.")
            except Exception as e:
                st.error(f"Connection failed: {e}")

    with col_c2:
        if st.button("🔄 Run Engine Cycle", use_container_width=True,
                     disabled=not st.session_state.connected):
            with st.spinner("Running engine..."):
                run_engine_cycle()
            st.success("✅ Cycle complete!")
            st.rerun()

    with col_c3:
        if st.button("⏸ Halt Trading", use_container_width=True,
                     disabled=not st.session_state.connected):
            st.session_state.trading_halted = True
            st.session_state.halt_reason    = "⏸ Manually halted by user"
            st.warning("Trading halted manually.")

    with col_c4:
        if st.button("▶ Resume Trading", use_container_width=True,
                     disabled=not st.session_state.connected):
            st.session_state.trading_halted = False
            st.session_state.halt_reason    = ""
            st.success("Trading resumed.")

    # ── Halt Banner ───────────────────────────────────────────────────────────
    if st.session_state.trading_halted:
        st.markdown(f"""
        <div class="halt-banner">
            ⛔ TRADING HALTED — {st.session_state.halt_reason}
        </div>
        """, unsafe_allow_html=True)

    # ── Metric Dashboard ─────────────────────────────────────────────────────
    st.markdown('<div class="section-title">Live Dashboard</div>', unsafe_allow_html=True)

    bal     = st.session_state.wallet_balance
    init_b  = st.session_state.initial_balance
    pnl     = bal - init_b if init_b > 0 else 0
    vix_val = st.session_state.vix
    conn    = st.session_state.connected

    pnl_class = "positive" if pnl > 0 else "negative" if pnl < 0 else "neutral"
    vix_class = "warning" if (vix_val > VIX_UPPER_LIMIT or 0 < vix_val < VIX_LOWER_LIMIT) \
                else "neutral" if vix_val == 0 else "metric-value"

    m1, m2, m3, m4, m5 = st.columns(5)

    with m1:
        status_class = "status-connected" if conn else "status-disconnected"
        status_text  = "LIVE" if conn else "OFFLINE"
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Connection</div>
            <div class="metric-value <span class='{status_class}'>{status_text}</span>"></div>
            <div class="{status_class}" style="font-size:22px; font-weight:700;">{status_text}</div>
        </div>
        """, unsafe_allow_html=True)

    with m2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Wallet Balance</div>
            <div class="metric-value">₹{bal:,.2f}</div>
        </div>
        """, unsafe_allow_html=True)

    with m3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Today's P&L</div>
            <div class="metric-value {pnl_class}">
                {'+'if pnl>0 else ''}₹{pnl:,.2f}
            </div>
        </div>
        """, unsafe_allow_html=True)

    with m4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">India VIX</div>
            <div class="metric-value {vix_class}">{vix_val:.2f}</div>
        </div>
        """, unsafe_allow_html=True)

    with m5:
        open_count = len(st.session_state.open_positions)
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Open Positions</div>
            <div class="metric-value {'positive' if open_count > 0 else 'neutral'}">{open_count}</div>
        </div>
        """, unsafe_allow_html=True)

    # ── Progress Bars ─────────────────────────────────────────────────────────
    if init_b > 0 and (st.session_state.daily_target > 0 or st.session_state.max_loss_limit > 0):
        st.markdown('<div class="section-title">Daily Risk Gauges</div>',
                    unsafe_allow_html=True)
        g1, g2 = st.columns(2)
        with g1:
            target_prog = min(max(pnl / st.session_state.daily_target, 0), 1) \
                          if st.session_state.daily_target > 0 else 0
            st.caption(f"🎯 Daily Target: ₹{st.session_state.daily_target:,.2f}")
            st.progress(target_prog)
        with g2:
            loss_prog = min(max(-pnl / st.session_state.max_loss_limit, 0), 1) \
                        if st.session_state.max_loss_limit > 0 else 0
            st.caption(f"💀 Kill Switch at: ₹{st.session_state.max_loss_limit:,.2f} loss")
            st.progress(loss_prog)

    # ── Two column layout: Signals + Positions ────────────────────────────────
    left_col, right_col = st.columns([6, 4])

    with left_col:
        st.markdown('<div class="section-title">Confluence Signals</div>',
                    unsafe_allow_html=True)
        signals = st.session_state.signals
        if not signals:
            st.info("⏳ No signals yet — click **Run Engine Cycle** to start.")
        else:
            for sym, eng in signals.items():
                sig    = eng.get("signal", "NEUTRAL")
                score  = eng.get("score", 0)
                total  = eng.get("total_indicators", 10)
                sentiment = st.session_state.sentiment_scores.get(sym, 0)
                blocked_by = eng.get("blocked_by", "")

                css_class  = sig.lower() if sig in ("BUY", "SELL", "BLOCKED") else "neutral"
                badge_cls  = f"badge-{css_class}" if css_class in ("buy","sell","blocked") \
                             else "badge-neutral"
                blocked_html = f'<span style="font-size:11px;color:#f59e0b;"> ← {blocked_by}</span>' \
                               if blocked_by else ""

                st.markdown(f"""
                <div class="signal-card {css_class}">
                    <div>
                        <span style="font-weight:700;font-size:15px;">{sym}</span>
                        <span style="color:#475569;font-size:12px;margin-left:8px;">
                            Score: {score}/{total} | 😐 {sentiment:+.2f}
                        </span>
                        {blocked_html}
                    </div>
                    <span class="badge {badge_cls}">{sig}</span>
                </div>
                """, unsafe_allow_html=True)

                # Indicator breakdown (expander)
                indicators = eng.get("indicators", {})
                if indicators:
                    with st.expander(f"📊 {sym} — Indicator Breakdown"):
                        ind_cols = st.columns(5)
                        for i, (name, idata) in enumerate(indicators.items()):
                            with ind_cols[i % 5]:
                                isig = idata.get("signal", "N/A")
                                color = "#22c55e" if isig == "BUY" else \
                                        "#ef4444" if isig == "SELL" else "#64748b"
                                st.markdown(f"""
                                <div style="text-align:center;padding:8px;background:#0a0e17;
                                border-radius:8px;border:1px solid #1e293b;margin:3px;">
                                    <div style="font-size:10px;color:#475569;letter-spacing:1px;">
                                        {name}
                                    </div>
                                    <div style="font-family:'JetBrains Mono',monospace;
                                    font-size:11px;margin:3px 0;">{idata.get("value","N/A")}</div>
                                    <div style="color:{color};font-weight:700;font-size:12px;">
                                        {isig}
                                    </div>
                                </div>
                                """, unsafe_allow_html=True)

    with right_col:
        st.markdown('<div class="section-title">Open Positions</div>',
                    unsafe_allow_html=True)
        positions = st.session_state.open_positions
        if not positions:
            st.info("No open positions.")
        else:
            for sym, pos in positions.items():
                side_color = "#22c55e" if pos["side"] == "BUY" else "#ef4444"
                st.markdown(f"""
                <div class="position-card">
                    <div style="display:flex;justify-content:space-between;align-items:center;
                    margin-bottom:8px;">
                        <span style="font-weight:700;">{sym}</span>
                        <span style="color:{side_color};font-weight:700;">{pos['side']}</span>
                    </div>
                    <div style="font-family:'JetBrains Mono',monospace;font-size:12px;
                    color:#94a3b8;line-height:1.8;">
                        Entry:  ₹{pos['entry']:.2f}<br>
                        SL:     ₹{pos['sl']:.2f}<br>
                        Target: ₹{pos['target']:.2f}<br>
                        Qty:    {pos['qty']}
                    </div>
                </div>
                """, unsafe_allow_html=True)

    # ── Trade Log ─────────────────────────────────────────────────────────────
    st.markdown('<div class="section-title">Live Trade Log</div>',
                unsafe_allow_html=True)
    trade_log = st.session_state.trade_log
    if not trade_log:
        st.info("No trades logged yet today.")
    else:
        log_html = "".join(
            f'<div class="log-entry"><span style="color:#475569;">[{e["time"]}]</span> {e["msg"]}</div>'
            for e in reversed(trade_log[-50:])  # Show last 50, newest first
        )
        st.markdown(f'<div style="max-height:320px;overflow-y:auto;">{log_html}</div>',
                    unsafe_allow_html=True)

    # ── Auto Refresh ──────────────────────────────────────────────────────────
    st.markdown("---")
    r1, r2 = st.columns([3, 1])
    with r1:
        refresh_interval = st.slider("Auto Refresh (seconds)", 30, 300, 60, step=30)
    with r2:
        st.markdown(f"""
        <div style="padding-top:28px;font-size:12px;color:#475569;">
            Last refresh: {st.session_state.last_refresh.strftime('%H:%M:%S') 
                          if st.session_state.last_refresh else 'Never'}
        </div>
        """, unsafe_allow_html=True)

    # Auto-run engine on page load during market hours
    if st.session_state.connected and mkt_open and not st.session_state.trading_halted:
        if (st.session_state.last_refresh is None or
                (now - st.session_state.last_refresh).seconds >= refresh_interval):
            run_engine_cycle()
            st.rerun()

    # Streamlit's built-in auto-rerun
    time.sleep(1)
    st.rerun()

# ─────────────────────────── ENTRY POINT ─────────────────────────────────────
def main():
    init_session_state()
    render_ui()

if __name__ == "__main__":
    main()

