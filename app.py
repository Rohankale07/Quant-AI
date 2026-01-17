import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objs as go
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM
from datetime import timedelta

# --- 1. CONFIGURATION ---
st.set_page_config(layout="wide", page_title="Quant-AI", page_icon="۞")

# --- 2. SESSION STATE ---
if 'page' not in st.session_state:
    st.session_state['page'] = 'landing'
if 'selected_stock' not in st.session_state:
    st.session_state['selected_stock'] = 'RELIANCE' 

# --- 3. HELPER FUNCTIONS ---

@st.cache_data(ttl=60)
def get_live_market_data(extra_symbol=None):
    """Fetches data for the Top Ticker and Hero Section + Dynamic Selection"""
    tickers = {
        "NIFTY 50": "^NSEI",
        "SENSEX": "^BSESN",
        "USD/INR": "INR=X",
        "Gold": "GC=F"
    }
    if extra_symbol:
        tickers[extra_symbol] = f"{extra_symbol}.NS"

    live_data = {}
    try:
        data = yf.download(list(tickers.values()), period="5d", interval="1d", progress=False)
        if isinstance(data.columns, pd.MultiIndex):
            closes = data['Close']
        else:
            closes = data['Close']

        for name, symbol in tickers.items():
            try:
                if symbol in closes.columns:
                    series = closes[symbol].dropna()
                else:
                    series = closes.iloc[:, 0]

                if len(series) >= 2:
                    current_price = series.iloc[-1]
                    prev_close = series.iloc[-2]
                    change = current_price - prev_close
                    pct_change = (change / prev_close) * 100
                    
                    color_class = "t-green" if change >= 0 else "t-red"
                    arrow = "▲" if change >= 0 else "▼"
                    sign = "+" if change >= 0 else ""
                    
                    if name in ["Gold", "USD/INR"]:
                        fmt = f"{current_price:,.2f}"
                        if name == "Gold": fmt = f"${current_price:,.2f}"
                    else:
                        fmt = f"{current_price:,.2f}"

                    live_data[name] = {
                        "price": fmt,
                        "change": f"{sign}{change:,.2f}",
                        "pct": f"{pct_change:.2f}%",
                        "color": color_class,
                        "arrow": arrow,
                        "raw_change": change
                    }
                else:
                    live_data[name] = {"price": "0.00", "change": "0.00", "pct": "0.00%", "color": "t-green", "arrow": "-", "raw_change": 0}
            except Exception:
                 live_data[name] = {"price": "Error", "change": "0.00", "pct": "0.00%", "color": "t-red", "arrow": "-", "raw_change": 0}
    except Exception as e:
        return None
    return live_data

@st.cache_data(ttl=60)
def get_live_stock_list_data():
    """Fetches data for 'Today's Stocks'"""
    base_logo_url = "https://www.google.com/s2/favicons?domain={}&sz=128"
    stock_list = {
        "Union Bank": {"symbol": "UNIONBANK.NS", "code": "UNIONBANK", "logo": base_logo_url.format("unionbankofindia.co.in")},
        "Vedanta Ltd": {"symbol": "VEDL.NS", "code": "VEDL", "logo": base_logo_url.format("vedantalimited.com")},
        "Hindustan Zinc": {"symbol": "HINDZINC.NS", "code": "HINDZINC", "logo": base_logo_url.format("hzlindia.com")},
        "Tata Steel Ltd": {"symbol": "TATASTEEL.NS", "code": "TATASTEEL", "logo": base_logo_url.format("tatasteel.com")},
        "Indian Bank": {"symbol": "INDIANB.NS", "code": "INDIANB", "logo": base_logo_url.format("indianbank.in")}
    }
    results = {}
    try:
        symbols = [s["symbol"] for s in stock_list.values()]
        data = yf.download(symbols, period="5d", interval="1d", progress=False)
        if isinstance(data.columns, pd.MultiIndex): closes = data['Close']
        else: closes = data['Close']

        for name, info in stock_list.items():
            sym = info["symbol"]
            try:
                if sym in closes.columns:
                    series = closes[sym].dropna()
                    if len(series) >= 2:
                        curr = series.iloc[-1]
                        prev = series.iloc[-2]
                        pct = ((curr - prev) / prev) * 100
                        color = "#166534" if pct >= 0 else "#991B1B"
                        arrow = "▲" if pct >= 0 else "▼"
                        results[name] = {"price": "₹{:,.2f}".format(curr), "pct": f"{arrow} {pct:.2f}%", "color": color, "code": info["code"], "logo": info["logo"]}
                    else: results[name] = {"price": "₹0.00", "pct": "0.00%", "color": "#166534", "code": info["code"], "logo": info["logo"]}
                else: results[name] = {"price": "₹0.00", "pct": "0.00%", "color": "#166534", "code": info["code"], "logo": info["logo"]}
            except: results[name] = {"price": "Error", "pct": "0.00%", "color": "#991B1B", "code": info["code"], "logo": info["logo"]}
    except: return None
    return results

@st.cache_data(ttl=60)
def get_live_mf_data():
    """Fetches proxy data for Mutual Funds"""
    base_logo_url = "https://www.google.com/s2/favicons?domain={}&sz=128"
    mf_proxies = {
        "Top Tax Savers": {"symbol": "HDFCBANK.NS", "label": "Top Tax Savers", "logo": base_logo_url.format("hdfcbank.com")}, 
        "Long Term Compounders": {"symbol": "TITAN.NS", "label": "Long Term Compounders", "logo": base_logo_url.format("titan.co.in")}, 
        "Concentrated Bets": {"symbol": "BAJFINANCE.NS", "label": "Concentrated Bets", "logo": base_logo_url.format("bajajfinserv.in")}, 
        "High Dividend Yield": {"symbol": "VEDL.NS", "label": "High Dividend Yield", "logo": base_logo_url.format("vedantalimited.com")},
        "Bluechip Focus": {"symbol": "SBIN.NS", "label": "Bluechip Focus", "logo": base_logo_url.format("sbi.co.in")} 
    }
    results = {}
    try:
        symbols = [s["symbol"] for s in mf_proxies.values()]
        data = yf.download(symbols, period="5d", interval="1d", progress=False)
        if isinstance(data.columns, pd.MultiIndex): closes = data['Close']
        else: closes = data['Close']

        for name, info in mf_proxies.items():
            sym = info["symbol"]
            try:
                if sym in closes.columns:
                    series = closes[sym].dropna()
                    if len(series) >= 2:
                        curr = series.iloc[-1]
                        prev = series.iloc[-2]
                        pct = ((curr - prev) / prev) * 100
                        color = "#166534" if pct >= 0 else "#991B1B"
                        arrow = "▲" if pct >= 0 else "▼"
                        results[name] = {"val": f"{arrow} {pct:.2f}%", "color": color, "logo": info["logo"]}
                    else: results[name] = {"val": "0.00%", "color": "#166534", "logo": info["logo"]}
                else: results[name] = {"val": "0.00%", "color": "#166534", "logo": info["logo"]}
            except: results[name] = {"val": "0.00%", "color": "#991B1B", "logo": info["logo"]}
    except: return None
    return results

def get_logo_url(symbol):
    """Helper to get logo URL"""
    base_logo = "https://www.google.com/s2/favicons?domain={}&sz=128"
    domains = {
        "RELIANCE": "ril.com", "TCS": "tcs.com", "HDFCBANK": "hdfcbank.com", "INFY": "infosys.com",
        "ICICIBANK": "icicibank.com", "SBIN": "sbi.co.in", "BHARTIARTL": "airtel.in", "ITC": "itcportal.com",
        "KOTAKBANK": "kotak.com", "LT": "larsentoubro.com", "AXISBANK": "axisbank.com", "HINDUNILVR": "hul.co.in",
        "BAJFINANCE": "bajajfinserv.in", "MARUTI": "marutisuzuki.com", "TITAN": "titan.co.in",
        "SUNPHARMA": "sunpharma.com", "TATAMOTORS": "tatamotors.com", "ULTRACEMCO": "ultratechcement.com",
        "ASIANPAINT": "asianpaints.com", "WIPRO": "wipro.com", "ZOMATO": "zomato.com", "PAYTM": "paytm.com",
        "ADANIENT": "adanienterprises.com", "M&M": "mahindra.com", "JSWSTEEL": "jsw.in", "ONGC": "ongcindia.com",
        "COALINDIA": "coalindia.in", "NTPC": "ntpc.co.in"
    }
    clean_sym = symbol.replace(".NS", "")
    domain = domains.get(clean_sym)
    if domain: return base_logo.format(domain)
    return ""

# =========================================================
# PAGE 1: LANDING PAGE
# =========================================================
if st.session_state['page'] == 'landing':
    st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');
        
        /* UPDATED BACKGROUND: Pale Magenta version */
        [data-testid="stAppViewContainer"] { background: linear-gradient(135deg, #A2D9FC 0%, #4DA6E3 100%)  !important; }
        
        h1 a, h2 a, h3 a { display: none !important; pointer-events: none !important; opacity: 0 !important; }
        .floating-container { position: fixed; top: 0; left: 0; width: 100%; height: 100%; overflow: hidden; z-index: 0; pointer-events: none; }
        .floating-page { position: absolute; bottom: -150px; width: 60px; height: 85px; border-radius: 8px; box-shadow: 0 4px 15px rgba(0,0,0,0.1); animation: floatUp linear infinite; opacity: 0; color: rgba(255, 255, 255, 0.85); font-weight: 900; font-size: 32px; display: flex; align-items: center; justify-content: center; font-family: 'Arial', sans-serif; text-shadow: 0 1px 3px rgba(0,0,0,0.1); }
        @keyframes floatUp { 0% { transform: translateY(0) translateX(0) rotate(0deg) scale(1); opacity: 0; } 10% { opacity: 0.9; } 80% { opacity: 0.9; } 100% { transform: translateY(-120vh) translateX(20vw) rotate(180deg) scale(1.2); opacity: 0; } }
        .fp-1 { left: 5%; background-color: rgba(100, 180, 220, 0.85) !important; animation-duration: 15s; animation-delay: -2s; } 
        .fp-2 { left: 15%; width: 80px; height: 110px; background-color: rgba(240, 120, 140, 0.85) !important; animation-duration: 20s; animation-delay: -8s; font-size: 40px; } 
        .fp-3 { left: 25%; background-color: rgba(80, 200, 120, 0.85) !important; animation-duration: 18s; animation-delay: -12s; } 
        .fp-4 { background-color: rgba(255, 180, 100, 0.85) !important; animation-delay: -5s; } 
        .fp-5 { background-color: rgba(180, 160, 255, 0.85) !important; animation-delay: -15s; } 
        .fp-6 { background-color: rgba(100, 180, 220, 0.85) !important; animation-delay: -9s; } 
        .fp-7 { background-color: rgba(240, 120, 140, 0.85) !important; animation-delay: -3s; } 
        .fp-8 { background-color: rgba(80, 200, 120, 0.85) !important; animation-delay: -11s; } 
        .fp-9 { background-color: rgba(255, 180, 100, 0.85) !important; animation-delay: -6s; } 
        
        .glass-card { 
            background: rgba(255, 255, 255, 0.25) !important; 
            backdrop-filter: blur(15px) !important; 
            border: 1px solid rgba(255, 255, 255, 0.4) !important; 
            border-radius: 24px; 
            padding: 80px; 
            text-align: center; 
            max-width: 850px; 
            margin: 100px auto 0 auto; 
            box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.05); 
            position: relative; 
            z-index: 10; 
        }
        
        h1 { color: #0f172a !important; font-family: 'Manrope', sans-serif !important; font-weight: 800 !important; font-size: 4rem !important; }
        p { color: #334155 !important; font-size: 1.4rem !important; font-weight: 600 !important; }
        div.stButton > button { background: rgba(0, 0, 0, 0.7) !important; backdrop-filter: blur(12px) !important; font-size: 1.1rem !important; font-weight: 600 !important; padding: 14px 30px !important; border-radius: 50px !important; border: 1px solid rgba(255, 255, 255, 0.1) !important; box-shadow: 0 10px 25px rgba(0,0,0,0.1) !important; transform: translateY(-80px) !important; position: relative; z-index: 999; }
        div.stButton > button:hover { transform: translateY(-82px) scale(1.02) !important; background: black !important; } div.stButton > button p { color: #FFFFFF !important; }
        [data-testid="stHeader"], [data-testid="stSidebar"] { display: none; }
    </style>
    <div class="floating-container">
        <div class="floating-page fp-1">$</div><div class="floating-page fp-2">₹</div><div class="floating-page fp-3">€</div>
        <div class="floating-page fp-4" style="left:35%; animation-duration:12s;">£</div><div class="floating-page fp-5" style="left:45%; animation-duration:18s;">¥</div><div class="floating-page fp-6" style="left:55%; animation-duration:14s;">₿</div>
        <div class="floating-page fp-7" style="left:70%; animation-duration:16s;">$</div><div class="floating-page fp-8" style="left:85%; animation-duration:13s;">₹</div><div class="floating-page fp-9" style="left:95%; animation-duration:19s;">€</div>
    </div>
    <div class="glass-card">
        <h1>
            <svg width="60" height="60" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round" style="vertical-align: middle; margin-top: -12px; margin-right: 15px;">
                <path d="M12 3L14.31 6.31L17.69 4.69L17.69 8.31L21 10.62L18.31 13.31L19.31 17L15.69 17L13.31 20.31L10 18.69L6.69 20.31L7.69 17L4.06 17L5.06 13.31L2.38 10.62L5.69 8.31L5.69 4.69L9.06 6.31L12 3Z" />
                <circle cx="12" cy="12" r="3" />
            </svg>Quant-AI
        </h1>
        <p>Your Personal Algorithmic Trading Terminal.<br><span style="font-size: 1rem; opacity: 0.8;">Powered by Deep Learning & Real-Time Analytics</span></p>
    </div>
    """, unsafe_allow_html=True)
    c1, c2, c3 = st.columns([1, 0.4, 1])
    with c2:
        if st.button("Proceed", use_container_width=True):
            st.session_state['page'] = 'app'
            st.rerun()

# =========================================================
# PAGE 2: DASHBOARD
# =========================================================
elif st.session_state['page'] == 'app':
    
    current_selection = st.session_state.get('selected_stock', 'RELIANCE')
    market_data = get_live_market_data(extra_symbol=current_selection)
    list_data = get_live_stock_list_data()
    mf_data = get_live_mf_data()

    if market_data is None:
        market_data = {"NIFTY 50": {"price": "25,000", "change": "0", "pct": "0%", "color": "t-green", "arrow": "▲", "raw_change": 0}, "SENSEX": {"price": "80,000", "change": "0", "pct": "0%", "color": "t-green", "arrow": "▲", "raw_change": 0}, "RELIANCE": {"price": "2,400", "change": "0", "pct": "0%", "color": "t-green", "arrow": "▲", "raw_change": 0}, "USD/INR": {"price": "83.00", "change": "0", "pct": "0%", "color": "t-green", "arrow": "▲", "raw_change": 0}, "Gold": {"price": "60,000", "change": "0", "pct": "0%", "color": "t-green", "arrow": "▲", "raw_change": 0}}
    
    if list_data is None:
        base_url = "https://www.google.com/s2/favicons?domain={}&sz=128"
        list_data = {
            "Union Bank": {"price": "₹179.27", "pct": "▲ 7.87%", "color": "#166534", "code": "UNIONBANK", "logo": base_url.format("unionbankofindia.co.in")},
            "Vedanta Ltd": {"price": "₹675.75", "pct": "▲ 6.05%", "color": "#166534", "code": "VEDL", "logo": base_url.format("vedantalimited.com")},
            "Hindustan Zinc": {"price": "₹654.20", "pct": "▲ 3.87%", "color": "#166534", "code": "HINDZINC", "logo": base_url.format("hzlindia.com")},
            "Tata Steel Ltd": {"price": "₹189.25", "pct": "▲ 3.66%", "color": "#166534", "code": "TATASTEEL", "logo": base_url.format("tatasteel.com")},
            "Indian Bank": {"price": "₹846.40", "pct": "▲ 3.50%", "color": "#166534", "code": "INDIANB", "logo": base_url.format("indianbank.in")}
        }

    if mf_data is None:
        base_url = "https://www.google.com/s2/favicons?domain={}&sz=128"
        mf_data = {
            "Top Tax Savers": {"val": "▲ 1.2%", "color": "#166534", "logo": base_url.format("hdfcbank.com")},
            "Long Term Compounders": {"val": "▲ 0.8%", "color": "#166534", "logo": base_url.format("titan.co.in")},
            "Concentrated Bets": {"val": "▼ 0.5%", "color": "#991B1B", "logo": base_url.format("bajajfinserv.in")},
            "High Dividend Yield": {"val": "▲ 2.1%", "color": "#166534", "logo": base_url.format("vedantalimited.com")},
            "Bluechip Focus": {"val": "▲ 1.5%", "color": "#166534", "logo": base_url.format("sbi.co.in")}
        }

    # --- CSS ---
    st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;700&display=swap');
        .block-container { padding: 0 !important; max-width: 100% !important; }
        [data-testid="stAppViewContainer"] { background-color: #E3E6EA !important; overflow-x: hidden; }
        * { font-family: 'Plus Jakarta Sans', sans-serif !important; }
        .mc-price, .t-item, .lr-name span, .mc-change, .lr-tick, .stat-value { font-family: 'JetBrains Mono', monospace !important; }
        
        .ticker-wrap-outer { width: 100vw; position: relative; left: 50%; right: 50%; margin-left: -50vw; margin-right: -50vw; background-color: #0F172A; border-bottom: 1px solid #334155; height: 40px; overflow: hidden; }
        .ticker-wrap-inner { width: 100%; max-width: 1400px; margin: 0 auto; height: 100%; position: relative; }
        .ticker-move { display: inline-block; white-space: nowrap; animation: scroll-left 25s linear infinite; height: 40px; line-height: 40px; position: absolute; left: 0; }
        .ticker-item { display: inline-block; padding: 0 30px; font-size: 13px; font-weight: 500; color: #E2E8F0; }
        @keyframes scroll-left { 0% { transform: translateX(100vw); } 100% { transform: translateX(-100%); } }
        .t-green { color: #4ADE80; } .t-red { color: #F87171; }

        .tt-nav { background: #0F172A; height: 64px; width: 100%; display: flex; align-items: center; justify-content: flex-start; padding: 0 5%; border-bottom: 1px solid #E2E8F0; position: sticky; top: 0; z-index: 100; gap: 40px; }
        .nav-logo { font-weight: 800; font-size: 20px; color:white ; letter-spacing: -0.5px; white-space: nowrap; display: flex; align-items: center; }
        
        .nav-search-fake { background: #1E293B; border: 1px solid #E2E8F0; border-radius: 8px; width: 350px; height: 38px; display: flex; align-items: center; padding: 0 12px; color: #94A3B8; font-size: 13px; font-weight: 500; overflow: hidden; }
        .scrolling-words-container { flex: 1; height: 30px; overflow: hidden; display: flex; align-items: center; margin-left: 5px; position: relative; }
        .scrolling-words-inner { animation: scrollUp 10s ease-in-out infinite; display: flex; flex-direction: column; }
        .scrolling-word { height: 30px; min-height: 30px; line-height: 30px; display: flex; align-items: center; color: #94A3B8; font-weight: 600; white-space: nowrap; }
        
        @keyframes scrollUp {
            0%, 20% { transform: translateY(0px); }
            25%, 45% { transform: translateY(-30px); }
            50%, 70% { transform: translateY(-60px); }
            75%, 95% { transform: translateY(-90px); }
            100% { transform: translateY(-120px); }
        }

        .nav-links-container { display: flex; gap: 45px; align-items: center; }
        .nav-item { font-size: 17px; font-weight: 700; color: #E2E8F0; cursor: pointer; display: flex; align-items: center; gap: 8px; white-space: nowrap; transition: color 0.2s; }
        .nav-item:hover { color: #2563EB; }
        
        .nav-btn { background: #FFFFFF; color: black; padding: 8px 20px; border-radius: 8px; font-size: 13px; font-weight: 700; border: none; cursor: pointer; margin-left: auto; transition: all 0.2s; }
        .nav-btn:hover { background: #F1F5F9; }

        .hero-section-outer { width: 100vw; position: relative; left: 50%; right: 50%; margin-left: -50vw; margin-right: -50vw; background: linear-gradient(180deg, #0F172A 0%, #1E293B 100%); border-bottom: 1px solid #334155; padding: 30px 0 20px 0; display: flex; justify-content: center; }
        .hero-section-inner { width: 100%; max-width: 1400px; padding: 0 10%; display: flex; justify-content: space-between; align-items: stretch; gap: 20px; color: white; }
        .market-card { background: rgba(255,255,255,0.05); border: 1px solid rgba(255,255,255,0.1); border-radius: 12px; padding: 24px; width: 32%; backdrop-filter: blur(5px); display: flex; flex-direction: column; justify-content: center; }
        .mc-title { font-size: 11px; color: #94A3B8; font-weight: 700; text-transform: uppercase; letter-spacing: 1px; margin-bottom: 5px; }
        .mc-price { font-size: 28px; font-weight: 600; color: #F8FAFC; letter-spacing: -1px; }
        .mc-change { font-size: 13px; font-weight: 500; margin-top: 4px; }
        .c-red { color: #EB5B3C; } .c-green { color: #00D09C; }

        .main-body { padding: 0 0 40px 0; max-width: 1400px; margin: 0 auto; margin-top: 10px; position: relative; z-index: 10; }
        .section-header { display: flex; justify-content: space-between; align-items: flex-end; margin-bottom: 15px; margin-top: 10px; }
        .st-title { font-size: 20px; font-weight: 700; color: #1E293B; letter-spacing: -0.5px; }
        .st-link { font-size: 13px; color: #2563EB; font-weight: 600; cursor: pointer; }
        .stat-box { background: white; padding: 20px; border-radius: 12px; border: 1px solid #E2E8F0; text-align: center; box-shadow: 0 2px 4px rgba(0,0,0,0.02); }
        .stat-label { font-size: 12px; color: #64748B; font-weight: 600; text-transform: uppercase; margin-bottom: 8px; }
        .stat-value { font-size: 20px; color: #0F172A; font-weight: 700; }
        .badge-buy { background-color: #DCFCE7; color: #166534; padding: 8px 16px; border-radius: 8px; font-weight: 800; }
        .badge-sell { background-color: #FEE2E2; color: #991B1B; padding: 8px 16px; border-radius: 8px; font-weight: 800; }
        .badge-hold { background-color: #F1F5F9; color: #475569; padding: 8px 16px; border-radius: 8px; font-weight: 800; }
        .grid-3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 24px; margin-bottom: 40px; }
        .info-card { background: white; border: 1px solid #E2E8F0; border-radius: 12px; padding: 20px; transition: all 0.2s ease; cursor: pointer; }
        .info-card:hover { transform: translateY(-3px); box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.05); border-color: #CBD5E1; }

        div.stButton > button, div[data-testid="stFormSubmitButton"] > button { background-color: #2563EB !important; color: white !important; border: none !important; border-radius: 50px !important; padding: 8px 0 !important; font-weight: 700 !important; font-size: 14px !important; box-shadow: 0 4px 10px rgba(37, 99, 235, 0.4) !important; width: 50% !important; display: block !important; margin: 0 auto !important; transition: all 0.2s ease-in-out !important; }
        div.stButton > button:hover, div[data-testid="stFormSubmitButton"] > button:hover { background-color: #1D4ED8 !important; transform: translateY(-2px) !important; box-shadow: 0 6px 15px rgba(37, 99, 235, 0.6) !important; color: white !important; }
        div.stButton > button:active, div[data-testid="stFormSubmitButton"] > button:active { transform: translateY(1px) !important; box-shadow: 0 2px 5px rgba(37, 99, 235, 0.3) !important; }

        .footer-container { background-color: #0F172A; color: #94A3B8; padding: 60px 10%; margin-top: 80px; font-size: 14px; border-top: 1px solid #1E293B; }
        .footer-grid { display: grid; grid-template-columns: 2fr 1fr 1fr 1fr 1fr; gap: 30px; }
        .footer-logo { font-weight: 800; font-size: 24px; color: white; margin-bottom: 20px; display: flex; align-items: center; text-decoration: none; }
        .footer-desc { line-height: 1.6; margin-bottom: 20px; max-width: 300px; }
        .footer-heading { font-weight: 700; color: white; margin-bottom: 20px; font-size: 14px; text-transform: uppercase; letter-spacing: 0.5px; }
        .footer-link { color: #94A3B8; text-decoration: none; display: block; margin-bottom: 12px; transition: color 0.2s; font-size: 14px; }
        .footer-link:hover { color: #2563EB; }
        .social-icons { display: flex; gap: 20px; margin-top: 20px; align-items: center; }
        .social-icon svg { width: 24px; height: 24px; fill: #94A3B8; transition: fill 0.2s; }
        .social-icon:hover svg { fill: #2563EB; }
        .footer-bottom { margin-top: 60px; padding-top: 20px; border-top: 1px solid #1E293B; display: flex; justify-content: center; align-items: center; font-size: 12px; gap: 20px; }
        [data-testid="stHeader"], [data-testid="stSidebar"] { display: none; }
    </style>
    """, unsafe_allow_html=True)

    # --- UI RENDER ---
    
    ticker_items = ""
    for name, data in market_data.items():
        ticker_items += f'<span class="ticker-item">{name} <span class="{data["color"]}">{data["price"]} {data["arrow"]} {data["pct"]}</span></span>'
    
    ticker_html = f"""
    <div class="ticker-wrap-outer">
        <div class="ticker-wrap-inner">
            <div class="ticker-move">
                {ticker_items * 2}
            </div>
        </div>
    </div>
    """
    st.markdown(ticker_html, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="tt-nav">
        <div class="nav-logo">
            <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" style="vertical-align: middle; margin-right: 10px;">
                <path d="M12 3L14.31 6.31L17.69 4.69L17.69 8.31L21 10.62L18.31 13.31L19.31 17L15.69 17L13.31 20.31L10 18.69L6.69 20.31L7.69 17L4.06 17L5.06 13.31L2.38 10.62L5.69 8.31L5.69 4.69L9.06 6.31L12 3Z" />
                <circle cx="12" cy="12" r="3" />
            </svg>Quant-AI
        </div>
        <div class="nav-search-fake">
            <span>🔍︎ Search for&nbsp;</span>
            <div class="scrolling-words-container">
                <div class="scrolling-words-inner">
                    <div class="scrolling-word">Stocks</div>
                    <div class="scrolling-word">Mutual Funds</div>
                    <div class="scrolling-word">ETFs</div>
                    <div class="scrolling-word">Indices</div>
                    <div class="scrolling-word">Stocks</div>
                </div>
            </div>
        </div>
        <div class="nav-links-container">
            <div class="nav-item"><span style="font-size:20px;">🛒</span> Portfolio</div>
            <div class="nav-item"><span style="font-size:20px;">₲</span> Gold</div>
            <div class="nav-item"><span style="font-size:20px;">🖵</span> Screener</div>
            <div class="nav-item"><span style="font-size:20px;">₹</span> Credit</div>
            <div class="nav-item"><span style="font-size:20px;">⋮</span> More</div>
        </div>
        <div style="margin-left:auto;">
            <button class="nav-btn">👤 Sign Up/Login</button>
        </div>
    </div>
    """, unsafe_allow_html=True)

    nifty_cls = "c-green" if market_data['NIFTY 50']['raw_change'] >= 0 else "c-red"
    sensex_cls = "c-green" if market_data['SENSEX']['raw_change'] >= 0 else "c-red"

    st.markdown(f"""
    <div class="hero-section-outer">
        <div class="hero-section-inner">
            <div class="market-card">
                <div class="mc-title">NIFTY 50</div>
                <div class="mc-price">{market_data['NIFTY 50']['price']}</div>
                <div class="mc-change {nifty_cls}">{market_data['NIFTY 50']['arrow']} {market_data['NIFTY 50']['change']} ({market_data['NIFTY 50']['pct']})</div>
            </div>
            <div class="market-card">
                <div class="mc-title">SENSEX</div>
                <div class="mc-price">{market_data['SENSEX']['price']}</div>
                <div class="mc-change {sensex_cls}">{market_data['SENSEX']['arrow']} {market_data['SENSEX']['change']} ({market_data['SENSEX']['pct']})</div>
            </div>
            <div class="market-card">
                <div class="mc-title">MARKET MOOD</div>
                <div class="mc-price" style="color:#EB5B3C; font-size:22px;">Extreme Fear</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    pad_left, main_content, pad_right = st.columns([0.8, 8.4, 0.8])

    with main_content:
        nifty_stroke = "#00D09C" if market_data['NIFTY 50']['raw_change'] >= 0 else "#EB5B3C"
        usd_stroke = "#00D09C" if market_data['USD/INR']['raw_change'] >= 0 else "#EB5B3C"
        gold_stroke = "#00D09C" if market_data['Gold']['raw_change'] >= 0 else "#EB5B3C"
        
        st.markdown('<div class="main-body">', unsafe_allow_html=True)
        st.markdown('<div class="section-header"><div class="st-title">Market & Sectors</div><div class="st-link">See All</div></div>', unsafe_allow_html=True)
        st.markdown(f"""
        <div class="grid-3">
            <div class="info-card">
                <div class="lr-name">NIFTY 50</div>
                <div class="lr-tick {market_data['NIFTY 50']['color']}">{market_data['NIFTY 50']['price']}</div>
                <div style="font-size:12px; font-weight:700; margin-top:5px; color:{nifty_stroke}">{market_data['NIFTY 50']['arrow']} {market_data['NIFTY 50']['pct']}</div>
                <svg width="100%" height="30" style="margin-top:10px;"><polyline points="0,25 20,20 40,22 60,10 80,15 100,5" style="fill:none;stroke:{nifty_stroke};stroke-width:2" /></svg>
            </div>
            <div class="info-card">
                <div class="lr-name">USD/INR</div>
                <div class="lr-tick {market_data['USD/INR']['color']}">{market_data['USD/INR']['price']}</div>
                 <div style="font-size:12px; font-weight:700; margin-top:5px; color:{usd_stroke}">{market_data['USD/INR']['arrow']} {market_data['USD/INR']['pct']}</div>
                <svg width="100%" height="30" style="margin-top:10px;"><polyline points="0,20 20,15 40,18 60,10 80,12 100,5" style="fill:none;stroke:{usd_stroke};stroke-width:2" /></svg>
            </div>
            <div class="info-card">
                <div class="lr-name">Gold</div>
                <div class="lr-tick {market_data['Gold']['color']}">${market_data['Gold']['price']}</div>
                 <div style="font-size:12px; font-weight:700; margin-top:5px; color:{gold_stroke}">{market_data['Gold']['arrow']} {market_data['Gold']['pct']}</div>
                <svg width="100%" height="30" style="margin-top:10px;"><polyline points="0,15 20,15 40,15 60,15 80,15 100,15" style="fill:none;stroke:{gold_stroke};stroke-width:2" /></svg>
            </div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="section-header" style="margin-top:20px;"><div class="st-title">Quant-AI Prediction Engine</div></div>', unsafe_allow_html=True)
        
        stock_options = [
            "RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK", "SBIN", "BHARTIARTL", "ITC", 
            "KOTAKBANK", "LT", "AXISBANK", "HINDUNILVR", "BAJFINANCE", "MARUTI", "TITAN", 
            "SUNPHARMA", "TATAMOTORS", "ULTRACEMCO", "ASIANPAINT", "WIPRO", "ZOMATO", "PAYTM",
            "ADANIENT", "M&M", "JSWSTEEL", "ONGC", "COALINDIA", "NTPC"
        ]
        
        with st.form(key="predict_form"):
            c1, c2, c3 = st.columns([1, 1, 1])
            with c1: 
                symbol = st.selectbox("Stock Symbol", stock_options, index=stock_options.index(st.session_state['selected_stock']))
            with c2: 
                horizon = st.selectbox("Prediction Horizon", ["Next Trading Day", "1 Week", "2 Weeks", "1 Month", "3 Months", "6 Months"])
            with c3: 
                st.write("")
                st.write("")
                run_btn = st.form_submit_button("Predict Stock", use_container_width=True)
        
        if run_btn:
            st.session_state['selected_stock'] = symbol
            
            with st.spinner(f"Analyzing {symbol}..."):
                try:
                    logo_url = get_logo_url(symbol)
                    ticker_symbol = f"{symbol}.NS"
                    df = yf.download(ticker_symbol, period='2y', interval='1d', progress=False)
                    
                    if isinstance(df.columns, pd.MultiIndex):
                        df.columns = df.columns.get_level_values(0)

                    if df.empty:
                        st.error("Error: No data found.")
                    else:
                        data = df.filter(['Close'])
                        dataset = data.values
                        training_data_len = int(np.ceil(len(dataset) * .95))
                        scaler = MinMaxScaler(feature_range=(0,1))
                        scaled_data = scaler.fit_transform(dataset)

                        train_data = scaled_data[0:int(training_data_len), :]
                        x_train, y_train = [], []
                        prediction_days = 60 

                        for i in range(prediction_days, len(train_data)):
                            x_train.append(train_data[i-prediction_days:i, 0])
                            y_train.append(train_data[i, 0])
                            
                        x_train, y_train = np.array(x_train), np.array(y_train)
                        x_train = np.reshape(x_train, (x_train.shape[0], x_train.shape[1], 1))

                        model = Sequential()
                        model.add(LSTM(units=50, return_sequences=True, input_shape=(x_train.shape[1], 1)))
                        model.add(LSTM(units=50, return_sequences=False))
                        model.add(Dense(units=25))
                        model.add(Dense(units=1))
                        model.compile(optimizer='adam', loss='mean_squared_error')
                        model.fit(x_train, y_train, batch_size=32, epochs=2, verbose=0)

                        last_60 = data[-60:].values
                        last_60_scaled = scaler.transform(last_60)
                        X_future = []
                        X_future.append(last_60_scaled)
                        X_future = np.array(X_future)
                        X_future = np.reshape(X_future, (X_future.shape[0], X_future.shape[1], 1))
                        
                        pred_scaled = model.predict(X_future)
                        pred_price = scaler.inverse_transform(pred_scaled)[0][0]
                        current_price = dataset[-1][0]
                        change_percent = ((pred_price - current_price) / current_price) * 100
                        
                        if change_percent > 1.0:
                            signal = "STRONG BUY"
                            badge_class = "badge-buy"
                        elif change_percent > 0.2:
                            signal = "BUY"
                            badge_class = "badge-buy"
                        elif change_percent < -1.0:
                            signal = "STRONG SELL"
                            badge_class = "badge-sell"
                        elif change_percent < -0.2:
                            signal = "SELL"
                            badge_class = "badge-sell"
                        else:
                            signal = "HOLD"
                            badge_class = "badge-hold"

                        st.write("")
                        s1, s2, s3, s4 = st.columns(4)
                        with s1: st.markdown(f'<div class="stat-box"><div class="stat-label">Current Price</div><div class="stat-value">₹{current_price:.2f}</div></div>', unsafe_allow_html=True)
                        with s2: st.markdown(f'<div class="stat-box"><div class="stat-label">Predicted Target</div><div class="stat-value" style="color:#2563EB">₹{pred_price:.2f}</div></div>', unsafe_allow_html=True)
                        with s3: st.markdown(f'<div class="stat-box"><div class="stat-label">Expected Return</div><div class="stat-value" style="color:{"#166534" if change_percent > 0 else "#991B1B"}">{change_percent:+.2f}%</div></div>', unsafe_allow_html=True)
                        with s4: st.markdown(f'<div class="stat-box"><div class="stat-label">AI Signal</div><span class="{badge_class}">{signal}</span></div>', unsafe_allow_html=True)
                        
                        st.write("")
                        st.markdown(f"""
                        <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 10px; background: white; padding: 10px; border-radius: 10px; border: 1px solid #E2E8F0;">
                            <img src="{logo_url}" style="width: 35px; height: 35px; border-radius: 50%; object-fit: contain;">
                            <h3 style="margin: 0; color: #0F172A; font-size: 18px;">{symbol} - Live Candle Chart & Prediction</h3>
                        </div>
                        """, unsafe_allow_html=True)

                        fig = go.Figure()
                        fig.add_trace(go.Candlestick(x=df.index, open=df['Open'], high=df['High'], low=df['Low'], close=df['Close'], name='Market Data'))
                        next_date = df.index[-1] + timedelta(days=1)
                        fig.add_trace(go.Scatter(x=[next_date], y=[pred_price], mode='markers', name='AI Target', marker=dict(color='#2563EB', size=14, symbol='diamond')))
                        
                        fig.update_layout(xaxis_title='Date', yaxis_title='Price (INR)', template='plotly_white', height=600, xaxis_rangeslider_visible=False, font=dict(family="Plus Jakarta Sans"), margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
                        st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})

                except Exception as e:
                    st.error(f"Error: {e}")

        st.markdown('<div class="section-header"><div class="st-title">Live Stock Chart</div></div>', unsafe_allow_html=True)
        chart_symbol = st.selectbox("Select Stock for Chart", stock_options)
        logo_url = get_logo_url(chart_symbol)

        with st.spinner(f"Loading chart for {chart_symbol}..."):
            try:
                chart_data = yf.download(f"{chart_symbol}.NS", period="3mo", interval="1d", progress=False)
                if isinstance(chart_data.columns, pd.MultiIndex):
                    chart_data.columns = chart_data.columns.droplevel(1)

                if not chart_data.empty:
                    st.markdown(f"""
                    <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 10px; background: white; padding: 10px; border-radius: 10px; border: 1px solid #E2E8F0;">
                        <img src="{logo_url}" style="width: 35px; height: 35px; border-radius: 50%; object-fit: contain;">
                        <h3 style="margin: 0; color: #0F172A; font-size: 18px;">{chart_symbol} - Live Candlestick Chart</h3>
                    </div>
                    """, unsafe_allow_html=True)
                    fig = go.Figure(data=[go.Candlestick(x=chart_data.index, open=chart_data['Open'], high=chart_data['High'], low=chart_data['Low'], close=chart_data['Close'], increasing_line_color= '#00D09C', decreasing_line_color= '#EB5B3C')])
                    fig.update_layout(xaxis_title='Date', yaxis_title='Price (INR)', template='plotly_white', height=500, margin=dict(l=20, r=20, t=20, b=20), font=dict(family="Plus Jakarta Sans"), hovermode="x unified", xaxis_rangeslider_visible=False)
                    st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})
            except Exception as e:
                st.error(f"Error loading chart: {e}")

        st.markdown('<div class="section-header"><div class="st-title">Market Pulse</div></div>', unsafe_allow_html=True)
        col_list_1, col_list_2 = st.columns(2)

        with col_list_1:
            st.markdown('<div style="font-size:16px; font-weight:700; margin-bottom:10px; color:#1E293B;">Today\'s Stocks</div>', unsafe_allow_html=True)
            list_html = '<div style="background: white; border: 1px solid #E2E8F0; border-radius: 12px; overflow: hidden; box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);">'
            for name, info in list_data.items():
                list_html += f"""<div style="display:flex; justify-content:space-between; align-items:center; padding:10px 15px; border-bottom:1px solid #F1F5F9;"><div style="display:flex; align-items:center; gap:10px;"><img src="{info['logo']}" style="width:32px; border-radius:50%;"><div><div style="font-size:13px; font-weight:700; color:#1E293B;">{name}</div><div style="font-size:10px; color:#64748B; font-family:'JetBrains Mono';">{info['code']}</div></div></div><div style="text-align:right;"><div style="font-size:13px; font-weight:700; font-family:'JetBrains Mono';">{info['price']}</div><div style="font-size:10px; color:{info['color']}; font-weight:600;">{info['pct']}</div></div></div>"""
            st.markdown(list_html + '</div>', unsafe_allow_html=True)

        with col_list_2:
            st.markdown('<div style="font-size:16px; font-weight:700; margin-bottom:10px; color:#1E293B;">Mutual Fund Screens</div>', unsafe_allow_html=True)
            mf_html = '<div style="background: white; border: 1px solid #E2E8F0; border-radius: 12px; overflow: hidden; box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);">'
            for name, info in mf_data.items():
                mf_html += f"""<div style="display:flex; justify-content:space-between; align-items:center; padding:13px 15px; border-bottom:1px solid #F1F5F9;"><div style="display:flex; align-items:center; gap:10px;"><img src="{info['logo']}" style="width:32px; border-radius:50%;"><div style="font-size:13px; font-weight:600; color:#1E293B;">{name}</div></div><div style="display:flex; align-items:center; gap:8px;"><span style="font-size:11px; font-weight:700; color:{info['color']}">{info['val']}</span><span style="font-family:'JetBrains Mono'; color:#64748B;">›</span></div></div>"""
            st.markdown(mf_html + '</div>', unsafe_allow_html=True)

    st.markdown("""
<div class="footer-container">
    <div class="footer-grid">
        <div>
            <a href="#" class="footer-logo">
                <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" style="vertical-align: middle; margin-right: 10px;">
                    <path d="M12 3L14.31 6.31L17.69 4.69L17.69 8.31L21 10.62L18.31 13.31L19.31 17L15.69 17L13.31 20.31L10 18.69L6.69 20.31L7.69 17L4.06 17L5.06 13.31L2.38 10.62L5.69 8.31L5.69 4.69L9.06 6.31L12 3Z" />
                    <circle cx="12" cy="12" r="3" />
                </svg>Quant-AI
            </a>
            <p class="footer-desc">Quant-AI provides data, information & content for Indian stocks, mutual funds, ETFs & indices.</p>
            <div class="social-icons">
                <a href="https://www.instagram.com/_rohanxlx_?igsh=MXY2ZXhwMXZmbWVkbQ==" target="_blank" class="social-icon"><svg viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg"><path d="M12 2.163c3.204 0 3.584.012 4.85.07 3.252.148 4.771 1.691 4.919 4.919.058 1.265.069 1.645.069 4.849 0 3.205-.012 3.584-.069 4.849-.149 3.225-1.664 4.771-4.919 4.919-1.266.058-1.644.07-4.85.07-3.204 0-3.584-.012-4.849-.07-3.26-.149-4.771-1.699-4.919-4.92-.058-1.265-.07-1.644-.07-4.849 0-3.204.013-3.583.07-4.849.149-3.227 1.664-4.771 4.919-4.919 1.266-.057 1.645-.069 4.849-.069zm0-2.163c-3.259 0-3.667.014-4.947.072-4.358.2-6.78 2.618-6.98 6.98-.059 1.281-.073 1.689-.073 4.948 0 3.259.014 3.668.072 4.948.2 4.358 2.618 6.78 6.98 6.98 1.281.058 1.689.072 4.948.072 3.259 0 3.668-.014 4.948-.072 4.354-.2 6.782-2.618 6.979-6.98.059-1.28.073-1.689.073-4.948 0-3.259-.014-3.667-.072-4.947-.196-4.354-2.617-6.78-6.979-6.98-1.281-.059-1.69-.073-4.949-.073zm0 5.838c-3.403 0-6.162 2.759-6.162 6.162s2.759 6.163 6.162 6.163 6.162-2.759 6.162-6.163c0-3.403-2.759-6.162-6.162-6.162zm0 10.162c-2.209 0-4-1.79-4-4 0-2.209 1.791-4 4-4s4 1.791 4 4c0 2.21-1.791 4-4 4zm6.406-11.845c-.796 0-1.441.645-1.441 1.44s.645 1.44 1.441 1.44c.795 0 1.439-.645 1.439-1.44s-.644-1.44-1.439-1.44z"/></svg></a>
                <a href="https://www.linkedin.com/in/rohan-kale-24a436259" target="_blank" class="social-icon"><svg viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg"><path d="M19 0h-14c-2.761 0-5 2.239-5 5v14c0 2.761 2.239 5 5 5h14c2.762 0 5-2.239 5-5v-14c0-2.761-2.238-5-5-5zm-11 19h-3v-11h3v11zm-1.5-12.268c-.966 0-1.75-.79-1.75-1.764s.784-1.764 1.75-1.764 1.75.79 1.75 1.764-.783 1.764-1.75 1.764zm13.5 12.268h-3v-5.604c0-3.368-4-3.113-4 0v5.604h-3v-11h3v1.765c1.396-2.586 7-2.777 7 2.476v6.759z"/></svg></a>
                <a href="mailto:rohankale179@gmail.com" class="social-icon"><svg viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg"><path d="M20 4H4c-1.1 0-1.99.9-1.99 2L2 18c0 1.1.9 2 2 2h16c1.1 0 2-.9 2-2V6c0-1.1-.9-2-2-2zm0 4l-8 5-8-5V6l8 5 8-5v2z"/></svg></a>
            </div>
        </div>
        <div>
            <div class="footer-heading">Tools</div>
            <a href="#" class="footer-link">Stock Screener</a>
            <a href="#" class="footer-link">MF Screener</a>
        </div>
        <div>
            <div class="footer-heading">Company</div>
            <a href="#" class="footer-link">Privacy Policy</a>
            <a href="#" class="footer-link">Terms</a>
        </div>
    </div>
    <div class="footer-bottom">
        <div>© 2026 Quant-AI Inc. Developed by <strong>Rohan Kale</strong> ❤️</div>
    </div>
</div>
""", unsafe_allow_html=True)