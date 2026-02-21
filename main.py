# app_full.py
"""
Market Translator + Top Movers
- Run with: streamlit run app_full.py
- Replace OPENAI_API_KEY env var and SEC_USER_AGENT email before running.
"""

import os
import time
import math
import threading
import sqlite3
import requests
import yfinance as yf
import pandas as pd
import numpy as np
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from openai import OpenAI
from sklearn.metrics.pairwise import cosine_similarity
import streamlit as st
import plotly.express as px
import xml.etree.ElementTree as ET
from bs4 import BeautifulSoup

# FastAPI imports
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
import uvicorn

# === CONFIG ===
SEC_USER_AGENT = "MarketTranslator/1.0 (your_email@example.com)"  # <-- replace with your contact email
SEC_BASE = "https://www.sec.gov"
FORM4_FEED = f"{SEC_BASE}/cgi-bin/browse-edgar?action=getcurrent&type=4&count=200&output=atom"
FORM13F_FEED = f"{SEC_BASE}/cgi-bin/browse-edgar?action=getcurrent&type=13F-HR&count=200&output=atom"
FETCH_SLEEP = 0.5  # polite delay between SEC requests

DB_PATH = "filings.db"

# === OPENAI SETUP ===
openai = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# === EXAMPLE TICKERS ===
TICKERS = [
    "SPY", "QQQ", "VGT", "ARKK",
    "NVDA", "MSFT", "GOOGL", "AMD", "META", "AAPL",
    "ICLN", "PBW", "FAN", "ENPH", "TSLA"
]

# === UTILITIES ===

def sec_get(url, params=None):
    """GET with SEC-friendly headers and basic retry."""
    headers = {"User-Agent": SEC_USER_AGENT, "Accept": "application/xml, application/atom+xml, text/html"}
    for attempt in range(3):
        try:
            r = requests.get(url, headers=headers, params=params, timeout=20)
            r.raise_for_status()
            time.sleep(FETCH_SLEEP)
            return r.text
        except Exception as e:
            print(f"[SEC] request error ({attempt+1}/3) for {url}: {e}")
            time.sleep(1 + attempt)
    return None

def parse_atom_feed(atom_xml):
    entries = []
    if not atom_xml:
        return entries
    try:
        root = ET.fromstring(atom_xml)
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        for entry in root.findall("atom:entry", ns):
            title = entry.find("atom:title", ns).text if entry.find("atom:title", ns) is not None else ""
            updated = entry.find("atom:updated", ns).text if entry.find("atom:updated", ns) is not None else ""
            link_el = entry.find("atom:link", ns)
            link = link_el.get("href") if link_el is not None else ""
            entries.append({"title": title, "updated": updated, "link": link})
    except Exception:
        # fallback: parse with BeautifulSoup
        soup = BeautifulSoup(atom_xml or "", "xml")
        for entry in soup.find_all("entry"):
            title = entry.title.string if entry.title else ""
            updated = entry.updated.string if entry.updated else ""
            link = entry.link.get("href") if entry.link else ""
            entries.append({"title": title, "updated": updated, "link": link})
    return entries

def fetch_recent_form4_entries(count=200):
    xml = sec_get(FORM4_FEED)
    return parse_atom_feed(xml)

def fetch_recent_13f_entries(count=200):
    xml = sec_get(FORM13F_FEED)
    return parse_atom_feed(xml)

def fetch_filing_document_html(filing_link):
    """Given an EDGAR filing page link, fetch the primary filing document content."""
    page = sec_get(filing_link)
    if not page:
        return None
    soup = BeautifulSoup(page, "html.parser")
    doc_link = None
    # Look for the documents table first
    for a in soup.select("table.tableFile a"):
        href = a.get("href")
        if href and (href.endswith(".xml") or href.endswith(".htm") or href.endswith(".html") or href.endswith(".txt")):
            doc_link = href
            break
    # fallback: any archive link
    if not doc_link:
        for a in soup.find_all("a"):
            href = a.get("href", "")
            if "/Archives/" in href:
                doc_link = href
                break
    if not doc_link:
        return None
    if doc_link.startswith("/"):
        doc_link = SEC_BASE + doc_link
    return sec_get(doc_link)

def safe_float(x):
    try:
        return float(x)
    except Exception:
        return 0.0

def parse_form4_from_xml(xml_text):
    """Parse Form 4 content and extract transactions."""
    results = []
    if not xml_text:
        return results
    try:
        root = ET.fromstring(xml_text)
        issuer_name = ""
        issuer = root.find(".//issuer")
        if issuer is not None and issuer.find(".//issuerName") is not None:
            issuer_name = issuer.find(".//issuerName").text.strip()
        for ro in root.findall(".//reportingOwner"):
            name_el = ro.find(".//rptOwnerName")
            owner_name = name_el.text.strip() if name_el is not None and name_el.text else ""
            for trans in root.findall(".//nonDerivativeTransaction"):
                try:
                    trans_code = trans.find(".//transactionCoding/transactionCode")
                    trans_type = trans_code.text.strip() if trans_code is not None and trans_code.text else ""
                    shares_el = trans.find(".//transactionAmounts/transactionShares")
                    price_el = trans.find(".//transactionAmounts/transactionPricePerShare")
                    date_el = trans.find(".//transactionDate/value")
                    shares = safe_float(shares_el.text) if shares_el is not None and shares_el.text else 0.0
                    price = safe_float(price_el.text) if price_el is not None and price_el.text else 0.0
                    date = date_el.text if date_el is not None and date_el.text else ""
                    results.append({
                        "insider": owner_name or "Unknown",
                        "company": issuer_name or "",
                        "transaction_type": trans_type,
                        "shares": shares,
                        "price": price,
                        "date": date
                    })
                except Exception:
                    continue
    except ET.ParseError:
        # fallback: heuristic extraction
        soup = BeautifulSoup(xml_text, "html.parser")
        text = soup.get_text(separator="\n")
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        for i, line in enumerate(lines[:400]):
            if "Reporting Owner" in line or "REPORTING OWNER" in line:
                owner = lines[i+1] if i+1 < len(lines) else "Unknown"
                results.append({
                    "insider": owner,
                    "company": "",
                    "transaction_type": "",
                    "shares": 0.0,
                    "price": 0.0,
                    "date": ""
                })
    return results

def parse_13f_from_xml(xml_text):
    if not xml_text:
        return None
    try:
        root = ET.fromstring(xml_text)
        manager_name = ""
        # Heuristic manager name search
        for tag in ["name", "reportingManager", "nameOfIssuer", "nameOfFiler"]:
            el = root.find(".//" + tag)
            if el is not None and el.text:
                manager_name = el.text.strip()
                break
        holdings = []
        for info in root.findall(".//infoTable"):
            try:
                name = info.find("nameOfIssuer").text.strip() if info.find("nameOfIssuer") is not None else ""
                cusip = info.find("cusip").text.strip() if info.find("cusip") is not None else ""
                value = safe_float(info.find("value").text) if info.find("value") is not None and info.find("value").text else 0.0
                shrs_el = info.find("shrsOrPrnAmt/shrsOrPrnAmt")
                shares = safe_float(shrs_el.text) if shrs_el is not None and shrs_el.text else 0.0
                holdings.append({"name": name, "cusip": cusip, "value": value, "shares": shares})
            except Exception:
                continue
        return {"manager_name": manager_name or "Unknown Manager", "holdings": holdings}
    except ET.ParseError:
        soup = BeautifulSoup(xml_text, "html.parser")
        text = soup.get_text(separator="\n")
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        manager_name = lines[0] if lines else "Unknown Manager"
        return {"manager_name": manager_name, "holdings": []}

# === AGGREGATION / RANKING ===

def build_top_investors_from_form4(entries, top_n=200):
    counter = Counter()
    weight_by_insider = defaultdict(float)
    details = defaultdict(list)
    for e in entries:
        link = e.get("link")
        if not link:
            continue
        doc = fetch_filing_document_html(link)
        if not doc:
            continue
        trans_list = parse_form4_from_xml(doc)
        for t in trans_list:
            name = t.get("insider") or "Unknown"
            shares = t.get("shares", 0.0)
            price = t.get("price", 0.0)
            value = shares * price
            score = math.log1p(value)
            counter[name] += 1
            weight_by_insider[name] += score
            details[name].append({
                "company": t.get("company"),
                "type": t.get("transaction_type"),
                "shares": shares,
                "price": price,
                "value": value,
                "date": t.get("date"),
                "link": link
            })
    ranked = []
    for name, cnt in counter.items():
        ranked.append({
            "name": name,
            "count": cnt,
            "weight": weight_by_insider[name],
            "details": details[name]
        })
    ranked.sort(key=lambda x: x["weight"], reverse=True)
    return ranked[:top_n]

def build_top_investors_from_13f(entries, top_n=200):
    counter = Counter()
    weight_by_manager = defaultdict(float)
    details = defaultdict(list)
    for e in entries:
        link = e.get("link")
        if not link:
            continue
        doc = fetch_filing_document_html(link)
        if not doc:
            continue
        parsed = parse_13f_from_xml(doc)
        if not parsed:
            continue
        manager = parsed.get("manager_name") or "Unknown Manager"
        holdings = parsed.get("holdings", [])
        total_value = sum(h.get("value", 0.0) for h in holdings)
        score = math.log1p(total_value)
        counter[manager] += 1
        weight_by_manager[manager] += score
        details[manager].append({
            "total_value": total_value,
            "holdings_count": len(holdings),
            "sample_holding": holdings[0] if holdings else None,
            "link": link
        })
    ranked = []
    for name, cnt in counter.items():
        ranked.append({
            "name": name,
            "count": cnt,
            "weight": weight_by_manager[name],
            "details": details[name]
        })
    ranked.sort(key=lambda x: x["weight"], reverse=True)
    return ranked[:top_n]

def combine_and_rank(insiders_ranked, funds_ranked, top_n=100):
    combined = []
    for i in insiders_ranked:
        combined.append({"name": i["name"], "type": "Insider", "weight": i["weight"], "count": i["count"], "details": i["details"]})
    for f in funds_ranked:
        combined.append({"name": f["name"], "type": "Fund", "weight": f["weight"], "count": f["count"], "details": f["details"]})
    combined.sort(key=lambda x: x["weight"], reverse=True)
    return combined[:top_n]

# === MARKET DATA + EMBEDDINGS ===

def fetch_market_data(tickers):
    data = []
    for t in tickers:
        try:
            obj = yf.Ticker(t)
            info = {}
            try:
                info = obj.info or {}
            except Exception:
                info = {}
            data.append({
                "ticker": t,
                "name": info.get("shortName", "") or "",
                "sector": info.get("sector", "") or "",
                "industry": info.get("industry", "") or "",
                "description": info.get("longBusinessSummary", "") or "",
                "marketCap": info.get("marketCap", np.nan),
                "peRatio": info.get("trailingPE", np.nan),
                "oneYearReturn": info.get("52WeekChange", np.nan),
            })
        except Exception as e:
            print(f"[yfinance] Error fetching {t}: {e}")
    df = pd.DataFrame(data)
    if df.empty:
        df = pd.DataFrame(columns=["ticker","name","sector","industry","description","marketCap","peRatio","oneYearReturn"])
    df.fillna({"marketCap":0, "peRatio":0, "oneYearReturn":0}, inplace=True)
    return df

def get_embedding(text: str):
    if not text:
        return np.zeros(1536)
    try:
        response = openai.embeddings.create(model="text-embedding-3-large", input=text)
        # handle different SDK shapes
        if hasattr(response, "data") and len(response.data) > 0:
            return np.array(response.data[0].embedding)
        if isinstance(response, dict) and "data" in response and len(response["data"]) > 0:
            return np.array(response["data"][0]["embedding"])
    except Exception as e:
        print("[OpenAI] Embedding error:", e)
    return np.zeros(1536)

def rank_by_theme(df, theme):
    theme_vec = get_embedding(theme)
    desc_vecs = df["description"].apply(get_embedding).tolist()
    if len(desc_vecs) == 0:
        df["theme_score"] = 0.0
        df["total_score"] = 0.0
        return df
    try:
        similarities = cosine_similarity([theme_vec], desc_vecs)[0]
    except Exception:
        similarities = np.zeros(len(desc_vecs))
    df = df.copy()
    df["theme_score"] = similarities
    max_mc = df["marketCap"].max() if df["marketCap"].max() > 0 else 1
    df["score_marketCap"] = df["marketCap"] / (max_mc + 1)
    df["score_return"] = df["oneYearReturn"].fillna(0)
    df["score_pe_inv"] = df["peRatio"].apply(lambda x: 1/(x+1) if x>0 else 0)
    df["total_score"] = (
          df["theme_score"] * 0.5
        + df["score_marketCap"] * 0.2
        + df["score_return"] * 0.2
        + df["score_pe_inv"] * 0.1
    )
    df.sort_values("total_score", ascending=False, inplace=True)
    return df

def generate_ai_insight(name, theme):
    prompt = f"Explain why the stock or ETF '{name}' is relevant to the theme '{theme}' in 1-2 sentences."
    try:
        response = openai.chat.completions.create(
            model="gpt-4",
            messages=[{"role":"user","content":prompt}],
            temperature=0.7
        )
        if hasattr(response, "choices"):
            # new SDK shape
            choice = response.choices[0]
            if hasattr(choice, "message"):
                return choice.message.content
            if isinstance(choice, dict) and "message" in choice:
                return choice["message"].get("content", "")
        if isinstance(response, dict) and "choices" in response:
            return response["choices"][0]["message"]["content"]
    except Exception as e:
        print("[OpenAI] AI insight error:", e)
    return ""

# === SIMPLE SQLITE DB FOR FILINGS & ANOMALY SCORES ===

def init_db(path=DB_PATH):
    conn = sqlite3.connect(path, detect_types=sqlite3.PARSE_DECLTYPES|sqlite3.PARSE_COLNAMES)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS filings (
            id INTEGER PRIMARY KEY,
            cik TEXT,
            company TEXT,
            filed_at TIMESTAMP,
            anomaly_score REAL,
            is_anomalous INTEGER DEFAULT 0,
            link TEXT
        )
    """)
    conn.commit()
    cur.close()
    conn.close()

def get_db(path=DB_PATH):
    conn = sqlite3.connect(path, detect_types=sqlite3.PARSE_DECLTYPES|sqlite3.PARSE_COLNAMES)
    return conn

def insert_example_filing(cik, company, filed_at, score, is_anomalous, link):
    conn = get_db()
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO filings (cik, company, filed_at, anomaly_score, is_anomalous, link)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (cik, company, filed_at, score, int(is_anomalous), link))
    conn.commit()
    cur.close()
    conn.close()

def query_recent_filings(limit=50):
    conn = get_db()
    cur = conn.cursor()
    cur.execute("""
        SELECT cik, company, filed_at, anomaly_score, is_anomalous, link
        FROM filings
        ORDER BY filed_at DESC
        LIMIT ?
    """, (limit,))
    rows = cur.fetchall()
    cur.close()
    conn.close()
    results = []
    for f in rows:
        results.append({
            "cik": f[0],
            "company": f[1],
            "filedAt": f[2],
            "anomalyScore": f[3],
            "isAnomalous": bool(f[4]),
            "link": f[5]
        })
    return results

# ---------------------------------------------------------
# DASHBOARD (FastAPI)
# ---------------------------------------------------------
app = FastAPI()

@app.get("/", response_class=HTMLResponse)
def dashboard():
    conn = get_db()
    cur = conn.cursor()
    cur.execute("""
        SELECT company, filed_at, anomaly_score, is_anomalous, link
        FROM filings
        ORDER BY filed_at DESC
        LIMIT 50
    """)
    rows = cur.fetchall()
    cur.close()
    conn.close()

    html = """
    <html>
    <head>
        <title>8‑K Insight — Dashboard</title>
        <style>
            body {
                margin: 0;
                padding: 0;
                font-family: Inter, system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
                background: radial-gradient(circle at top, #202840 0, #050509 45%, #000000 100%);
                color: #eaeaea;
            }
            .nav {
                padding: 20px 40px;
                font-size: 26px;
                font-weight: 700;
                backdrop-filter: blur(12px);
                background: rgba(5,5,10,0.85);
                border-bottom: 1px solid rgba(255,255,255,0.08);
                letter-spacing: 0.5px;
            }
            .container {
                max-width: 1200px;
                margin: 40px auto;
                padding: 0 20px 40px 20px;
            }
            table {
                width: 100%;
                border-collapse: collapse;
                background: rgba(15,15,25,0.9);
                backdrop-filter: blur(18px);
                border-radius: 16px;
                overflow: hidden;
                box-shadow: 0 18px 45px rgba(0,0,0,0.7);
            }
            th, td {
                padding: 16px 20px;
                border-bottom: 1px solid rgba(255,255,255,0.06);
            }
            th {
                text-align: left;
                font-size: 12px;
                text-transform: uppercase;
                letter-spacing: 1px;
                color: #9a9a9a;
            }
            tr:last-child td {
                border-bottom: none;
            }
            tr:hover {
                background: rgba(255,255,255,0.03);
                transition: 0.2s;
            }
            .badge {
                padding: 6px 12px;
                border-radius: 999px;
                font-weight: 600;
                font-size: 13px;
            }
            .good { background: rgba(0,200,0,0.18); color: #4dff4d; }
            .bad { background: rgba(255,0,0,0.22); color: #ff6b6b; }
            a {
                color: #6ab8ff;
                text-decoration: none;
                font-weight: 500;
            }
            a:hover {
                text-decoration: underline;
            }
            .subscribe {
                margin-bottom: 20px;
                display: inline-block;
                padding: 12px 20px;
                background: linear-gradient(135deg, #6ab8ff, #9f7bff);
                color: #000;
                border-radius: 999px;
                font-weight: 600;
                text-decoration: none;
                transition: 0.2s;
                box-shadow: 0 10px 25px rgba(0,0,0,0.5);
            }
            .subscribe:hover {
                transform: translateY(-1px);
                box-shadow: 0 14px 30px rgba(0,0,0,0.7);
            }
        </style>
    </head>
    <body>
        <div class="nav">8‑K Insight — Live Dashboard</div>
        <div class="container">
            <div class="container">
    <table>
        <tr>
            <th>Company</th>
            <th>Filed At</th>
            <th>Score</th>
            <th>Link</th>
        </tr>
            <table>
                <tr>
                    <th>Company</th>
                    <th>Filed At</th>
                    <th>Score</th>
                    <th>Link</th>
                </tr>
    """

    for c, t, s, a, l in rows:
        badge_class = "bad" if a else "good"
        try:
            score_str = f"{float(s):.3f}"
        except Exception:
            score_str = str(s)
        html += f"""
                <tr>
                    <td>{c}</td>
                    <td>{t}</td>
                    <td><span class="badge {badge_class}">{score_str}</span></td>
                    <td><a href="{l}" target="_blank" rel="noopener">View Filing</a></td>
                </tr>
        """

    html += """
            </table>
        </div>
    </body>
    </html>
    """

    return html

# ---------------------------------------------------------
# BACKGROUND: seed DB
# ---------------------------------------------------------

def seed_example_data():
    init_db()
    conn = get_db()
    cur = conn.cursor()
    cur.execute("SELECT COUNT(1) FROM filings")
    count = cur.fetchone()[0]
    if count == 0:
        now = datetime.utcnow()
        insert_example_filing("0000320193", "Apple Inc.", now - timedelta(hours=2), 0.87, True, "https://www.sec.gov/")
        insert_example_filing("0001652044", "Tesla, Inc.", now - timedelta(days=1), 0.12, False, "https://www.sec.gov/")
        insert_example_filing("0001067983", "Berkshire Hathaway", now - timedelta(days=3), 0.45, False, "https://www.sec.gov/")
    cur.close()
    conn.close()

# ---------------------------------------------------------
# STREAMLIT UI
# ---------------------------------------------------------

def run_streamlit_ui():
    st.set_page_config(page_title="Market Translator & Top Movers", layout="wide")
    st.title("Market Translator — Top Market Movers & Thematic Finder")
    st.markdown("Turn filings and market signals into plain-English explanations and ranked reasons. Not financial advice.")

    left, right = st.columns([2,1])

    with left:
        st.header("AI Thematic Investment Finder")
        theme = st.text_input("Enter a theme keyword (e.g., AI, renewable energy, data centres)")
        if theme:
            with st.spinner("Fetching market data..."):
                df = fetch_market_data(TICKERS)
            with st.spinner("Calculating theme relevance and scores..."):
                ranked_df = rank_by_theme(df, theme)
            st.success(f"Top investments for theme '{theme}':")
            st.dataframe(ranked_df[[
                "ticker", "name", "sector", "industry",
                "marketCap", "peRatio", "oneYearReturn",
                "theme_score", "total_score"
            ]].reset_index(drop=True))
            csv_file = f"investments_{theme.replace(' ','_')}.csv"
            ranked_df.to_csv(csv_file, index=False)
            with open(csv_file, "rb") as f:
                st.download_button(label="📥 Download CSV of ranked investments", data=f.read(), file_name=csv_file, mime="text/csv")
            fig = px.scatter(ranked_df, x="theme_score", y="total_score",
                             hover_data=["ticker", "name", "sector", "industry"],
                             size="marketCap", color="total_score",
                             title="Theme Relevance vs Overall Score")
            st.plotly_chart(fig, use_container_width=True)
            st.subheader("🤖 AI Insights for Top 3 Investments")
            for i, row in ranked_df.head(3).iterrows():
                insight = generate_ai_insight(row["name"], theme)
                st.markdown(f"**{row['ticker']} - {row['name']}**: {insight}")

    with right:
        st.header("Top Market Movers (SEC filings)")
        days_back = st.slider("Look back (days) for recent filings", min_value=1, max_value=30, value=7)
        top_n = st.number_input("How many top movers to show", min_value=10, max_value=1000, value=100, step=10)
        if st.button("Fetch Top Movers (Form 4 + 13F)"):
            cutoff = datetime.utcnow() - timedelta(days=days_back)
            with st.spinner("Fetching recent Form 4 entries..."):
                form4_entries = fetch_recent_form4_entries()
            with st.spinner("Fetching recent 13F entries..."):
                form13f_entries = fetch_recent_13f_entries()
            def filter_by_date(entries):
                out = []
                for e in entries:
                    try:
                        updated = e.get("updated")
                        if updated:
                            dt = datetime.fromisoformat(updated.replace("Z", "+00:00"))
                            if dt >= cutoff:
                                out.append(e)
                    except Exception:
                        out.append(e)
                return out
            form4_recent = filter_by_date(form4_entries)
            form13f_recent = filter_by_date(form13f_entries)
            with st.spinner("Parsing Form 4 filings (this may take a minute)..."):
                insiders_ranked = build_top_investors_from_form4(form4_recent, top_n=top_n)
            with st.spinner("Parsing 13F filings (this may take a minute)..."):
                funds_ranked = build_top_investors_from_13f(form13f_recent, top_n=top_n)
            combined = combine_and_rank(insiders_ranked, funds_ranked, top_n=top_n)
            df_combined = pd.DataFrame([{"name":c["name"], "type":c["type"], "weight":c["weight"], "count":c["count"]} for c in combined])
            st.dataframe(df_combined)
            csv_name = f"top_movers_{datetime.utcnow().strftime('%Y%m%d_%H%M')}.csv"
            df_combined.to_csv(csv_name, index=False)
            with open(csv_name, "rb") as f:
                st.download_button("📥 Download Top Movers CSV", data=f.read(), file_name=csv_name, mime="text/csv")
            st.success("Done. Use the FastAPI dashboard for a compact filings view at http://localhost:8000/")

    st.markdown("---")
    st.caption("This is an educational tool and not financial advice. Data comes from public SEC filings and market data providers.")

# ---------------------------------------------------------
# START FastAPI in background thread when Streamlit runs
# ---------------------------------------------------------

def start_fastapi_in_thread():
    def run():
        uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
    t = threading.Thread(target=run, daemon=True)
    t.start()
    time.sleep(1)

# ---------------------------------------------------------
# ENTRY POINT
# ---------------------------------------------------------

if __name__ == "__main__":
    # Seed DB with example filings if empty
    seed_example_data()
    # Start FastAPI in background so the dashboard is available while Streamlit runs
    start_fastapi_in_thread()
    # Run Streamlit UI (this file should be launched with `streamlit run app_full.py`)
    run_streamlit_ui()
