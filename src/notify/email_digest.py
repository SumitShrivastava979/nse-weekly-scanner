from __future__ import annotations

import os
import smtplib
import urllib.parse
import urllib.request
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DB_FILE = ROOT / "data" / "scanner_state.duckdb"

ACTIONABLE_BRIEF_TYPES = {
    "SL_BREACHED_EXIT",
    "EXIT_REVIEW",
    "PARTIAL_TRIM_REVIEW",
    "EXIT_OR_PARTIAL_BOOK",
    "FOCUS_EXIT_WATCH",
    "TARGET_1_HIT",
    "TARGET_2_HIT",
    "TARGET_3_HIT",
    "REENTRY_SHAKEOUT",
    "REENTRY_TRIGGERED",
    "REENTRY_RADAR",
    "SHAKEOUT_REENTRY_ALERT",
    "PROFIT_LOCK_WARNING",
}


def _send_whatsapp_callmebot(text: str) -> None:
    phone = os.getenv("WHATSAPP_PHONE", "").strip()
    apikey = os.getenv("CALLMEBOT_APIKEY", "").strip()
    if not phone or not apikey:
        return
    try:
        encoded = urllib.parse.quote(text)
        url = f"https://api.callmebot.com/whatsapp.php?phone={phone}&text={encoded}&apikey={apikey}"
        req = urllib.request.Request(url, headers={"User-Agent": "nse-scanner-notifier"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            print(f"WhatsApp notification dispatched (HTTP {resp.status}).")
    except Exception as exc:
        print(f"WhatsApp notification skipped/failed: {exc}")


def send_deduplicated_digest(dry_run: bool = False) -> None:
    con = duckdb.connect(str(DB_FILE))
    scan_df = con.execute(
        """
        SELECT * FROM latest_scan
        WHERE is_tradable = TRUE AND priority_score >= 73.0
        ORDER BY priority_score DESC, median_turnover_cr DESC
        """
    ).fetchdf()

    tables = set(con.execute("SHOW TABLES").fetchdf()["name"])
    briefs_df = con.execute("SELECT * FROM latest_briefs").fetchdf() if "latest_briefs" in tables else pd.DataFrame()
    sent_keys = set(con.execute("SELECT alert_key FROM sent_alerts").fetchdf()["alert_key"].tolist())

    new_rows = []
    for _, r in scan_df.iterrows():
        akey = f"{r['isin']}|{r['week_start']}|{r['bucket']}|{r['setup_label']}"
        if akey not in sent_keys:
            new_rows.append((akey, r))

    actionable_briefs = (
        briefs_df[briefs_df["action"].isin(ACTIONABLE_BRIEF_TYPES)]
        if (not briefs_df.empty and "action" in briefs_df.columns)
        else pd.DataFrame()
    )

    if not new_rows and actionable_briefs.empty:
        print("No new unsent Priority alerts (>=73) or Holdings/Re-Entry triggers today.")
        con.close()
        return

    latest_dt = scan_df["week_end"].max() if not scan_df.empty else "Latest"
    subject = f"[NSE Scanner] {len(new_rows)} Primary Setups | {len(actionable_briefs)} Position Alerts ({latest_dt})"

    html_parts = [f"<h3>NSE Weekly Structure & Position Engine ({latest_dt})</h3>"]
    wa_lines = [f"*NSE Scanner ({latest_dt})*"]

    if not actionable_briefs.empty:
        html_parts.append("<h4>Active Holdings & Exited Re-Entry Alerts</h4>")
        b_cols = [c for c in ["symbol", "status", "action", "urgency", "close", "stop_loss", "target_1", "rationale"] if c in actionable_briefs.columns]
        html_parts.append(actionable_briefs[b_cols].to_html(index=False))
        wa_lines.append("\n*Position Alerts:*")
        for _, br in actionable_briefs.iterrows():
            wa_lines.append(f"- {br['symbol']}: {br['action']} @ {br['close']} (SL {br.get('stop_loss', '-')}, T1 {br.get('target_1', '-')})")

    if new_rows:
        df_new = pd.DataFrame([r for _, r in new_rows])
        cols = ["symbol", "week_start", "is_confirmed", "close", "setup_label", "priority_score", "hm_rsi9", "median_turnover_cr", "obstacle_above", "floor_below"]
        cols = [c for c in cols if c in df_new.columns]
        html_parts.append("<h4>New Primary Setups (Score >= 73.0)</h4>")
        html_parts.append(df_new[cols].head(25).to_html(index=False))
        wa_lines.append("\n*Primary Setups (>=73):*")
        for _, sr in df_new.head(10).iterrows():
            wa_lines.append(f"- {sr['symbol']} ({sr['priority_score']}): {sr['setup_label']} @ {sr['close']}")

    body_html = "\n".join(html_parts)
    wa_text = "\n".join(wa_lines)

    sender = os.getenv("SCANNER_GMAIL_USER", "")
    app_pw = os.getenv("SCANNER_GMAIL_APP_PASSWORD", "")
    recipient = os.getenv("SCANNER_RECIPIENT_EMAIL", sender)

    if dry_run or not sender or not app_pw:
        print(f"[DRY RUN / NO SMTP CREDS] Subject: {subject}")
        print(f"New deduplicated priority alerts: {len(new_rows)} | Position alerts: {len(actionable_briefs)}")
        con.close()
        return

    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = recipient
    msg.attach(MIMEText(body_html, "html"))

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
        server.login(sender, app_pw)
        server.sendmail(sender, [recipient], msg.as_string())

    _send_whatsapp_callmebot(wa_text)

    for akey, r in new_rows:
        con.execute(
            "INSERT OR IGNORE INTO sent_alerts (alert_key, symbol, bucket) VALUES (?, ?, ?)",
            [akey, str(r["symbol"]), str(r["bucket"])],
        )
    con.close()
    print(f"Sent Gmail digest to {recipient} ({len(new_rows)} alerts recorded in deduplication ledger).")


if __name__ == "__main__":
    send_deduplicated_digest(dry_run=False)
