from __future__ import annotations

import os
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DB_FILE = ROOT / "data" / "scanner_state.duckdb"


def send_deduplicated_digest(dry_run: bool = True) -> None:
    con = duckdb.connect(str(DB_FILE))
    scan_df = con.execute(
        """
        SELECT * FROM latest_scan
        WHERE is_tradable = TRUE AND priority_score >= 75.0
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
        briefs_df[briefs_df["action"].isin(["EXIT_REVIEW", "PARTIAL_TRIM_REVIEW", "SHAKEOUT_REENTRY_ALERT", "PROFIT_LOCK_WARNING"])]
        if not briefs_df.empty
        else pd.DataFrame()
    )

    if not new_rows and actionable_briefs.empty:
        print("No new unsent Priority alerts or Watchlist triggers today.")
        con.close()
        return

    latest_dt = scan_df["week_end"].max() if not scan_df.empty else "Latest"
    subject = f"[NSE Scanner] {len(new_rows)} New Priority Setups | {len(actionable_briefs)} Watchlist Alerts ({latest_dt})"

    html_parts = [f"<h3>NSE Weekly Structure & Zone Scanner ({latest_dt})</h3>"]
    if not actionable_briefs.empty:
        html_parts.append("<h4>Watchlist & Portfolio Position Alerts</h4>")
        html_parts.append(actionable_briefs[["symbol", "policy_mode", "action", "urgency", "close", "obstacle_above", "floor_below_1", "rationale"]].to_html(index=False))

    if new_rows:
        df_new = pd.DataFrame([r for _, r in new_rows])
        cols = ["symbol", "week_start", "is_confirmed", "close", "setup_label", "priority_score", "median_turnover_cr", "obstacle_above", "floor_below"]
        html_parts.append("<h4>New High-Expectancy Setups (Buy/Buy Regime, >= Rs 1 Cr Turnover)</h4>")
        html_parts.append(df_new[cols].head(25).to_html(index=False))

    body_html = "\n".join(html_parts)

    sender = os.getenv("SCANNER_GMAIL_USER", "")
    app_pw = os.getenv("SCANNER_GMAIL_APP_PASSWORD", "")
    recipient = os.getenv("SCANNER_RECIPIENT_EMAIL", sender)

    if dry_run or not sender or not app_pw:
        print(f"[DRY RUN / NO SMTP CREDS] Subject: {subject}")
        print(f"New deduplicated priority alerts queued: {len(new_rows)} | Watchlist alerts: {len(actionable_briefs)}")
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

    for akey, r in new_rows:
        con.execute(
            "INSERT OR IGNORE INTO sent_alerts (alert_key, symbol, bucket) VALUES (?, ?, ?)",
            [akey, str(r["symbol"]), str(r["bucket"])],
        )
    con.close()
    print(f"Sent Gmail digest to {recipient} ({len(new_rows)} alerts recorded in deduplication ledger).")


if __name__ == "__main__":
    send_deduplicated_digest(dry_run=False)
