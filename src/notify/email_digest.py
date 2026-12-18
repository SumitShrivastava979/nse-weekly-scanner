from __future__ import annotations

import html
import json
import os
import smtplib
import urllib.error
import urllib.request
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path

import duckdb
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
DB_FILE = ROOT / "data" / "scanner_state.duckdb"
CONFIG_FILE = ROOT / "config" / "strategy_params.yaml"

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


def _send_telegram(text: str) -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        print("Telegram credentials missing; skipping Telegram alert.")
        return

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    chunks = [text[i : i + 4000] for i in range(0, len(text), 4000)]

    for chunk in chunks:
        payload = json.dumps(
            {
                "chat_id": chat_id,
                "text": chunk,
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                print(f"Telegram notification dispatched (HTTP {resp.status}).")
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="ignore")
            print(f"Telegram HTTP error {exc.code}: {err_body}")
            break
        except Exception as exc:
            print(f"Telegram notification skipped/failed: {exc}")
            break


def _is_portfolio_alerts_enabled() -> bool:
    env_val = os.getenv("ENABLE_PORTFOLIO_ALERTS", "").strip().lower()
    if env_val:
        return env_val in {"1", "true", "yes", "on"}
    if CONFIG_FILE.exists():
        try:
            cfg = yaml.safe_load(CONFIG_FILE.read_text(encoding="utf-8")) or {}
            pm_cfg = cfg.get("portfolio_monitoring", {})
            if isinstance(pm_cfg, dict) and "enable_portfolio_alerts" in pm_cfg:
                return bool(pm_cfg["enable_portfolio_alerts"])
        except Exception:
            pass
    return True


def send_deduplicated_digest(dry_run: bool = False) -> None:
    force_resend = os.getenv("FORCE_RESEND", "").strip().lower() in {"1", "true", "yes"}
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
    portfolio_df = (
        con.execute("SELECT * FROM portfolio_alerts").fetchdf()
        if (_is_portfolio_alerts_enabled() and "portfolio_alerts" in tables)
        else pd.DataFrame()
    )
    sent_keys = set(con.execute("SELECT alert_key FROM sent_alerts").fetchdf()["alert_key"].tolist())

    new_rows = []
    for _, r in scan_df.iterrows():
        akey = f"{r['isin']}|{r['week_start']}|{r['bucket']}|{r['setup_label']}"
        if force_resend or akey not in sent_keys:
            new_rows.append((akey, r))

    latest_dt = scan_df["week_end"].max() if not scan_df.empty else "Latest"

    new_brief_rows = []
    if not briefs_df.empty and "action" in briefs_df.columns:
        cand_briefs = briefs_df[briefs_df["action"].isin(ACTIONABLE_BRIEF_TYPES)]
        for _, br in cand_briefs.iterrows():
            b_dt = br.get("week_end", br.get("as_of_date", latest_dt))
            bkey = f"BRIEF|{br['symbol']}|{b_dt}|{br['action']}"
            if force_resend or bkey not in sent_keys:
                new_brief_rows.append((bkey, br))

    new_portfolio_rows = []
    if not portfolio_df.empty and "is_critical" in portfolio_df.columns:
        cand_port = portfolio_df[portfolio_df["is_critical"].fillna(False).astype(bool)]
        for _, pr in cand_port.iterrows():
            p_dt = pr.get("as_of_date", latest_dt)
            pkey = f"PORTFOLIO|{pr['symbol']}|{p_dt}|{pr.get('alert_type', 'ALERT')}"
            if force_resend or pkey not in sent_keys:
                new_portfolio_rows.append((pkey, pr))

    if not new_rows and not new_brief_rows and not new_portfolio_rows:
        print("No new unsent Priority alerts (>=73), Holdings/Re-Entry triggers, or Portfolio alerts today.")
        con.close()
        return

    actionable_briefs = pd.DataFrame([br for _, br in new_brief_rows]) if new_brief_rows else pd.DataFrame()
    actionable_portfolio = pd.DataFrame([pr for _, pr in new_portfolio_rows]) if new_portfolio_rows else pd.DataFrame()
    subject = (
        f"[NSE Scanner] {len(new_rows)} Primary Setups | "
        f"{len(actionable_briefs) + len(actionable_portfolio)} Portfolio/Position Alerts ({latest_dt})"
    )

    html_parts = [f"<h3>NSE Weekly Structure & Position Engine ({latest_dt})</h3>"]
    tg_lines = [f"<b>NSE Scanner ({html.escape(str(latest_dt))})</b>"]

    if not actionable_portfolio.empty:
        html_parts.append("<h4>Portfolio Critical Updates</h4>")
        p_cols = [
            c
            for c in ["symbol", "severity", "alert_type", "close", "weekly_regime", "suggested_sl", "target_1", "corporate_actions", "summary"]
            if c in actionable_portfolio.columns
        ]
        html_parts.append(actionable_portfolio[p_cols].to_html(index=False))
        tg_lines.append("\n<b>Portfolio Critical Updates:</b>")
        for _, pr in actionable_portfolio.iterrows():
            sym = html.escape(str(pr["symbol"]))
            sev = html.escape(str(pr.get("severity", "INFO")))
            atype = html.escape(str(pr.get("alert_type", "")))
            cls = html.escape(str(pr.get("close", "-")))
            summ = html.escape(str(pr.get("summary", "")))
            tg_lines.append(f"• <b>[{sev}] {sym}</b> ({atype} @ {cls}): {summ}")

    if not actionable_briefs.empty:
        html_parts.append("<h4>Active Holdings & Exited Re-Entry Alerts</h4>")
        b_cols = [c for c in ["symbol", "status", "action", "urgency", "close", "stop_loss", "target_1", "rationale"] if c in actionable_briefs.columns]
        html_parts.append(actionable_briefs[b_cols].to_html(index=False))
        tg_lines.append("\n<b>Position Alerts:</b>")
        for _, br in actionable_briefs.iterrows():
            sym = html.escape(str(br["symbol"]))
            act = html.escape(str(br["action"]))
            cls = html.escape(str(br["close"]))
            sl = html.escape(str(br.get("stop_loss", "-")))
            t1 = html.escape(str(br.get("target_1", "-")))
            tg_lines.append(f"• <b>{sym}</b>: {act} @ {cls} (SL {sl}, T1 {t1})")

    if new_rows:
        df_new = pd.DataFrame([r for _, r in new_rows])
        cols = ["symbol", "week_start", "is_confirmed", "close", "setup_label", "priority_score", "hm_rsi9", "median_turnover_cr", "obstacle_above", "floor_below"]
        cols = [c for c in cols if c in df_new.columns]
        html_parts.append("<h4>New Primary Setups (Score >= 73.0)</h4>")
        html_parts.append(df_new[cols].head(25).to_html(index=False))
        tg_lines.append("\n<b>Primary Setups (&gt;=73):</b>")
        for _, sr in df_new.head(15).iterrows():
            sym = html.escape(str(sr["symbol"]))
            score = html.escape(str(sr["priority_score"]))
            setup = html.escape(str(sr["setup_label"]))
            cls = html.escape(str(sr["close"]))
            tg_lines.append(f"• <b>{sym}</b> ({score}): {setup} @ {cls}")

    body_html = "\n".join(html_parts)
    tg_text = "\n".join(tg_lines)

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

    _send_telegram(tg_text)

    for akey, r in new_rows:
        con.execute(
            "INSERT OR IGNORE INTO sent_alerts (alert_key, symbol, bucket) VALUES (?, ?, ?)",
            [akey, str(r["symbol"]), str(r["bucket"])],
        )
    for bkey, br in new_brief_rows:
        con.execute(
            "INSERT OR IGNORE INTO sent_alerts (alert_key, symbol, bucket) VALUES (?, ?, ?)",
            [bkey, str(br["symbol"]), "POSITION_BRIEF"],
        )
    for pkey, pr in new_portfolio_rows:
        con.execute(
            "INSERT OR IGNORE INTO sent_alerts (alert_key, symbol, bucket) VALUES (?, ?, ?)",
            [pkey, str(pr["symbol"]), "PORTFOLIO_ALERT"],
        )
    con.close()
    print(f"Sent Gmail & Telegram digest to {recipient} ({len(new_rows)} setups, {len(new_brief_rows)} briefs, {len(new_portfolio_rows)} portfolio alerts; force_resend={force_resend}).")


if __name__ == "__main__":
    send_deduplicated_digest(dry_run=False)
