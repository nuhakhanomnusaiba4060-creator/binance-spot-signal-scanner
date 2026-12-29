"""24h and 48h results of recent signals, after fees and slippage."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

logger = logging.getLogger(__name__)

COST = 0.0015  # fee 0.1% + slippage 0.05%, per side
HOURS = (24, 48)


def price_at(client, symbol, moment):
    """Return the Binance price at the given UTC time."""
    rows = client._request("/api/v3/klines", {
        "symbol": symbol, "interval": "1m",
        "startTime": int(moment.timestamp() * 1000), "limit": 1})
    return float(rows[0][1])


def build_result_report(client, records, now=None):
    now = now or datetime.now(timezone.utc)
    lines = ["<b>২৪ ও ৪৮ ঘণ্টার ফল (ফি বাদে, শেষ ৭ দিন)</b>",
             "সময় শেষে বিক্রি ধরে হিসাব; stop-loss/target ধরা হয়নি।"]
    for hours in HOURS:
        results, failed = [], 0
        for record in records:
            try:
                start = datetime.fromisoformat(
                    str(record["signal_time"]).replace("Z", "+00:00"))
                if start.tzinfo is None:
                    start = start.replace(tzinfo=timezone.utc)
                due = start + timedelta(hours=hours)
                if due >= now:
                    continue
                entry = float(record["entry_price"])
                exit_price = price_at(client, record["symbol"], due)
                net = exit_price * (1 - COST) / (entry * (1 + COST)) - 1
                results.append(100 * net)
            except Exception:
                failed += 1
                logger.warning("No %sh result for %s", hours,
                               record.get("symbol"), exc_info=True)
        lines.append(f"\n<b>{hours} ঘণ্টা</b>")
        if not results:
            lines.append("এখনো কোনো ফল নেই।")
        else:
            wins = sum(1 for value in results if value > 0)
            lines.append(
                f"মোট: {len(results)} | জিত: {wins} | হার: {len(results) - wins}")
            lines.append(
                f"জয়ের হার: {100 * wins / len(results):.0f}%")
            lines.append(
                f"প্রতি সিগনালে গড় নিট: {sum(results) / len(results):+.2f}%")
        if failed:
            lines.append(f"দাম পাওয়া যায়নি: {failed}")
    return "\n".join(lines)
