
    @staticmethod
    def format_signal(
        signal: Any,
        risk: Any,
    ) -> str:
        """Format a Bengali BUY signal with verified live price and RVOL."""

        side = str(getattr(signal, "side", "")).upper()
        if side != "BUY":
            raise ValueError("শুধু BUY সংকেত পাঠানো যাবে।")

        def number(value: Any, precision: int = 8) -> str:
            numeric = float(value)
            if not math.isfinite(numeric):
                raise ValueError("সংকেতে অবৈধ সংখ্যাগত তথ্য রয়েছে।")
            return f"{numeric:.{precision}g}"

        entry = float(risk.entry_price)
        stop = float(risk.stop_loss)

        t1_value = getattr(risk, "t1", None)
        if t1_value is None:
            t1_value = getattr(risk, "take_profit", None)

        t2_value = getattr(risk, "t2", None)
        if t2_value is None:
            t2_value = getattr(
                risk, "take_profit_2",
                getattr(risk, "second_take_profit", None),
            )

        t3_value = getattr(risk, "t3", None)
        if t3_value is None:
            t3_value = getattr(
                risk, "take_profit_3",
                getattr(risk, "third_take_profit", None),
            )

        if t1_value is None or t2_value is None or t3_value is None:
            raise ValueError("Risk data must contain T1, T2 and T3.")

        t1, t2, t3 = float(t1_value), float(t2_value), float(t3_value)
        atr = float(getattr(risk, "atr", getattr(signal, "atr", 0.0)))

        if not all(
            math.isfinite(value) and value > 0
            for value in (entry, stop, t1, t2, t3, atr)
        ):
            raise ValueError("সংকেতের Risk Level সঠিক নয়.")

        if not stop < entry < t1 < t2 < t3:
            raise ValueError("BUY সংকেতের Target Level সঠিক নয়।")

        stop_distance = entry - stop

        def target_metrics(target: float) -> tuple[float, float]:
            return (
                (target - entry) / entry * 100,
                (target - entry) / stop_distance,
            )

        t1_pct, t1_rr = target_metrics(t1)
        t2_pct, t2_rr = target_metrics(t2)
        t3_pct, t3_rr = target_metrics(t3)

        if t1_rr < MINIMUM_T1_RISK_REWARD_RATIO - 1e-9:
            raise ValueError("T1 Risk/Reward Ratio কমপক্ষে 1:1.5 হতে হবে।")

        stop_distance_pct = stop_distance / entry * 100

        symbol = escape(str(signal.symbol).upper())
        timeframe = escape(str(signal.timeframe))

        score = TelegramBot._safe_number(getattr(signal, "score", 0.0))
        rsi = TelegramBot._safe_number(getattr(signal, "rsi", 0.0))
        rvol = TelegramBot._safe_number(
            getattr(signal, "relative_volume", 0.0)
        )
        quality = TelegramBot._safe_number(
            getattr(signal, "entry_quality_score", 0.0)
        )

        current_price = TelegramBot._safe_number(
            getattr(signal, "current_price", 0.0)
        )

        if current_price <= 0:
            raise ValueError("যাচাইকৃত Binance Current Price পাওয়া যায়নি।")

        confirmation = str(
            getattr(signal, "rvol_confirmation", "UNKNOWN")
        ).upper()

        if rvol < 0.80:
            raise ValueError("RVOL 0.80x-এর নিচে; BUY পাঠানো যাবে না।")

        if confirmation not in {"STRONG", "MINIMUM"}:
            raise ValueError("RVOL Confirmation Status সঠিক নয়।")

        if confirmation == "STRONG" and rvol < 1.0:
            raise ValueError("STRONG RVOL Status-এর জন্য RVOL কমপক্ষে 1.00x হতে হবে।")

        if confirmation == "MINIMUM" and not 0.80 <= rvol < 1.0:
            raise ValueError("MINIMUM RVOL Status-এর মান সঠিক নয়।")

        rvol_status = (
            "🟢 STRONG — শক্তিশালী Volume"
            if confirmation == "STRONG"
            else "🟡 MINIMUM — ন্যূনতম Volume"
        )

        raw_timestamp = str(
            getattr(signal, "signal_timestamp", "")
        ).strip()

        if not raw_timestamp:
            raise ValueError("Signal Generation Timestamp পাওয়া যায়নি।")

        try:
            from datetime import datetime, timezone, timedelta

            parsed_time = datetime.fromisoformat(
                raw_timestamp.replace("Z", "+00:00")
            )

            if parsed_time.tzinfo is None:
                parsed_time = parsed_time.replace(tzinfo=timezone.utc)

            bangladesh_time = parsed_time.astimezone(
                timezone(timedelta(hours=6))
            )
            signal_time_text = bangladesh_time.strftime(
                "%d-%m-%Y %I:%M:%S %p"
            ) + " (বাংলাদেশ সময়)"
        except (TypeError, ValueError, OverflowError):
            raise ValueError("Signal Timestamp-এর Format সঠিক নয়।")

        rvol_text = number(rvol, 4) + "x"

        return (
            "🟢 <b>বাইন্যান্স স্পট BUY সংকেত</b>\n"
            "━━━━━━━━━━━━━━━━━━\n"
            f"<b>কয়েন জোড়া:</b> {symbol}\n"
            f"<b>সময়কাল:</b> {timeframe}\n"
            f"<b>Signal তৈরির সময়:</b> {escape(signal_time_text)}\n"
            f"<b>Binance Current Spot Price:</b> {number(current_price)}\n"
            f"<b>মূল্যায়ন স্কোর:</b> {number(score, 3)}/10\n"
            "━━━━━━━━━━━━━━━━━━\n"
            f"<b>প্রবেশমূল্য:</b> {number(entry)}\n"
            f"<b>ক্ষতি সীমা (SL):</b> {number(stop)}\n"
            f"<b>SL দূরত্ব:</b> {number(stop_distance_pct, 4)}%\n"
            "━━━━━━━━━━━━━━━━━━\n"
            f"<b>প্রথম লক্ষ্য (T1):</b> {number(t1)}\n"
            f"<b>T1-এ সম্ভাব্য মূল্য পরিবর্তন:</b> +{number(t1_pct, 4)}%\n"
            f"<b>T1 ঝুঁকি-লাভ অনুপাত:</b> 1:{number(t1_rr, 4)}\n"
            "━━━━━━━━━━━━━━━━━━\n"
            f"<b>দ্বিতীয় লক্ষ্য (T2):</b> {number(t2)}\n"
            f"<b>T2-এ সম্ভাব্য মূল্য পরিবর্তন:</b> +{number(t2_pct, 4)}%\n"
            f"<b>T2 ঝুঁকি-লাভ অনুপাত:</b> 1:{number(t2_rr, 4)}\n"
            "━━━━━━━━━━━━━━━━━━\n"
            f"<b>তৃতীয় লক্ষ্য (T3):</b> {number(t3)}\n"
            f"<b>T3-এ সম্ভাব্য মূল্য পরিবর্তন:</b> +{number(t3_pct, 4)}%\n"
            f"<b>T3 ঝুঁকি-লাভ অনুপাত:</b> 1:{number(t3_rr, 4)}\n"
            "━━━━━━━━━━━━━━━━━━\n"
            f"<b>ATR 14:</b> {number(atr)}\n"
            f"<b>RSI 14:</b> {number(rsi, 4)}\n"
            f"<b>আপেক্ষিক লেনদেনের পরিমাণ:</b> {rvol_text}\n"
            f"<b>RVOL Confirmation:</b> {rvol_status}\n"
            "━━━━━━━━━━━━━━━━━━\n"
            f"<b>কৌশল:</b> "
            f"{escape(str(getattr(signal, 'setup_type', 'EMA_CROSSOVER')))}\n"
            f"<b>Entry Quality:</b> {number(quality, 3)}/10\n"
            "<b>মূল্যায়ন:</b> RSI 30% | EMA Momentum 40% | RVOL 30%\n"
            "<b>সর্বনিম্ন স্কোর:</b> 7.0/10\n"
            "<b>সর্বনিম্ন T1 ঝুঁকি-লাভ অনুপাত:</b> 1:1.5\n"
            "━━━━━━━━━━━━━━━━━━\n"
            "<i>লক্ষ্যমাত্রা ATR-ভিত্তিক অনুমান; নিশ্চিত লাভ নয়।</i>\n"
            "<i>লেনদেন ফি, স্লিপেজ ও প্রকৃত নিট লাভ এখানে হিসাব করা হয়নি।</i>\n"
            "<i>শুধু Spot। Futures, Margin বা স্বয়ংক্রিয় অর্ডার নেই।</i>"
        )
