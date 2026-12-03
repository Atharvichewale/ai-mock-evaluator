"""Estimate GPU instances and cost for a daily evaluation volume.

    sheets/hour per GPU = 3600 / seconds_per_sheet
    GPU-hours/day       = sheets_per_day * seconds_per_sheet / 3600
    instances           = ceil(GPU-hours/day / hours_window)
    cost/sheet          = price_per_hour / sheets_per_hour
    cost/day            = instances * hours_window * price_per_hour   (instances kept on for the whole window)
    busy-only cost/day  = GPU-hours/day * price_per_hour              (lower bound: autoscale to zero when idle)

Defaults: 235 s/sheet (4-page exam, Qwen3-VL-4B fp16 on one T4, Kaggle) and AWS g4dn.xlarge on-demand
($0.526/h, us-east-1). These are estimates; see docs/DEPLOYMENT.md.

Example:
    python scripts/estimate_cost.py --sheets-per-day 1000 --hours-window 8
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass

DEFAULT_SECONDS_PER_SHEET = 235.0
DEFAULT_PRICE_PER_HOUR = 0.526
DEFAULT_HOURS_WINDOW = 24.0
DEFAULT_USD_INR = 88.0


@dataclass
class Estimate:
    sheets_per_day: int
    seconds_per_sheet: float
    price_per_hour: float
    hours_window: float
    usd_inr: float
    sheets_per_hour: float
    gpu_hours: float
    instances: int
    cost_per_sheet_usd: float
    cost_per_day_usd: float
    busy_cost_per_day_usd: float

    @property
    def cost_per_sheet_inr(self) -> float:
        return self.cost_per_sheet_usd * self.usd_inr

    @property
    def cost_per_day_inr(self) -> float:
        return self.cost_per_day_usd * self.usd_inr

    @property
    def busy_cost_per_day_inr(self) -> float:
        return self.busy_cost_per_day_usd * self.usd_inr


def estimate(sheets_per_day: int, seconds_per_sheet: float = DEFAULT_SECONDS_PER_SHEET,
             price_per_hour: float = DEFAULT_PRICE_PER_HOUR, hours_window: float = DEFAULT_HOURS_WINDOW,
             usd_inr: float = DEFAULT_USD_INR) -> Estimate:
    if sheets_per_day < 0:
        raise ValueError("sheets_per_day must be >= 0")
    if seconds_per_sheet <= 0 or price_per_hour < 0 or usd_inr <= 0:
        raise ValueError("seconds_per_sheet and usd_inr must be > 0, price_per_hour >= 0")
    if not 0 < hours_window <= 24:
        raise ValueError("hours_window must be in (0, 24]")
    sheets_per_hour = 3600.0 / seconds_per_sheet
    gpu_hours = sheets_per_day * seconds_per_sheet / 3600.0
    instances = math.ceil(round(gpu_hours / hours_window, 9)) if sheets_per_day else 0
    return Estimate(
        sheets_per_day=sheets_per_day, seconds_per_sheet=seconds_per_sheet, price_per_hour=price_per_hour,
        hours_window=hours_window, usd_inr=usd_inr, sheets_per_hour=sheets_per_hour, gpu_hours=gpu_hours,
        instances=instances, cost_per_sheet_usd=price_per_hour / sheets_per_hour,
        cost_per_day_usd=instances * hours_window * price_per_hour,
        busy_cost_per_day_usd=gpu_hours * price_per_hour,
    )


def format_estimate(e: Estimate) -> str:
    return "\n".join([
        "ESTIMATE (not a measurement)",
        f"  inputs: {e.sheets_per_day} sheets/day, {e.seconds_per_sheet:g} s/sheet, "
        f"${e.price_per_hour:g}/GPU-hour, {e.hours_window:g} h window, 1 USD = {e.usd_inr:g} INR",
        f"  sheets/hour per GPU     : {e.sheets_per_hour:.1f}",
        f"  GPU-hours/day           : {e.gpu_hours:.1f}",
        f"  instances needed        : {e.instances}",
        f"  cost/sheet              : ${e.cost_per_sheet_usd:.4f}  (Rs {e.cost_per_sheet_inr:.2f})",
        f"  cost/day (on for window): ${e.cost_per_day_usd:,.2f}  (Rs {e.cost_per_day_inr:,.0f})",
        f"  cost/day (busy hours)   : ${e.busy_cost_per_day_usd:,.2f}  (Rs {e.busy_cost_per_day_inr:,.0f})",
    ])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Estimate GPU instances and cost per day (see docs/DEPLOYMENT.md).")
    p.add_argument("--sheets-per-day", type=int, required=True)
    p.add_argument("--seconds-per-sheet", type=float, default=DEFAULT_SECONDS_PER_SHEET,
                   help="GPU time per sheet (default 235: 4-page exam on one T4)")
    p.add_argument("--price-per-hour", type=float, default=DEFAULT_PRICE_PER_HOUR,
                   help="USD per instance-hour (default 0.526: AWS g4dn.xlarge on-demand, us-east-1)")
    p.add_argument("--hours-window", type=float, default=DEFAULT_HOURS_WINDOW,
                   help="hours per day in which all sheets must be processed (default 24)")
    p.add_argument("--usd-inr", type=float, default=DEFAULT_USD_INR, help="INR per USD (default 88, assumed)")
    a = p.parse_args(argv)
    try:
        e = estimate(a.sheets_per_day, a.seconds_per_sheet, a.price_per_hour, a.hours_window, a.usd_inr)
    except ValueError as exc:
        p.error(str(exc))
    print(format_estimate(e))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
