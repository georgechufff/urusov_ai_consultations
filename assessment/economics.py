"""Undiscounted first-year economics, RUB. All default inputs are illustrative."""
from math import ceil


def estimate(monthly_cases, minutes, adoption=0.6, hourly=1200, variable=10,
             fixed=60000, setup=300000):
    used = monthly_cases * adoption
    value = used * minutes * hourly / 60
    cost = fixed + used * variable
    net = value - cost
    tco = setup + 12 * cost
    margin = adoption * (minutes * hourly / 60 - variable)
    return dict(hours=used * minutes / 60, monthly_net=net, tco=tco,
                year_net=12 * net - setup, roi_pct=round(100 * (12 * net - setup) / tco, 1),
                payback_months=round(setup / net, 2) if net > 0 else None,
                break_even_cases=ceil((fixed + setup / 12) / margin) if margin > 0 else None)


if __name__ == "__main__":
    for cases, saved in [(1000, 4), (2000, 6), (4000, 6)]:
        print(cases, saved, estimate(cases, saved))
