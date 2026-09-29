"""Small synthetic inputs for the simulation tests."""
from conv_finre_plus.simulation.platform_data import N_DAYS, PlatformMarket


def make_market(n_assets: int = 3) -> PlatformMarket:
    """30 days, 4 intraday bars a day; last bar of day d for asset i is
    100 + 10*i + d + 0.3, so every return is known in closed form."""
    assets = [f"A{i}" for i in range(n_assets)]
    dates = [f"2025-08-{d + 1:02d}" for d in range(N_DAYS)]
    bars = {a: [[100 + 10 * i + d + 0.1 * b for b in range(4)] for d in range(N_DAYS)]
            for i, a in enumerate(assets)}
    return PlatformMarket(assets=assets, dates=dates, bars=bars)
