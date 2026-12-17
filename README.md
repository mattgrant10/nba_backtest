# NBA player distributions and joint outcomes

How often do several player thresholds clear in the same game? The code fits marginal distributions for player counts and explores how the estimates change when selections share a game or player.

| Stage | Code | Question |
|---|---|---|
| Prepare observations | [Data loader](betbuilder_research/src/data_loader.py) | Which rows identify a player and a game? |
| Fit counts | [Distributions](betbuilder_research/src/models/stat_distributions.py) | How much variation is there around the player mean? |
| Compare outcomes | [Dependence](betbuilder_research/src/models/dependencies.py) | Where is independence implausible? |
| Evaluate by date | [Calendar splits](betbuilder_research/src/backtest/splits.py) | Which games were known on the forecast date? |

The original experiment constructed 9,921 **synthetic** combinations containing 29,609 selections. The 12.56% historical hit frequency depends on how those combinations were sampled. It cannot establish a return at market prices.

## Check the split on a small fixture

```sh
cd betbuilder_research
python -m pip install numpy pandas pytest
python -m pytest -q tests/test_calendar.py
```

The last complete calendar day belongs to the test window. All players on that date stay together even when rows arrive out of order. For the full workflow see [the research directory](betbuilder_research/README.md).

[Other work on tennis forecasting](https://github.com/mattgrant10/symbinterview)
