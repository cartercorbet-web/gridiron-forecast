# Gridiron Forecast

NFL game predictions based on 20 seasons of results: winner and win chance, final score, spread and total for every game.

**Use it:** https://cartercorbet-web.github.io/gridiron-forecast/

- `index.html` is the whole website. It loads `nfl_data.json` and makes every prediction in your browser.
- `model.py` trains the model. It replays every game since 2005, tests hundreds of settings, checks itself on five seasons it never saw, and writes `nfl_data.json`.
- `.github/workflows/update.yml` runs every morning. It downloads the newest results, retrains the model and publishes the new data file.

Data: game results and closing lines from [nfldata by Lee Sharpe, via nflverse](https://github.com/nflverse/nfldata).

Independent fan project, not affiliated with, endorsed or sponsored by the NFL or any team. Team names are used only to identify teams. Predictions are probabilities, not guarantees; this site takes no bets and gives no betting advice.
