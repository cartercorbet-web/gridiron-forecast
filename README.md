# Gridiron Forecast

NFL game predictions based on 20 seasons of results: winner and win chance, final score, spread and total for every game.

**Use it:** https://cartercorbet-web.github.io/gridiron-forecast/

- `index.html` is the whole website. It loads `nfl_data.json` and makes every prediction in your browser.
- `model.py` trains the model. It replays every game since 2005, tests hundreds of settings, checks itself on five seasons it never saw, and writes `nfl_data.json`.
- `.github/workflows/update.yml` runs every morning. It downloads the newest results, retrains the model and publishes the new data file.

Data: [nflverse](https://github.com/nflverse/nfldata). Predictions are probabilities, not guarantees, and not betting advice.
