"""Gridiron Forecast: kickoff weather for every upcoming game.

Adds a "weather" block to nfl_data.json: for each game in the next 10 days, the forecast at its stadium for the
three hours from kickoff (temperature at kickoff, average wind, strongest gust, highest rain/snow chance and the
worst sky condition). Domes are marked indoors; retractable roofs get the outside forecast and are treated as
closed by the predictor. Forecasts come from Open-Meteo (free, no key; data CC BY 4.0).

usage: python3 -I weather.py nfl_data.json [fallback]
If Open-Meteo cannot be reached, the weather block is copied from fallback (a URL or path of another copy of the data file),
and failing that the file's previous weather block is kept.
"""
import json
import sys
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

ET = ZoneInfo('America/New_York')
DAYS_AHEAD = 10

# home stadiums: team -> (name, latitude, longitude, kind)   kind: open | dome | retractable
STADIUMS = {
    'ARI': ('State Farm Stadium', 33.5276, -112.2626, 'retractable'),
    'ATL': ('Mercedes-Benz Stadium', 33.7554, -84.4008, 'retractable'),
    'BAL': ('M&T Bank Stadium', 39.2780, -76.6227, 'open'),
    'BUF': ('Highmark Stadium', 42.7745, -78.7870, 'open'),
    'CAR': ('Bank of America Stadium', 35.2258, -80.8528, 'open'),
    'CHI': ('Soldier Field', 41.8623, -87.6167, 'open'),
    'CIN': ('Paycor Stadium', 39.0955, -84.5161, 'open'),
    'CLE': ('Huntington Bank Field', 41.5061, -81.6995, 'open'),
    'DAL': ('AT&T Stadium', 32.7473, -97.0945, 'retractable'),
    'DEN': ('Empower Field at Mile High', 39.7439, -105.0201, 'open'),
    'DET': ('Ford Field', 42.3400, -83.0456, 'dome'),
    'GB': ('Lambeau Field', 44.5013, -88.0622, 'open'),
    'HOU': ('NRG Stadium', 29.6847, -95.4107, 'retractable'),
    'IND': ('Lucas Oil Stadium', 39.7601, -86.1639, 'retractable'),
    'JAX': ('EverBank Stadium', 30.3239, -81.6373, 'open'),
    'KC': ('Arrowhead Stadium', 39.0489, -94.4839, 'open'),
    'LA': ('SoFi Stadium', 33.9535, -118.3392, 'dome'),
    'LAC': ('SoFi Stadium', 33.9535, -118.3392, 'dome'),
    'LV': ('Allegiant Stadium', 36.0909, -115.1833, 'dome'),
    'MIA': ('Hard Rock Stadium', 25.9580, -80.2389, 'open'),
    'MIN': ('U.S. Bank Stadium', 44.9737, -93.2581, 'dome'),
    'NE': ('Gillette Stadium', 42.0909, -71.2643, 'open'),
    'NO': ('Caesars Superdome', 29.9511, -90.0812, 'dome'),
    'NYG': ('MetLife Stadium', 40.8135, -74.0745, 'open'),
    'NYJ': ('MetLife Stadium', 40.8135, -74.0745, 'open'),
    'PHI': ('Lincoln Financial Field', 39.9008, -75.1675, 'open'),
    'PIT': ('Acrisure Stadium', 40.4468, -80.0158, 'open'),
    'SEA': ('Lumen Field', 47.5952, -122.3316, 'open'),
    'SF': ("Levi's Stadium", 37.4030, -121.9700, 'open'),
    'TB': ('Raymond James Stadium', 27.9759, -82.5033, 'open'),
    'TEN': ('Nissan Stadium', 36.1665, -86.7713, 'open'),
    'WAS': ('Northwest Stadium', 38.9077, -76.8645, 'open'),
}

# WMO weather codes -> (severity, words)
SKY = {0: (0, 'Clear'), 1: (1, 'Mostly clear'), 2: (2, 'Partly cloudy'), 3: (3, 'Cloudy'), 45: (4, 'Fog'), 48: (4, 'Fog'),
       51: (5, 'Drizzle'), 53: (5, 'Drizzle'), 55: (6, 'Drizzle'), 56: (7, 'Freezing drizzle'), 57: (7, 'Freezing drizzle'),
       61: (6, 'Light rain'), 63: (7, 'Rain'), 65: (8, 'Heavy rain'), 66: (8, 'Freezing rain'), 67: (8, 'Freezing rain'),
       71: (7, 'Light snow'), 73: (8, 'Snow'), 75: (9, 'Heavy snow'), 77: (7, 'Snow grains'),
       80: (6, 'Showers'), 81: (7, 'Showers'), 82: (8, 'Heavy showers'), 85: (8, 'Snow showers'), 86: (9, 'Snow showers'),
       95: (9, 'Thunderstorms'), 96: (10, 'Thunderstorms'), 99: (10, 'Thunderstorms')}


def kind_for(game):
    roof = game[9] or ''
    if roof in ('dome', 'closed'):
        return 'dome' if STADIUMS.get(game[4], ('', 0, 0, ''))[3] == 'dome' else 'closed'
    if roof in ('open', 'outdoors'):
        return 'open'
    return STADIUMS.get(game[4], ('', 0, 0, 'open'))[3]


def fetch(points):
    """points: list of (lat, lon). One request for all of them. Returns a list of hourly dicts."""
    q = {
        'latitude': ','.join(f'{p[0]:.4f}' for p in points),
        'longitude': ','.join(f'{p[1]:.4f}' for p in points),
        'hourly': 'temperature_2m,wind_speed_10m,wind_gusts_10m,precipitation_probability,weather_code',
        'temperature_unit': 'fahrenheit', 'wind_speed_unit': 'mph', 'timezone': 'America/New_York', 'forecast_days': 16,
    }
    url = 'https://api.open-meteo.com/v1/forecast?' + '&'.join(f'{k}={v}' for k, v in q.items())
    req = urllib.request.Request(url, headers={'User-Agent': 'gridiron-forecast (github.com/cartercorbet-web/gridiron-forecast)'})
    for attempt in range(3):  # the service sometimes answers 503 for a moment
        try:
            with urllib.request.urlopen(req, timeout=40) as r:
                js = json.load(r)
            break
        except Exception:
            if attempt == 2:
                raise
            time.sleep(6)
    js = js if isinstance(js, list) else [js]
    if len(js) != len(points):
        raise RuntimeError('Open-Meteo returned %d locations for %d' % (len(js), len(points)))
    return [j['hourly'] for j in js]


def window(hourly, date, time):
    """The three hours from kickoff (kickoff rounded down to the hour)."""
    hh = int((time or '13:00').split(':')[0])
    start = datetime.strptime(f'{date} {hh:02d}:00', '%Y-%m-%d %H:%M')
    want = [(start + timedelta(hours=i)).strftime('%Y-%m-%dT%H:%M') for i in range(3)]
    idx = [hourly['time'].index(w) for w in want if w in hourly['time']]
    return idx


def build(data):
    today = datetime.now(ET).date()
    upto = today + timedelta(days=DAYS_AHEAD)
    games = []
    for g in data['schedule']:
        d = datetime.strptime(g[1], '%Y-%m-%d').date()
        if today <= d <= upto and g[4] in STADIUMS:
            games.append(g)
    need = sorted({(STADIUMS[g[4]][1], STADIUMS[g[4]][2]) for g in games if kind_for(g) != 'dome'})
    series = dict(zip(need, fetch(need))) if need else {}
    out = {}
    for g in games:
        name, lat, lon, _ = STADIUMS[g[4]]
        k = kind_for(g)
        rec = {'st': name, 'roof': k}
        if k != 'dome':
            h = series[(lat, lon)]
            idx = window(h, g[1], g[2])
            if idx:
                num = lambda key: [h[key][i] for i in idx if h[key][i] is not None]
                t, w, gu, p, c = num('temperature_2m'), num('wind_speed_10m'), num('wind_gusts_10m'), num('precipitation_probability'), num('weather_code')
                if t and w:
                    rec.update(t=round(t[0]), w=round(sum(w) / len(w)), g=round(max(gu)) if gu else None,
                               p=round(max(p)) if p else None)
                    if c:
                        worst = max(c, key=lambda x: SKY.get(int(x), (0, ''))[0])
                        rec['sky'] = SKY.get(int(worst), (0, ''))[1]
        out[f'{g[3]}-{g[4]}-{g[1]}'] = rec
    return {'fetched': datetime.now(ET).strftime('%Y-%m-%d %H:%M ET'), 'source': 'Open-Meteo', 'days': DAYS_AHEAD, 'games': out}


def main():
    path = sys.argv[1]
    data = json.load(open(path))
    try:
        data['weather'] = build(data)
        n = sum(1 for r in data['weather']['games'].values() if 't' in r)
        print('weather: %d games, %d with a forecast, fetched %s' % (len(data['weather']['games']), n, data['weather']['fetched']))
    except Exception as e:  # keep the site working whatever happens to the weather feed
        print('weather fetch failed:', e)
        got = None
        if len(sys.argv) > 2:
            try:
                src = sys.argv[2]
                if src.startswith('http'):
                    with urllib.request.urlopen(src, timeout=40) as r:
                        got = json.load(r).get('weather')
                else:
                    got = json.load(open(src)).get('weather')
                print('weather copied from', src)
            except Exception as e2:
                print('fallback failed:', e2)
        if got:
            data['weather'] = got
        elif 'weather' not in data:
            print('no weather this run')
    with open(path, 'w') as f:
        json.dump(data, f, separators=(',', ':'))


if __name__ == '__main__':
    main()
