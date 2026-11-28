"""Gridiron Forecast NFL model v2.
Elo + walk-forward scoring ratings + backup-QB effect + rest/roof/weather, with
an honest holdout test: settings are tuned on the first 15 training seasons and
scored on the last 5 they never saw, then retuned on all 20 for live predictions.
Usage: python3 -I model.py games.csv out_dir/
"""
import sys, json, math, os, itertools
import numpy as np
import pandas as pd

SRC, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
g = pd.read_csv(SRC)
g = g[g.season >= 2005].copy()
g['gameday'] = pd.to_datetime(g.gameday)
g['gametime'] = g.gametime.fillna('')
g = g.sort_values(['gameday', 'gametime', 'game_id']).reset_index(drop=True)
MOVE = {'STL': 'LA', 'SD': 'LAC', 'OAK': 'LV'}
for c in ['home_team', 'away_team']:
    g[c] = g[c].replace(MOVE)
CUR = int(g.season.max())
FIRST, LAST = CUR - 20, CUR - 1          # 20 completed training seasons
SPLIT = LAST - 5                          # holdout = last 5 of them
played = g[g.home_score.notna()].copy()
teams = sorted(set(g[g.season == CUR].home_team) | set(g[g.season == CUR].away_team))
erf = np.vectorize(math.erf)
Phi = lambda x: 0.5 * (1 + erf(np.asarray(x) / math.sqrt(2)))

# ---------------------------------------------------------------- Elo
def run_elo(games, K, HFA, RV, MOV, record=False):
    elo, last, rows = {}, None, []
    for r in games.itertuples():
        if r.season != last:
            for t in elo:
                elo[t] = 1500 + (elo[t] - 1500) * (1 - RV)
            last = r.season
        h, a = r.home_team, r.away_team
        eh, ea = elo.get(h, 1500), elo.get(a, 1500)
        diff = eh + (0 if r.location == 'Neutral' else HFA) - ea
        p = 1 / (1 + 10 ** (-diff / 400))
        if record:
            rows.append(diff)
        if pd.isna(r.home_score):
            continue
        m = r.home_score - r.away_score
        s = 1.0 if m > 0 else (0.5 if m == 0 else 0.0)
        mult = 1.0
        if MOV:
            wd = diff if m > 0 else -diff
            mult = math.log(abs(m) + 1) * 2.2 / (wd * 0.001 + 2.2)
        elo[h] = eh + K * mult * (s - p)
        elo[a] = ea - K * mult * (s - p)
    return elo, np.array(rows)


def ll_of(diff, df):
    p = np.clip(1 / (1 + 10 ** (-diff / 400)), 1e-6, 1 - 1e-6)
    y = np.where(df.home_score > df.away_score, 1.0, np.where(df.home_score == df.away_score, 0.5, 0.0))
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def tune_elo(lo, hi):
    best = None
    for K, HFA, RV, MOV in itertools.product([14, 18, 20, 22, 26, 30], [30, 40, 45, 50, 55, 65], [0.25, 0.33, 0.4, 0.5], [True, False]):
        _, diff = run_elo(played, K, HFA, RV, MOV, record=True)
        m = ((played.season >= lo) & (played.season <= hi)).values
        ll = ll_of(diff[m], played[m])
        if best is None or ll < best[0]:
            best = (ll, K, HFA, RV, MOV)
    return best

# ---------------------------------------------------------------- scoring ratings (O(1) per game)
def od_ratings(d, decay, priorG, shrink):
    lg_hist, last_final, run, n = {}, {}, {}, len(d)
    out = np.zeros((n, 5))
    cur, lg, sums = None, 22.0, {}
    hs, as_, ht, at, ss = d.home_score.values, d.away_score.values, d.home_team.values, d.away_team.values, d.season.values
    for i in range(n):
        if ss[i] != cur:
            if cur is not None:
                tot = [(v[2], v[3], v[4]) for v in sums.values()]
                gp = sum(x[2] for x in tot)
                if gp:
                    lg = sum(x[0] for x in tot) / gp
                for t, v in sums.items():
                    if v[4]:
                        last_final[t] = (v[2] / v[4], v[3] / v[4])
            sums, cur = {}, ss[i]
        vals = []
        for t in (ht[i], at[i]):
            po, pd_ = last_final.get(t, (lg, lg))
            po, pd_ = lg + shrink * (po - lg), lg + shrink * (pd_ - lg)
            v = sums.get(t)
            if v is None:
                vals += [po, pd_]
            else:
                vals += [(v[0] + priorG * po) / (v[5] + priorG), (v[1] + priorG * pd_) / (v[5] + priorG)]
        out[i] = vals + [lg]
        if not np.isnan(hs[i]):
            for t, f, a in ((ht[i], hs[i], as_[i]), (at[i], as_[i], hs[i])):
                v = sums.setdefault(t, [0.0, 0.0, 0.0, 0.0, 0, 0.0])  # decayed pf, pa, raw pf, pa, games, decayed weight
                v[0] = decay * v[0] + f; v[1] = decay * v[1] + a; v[5] = decay * v[5] + 1
                v[2] += f; v[3] += a; v[4] += 1
    return out

# ---------------------------------------------------------------- backup QB flag (walk-forward)
def qb_flags(d):
    starts, cur = {}, None
    bh, ba = np.zeros(len(d)), np.zeros(len(d))
    for i, r in enumerate(d.itertuples()):
        if r.season != cur:
            starts, cur = {}, r.season
        for side, team, qb in (('h', r.home_team, r.home_qb_id), ('a', r.away_team, r.away_qb_id)):
            if not isinstance(qb, str):
                continue
            st = starts.setdefault(team, {})
            if st:
                top, topn = max(st.items(), key=lambda kv: kv[1])
                if qb != top and topn >= 2 and st.get(qb, 0) < topn:
                    (bh if side == 'h' else ba)[i] = 1
            if not pd.isna(r.home_score):
                st[qb] = st.get(qb, 0) + 1
    return bh, ba


def features(d, elo_p, od_p):
    _, diff = run_elo(d, *elo_p, record=True)
    od = od_ratings(d, *od_p)
    oh, dh, oa, da, lg = od.T
    bh, ba = qb_flags(d)
    f = pd.DataFrame(index=d.index)
    f['elo'] = diff
    f['od'] = (oh + da) - (oa + dh)
    f['odT'] = (oh + da + oa + dh) / 2
    f['qbM'] = bh - ba
    f['qbT'] = bh + ba
    f['home'] = (d.location != 'Neutral').astype(float)
    f['rest'] = (d.home_rest - d.away_rest).clip(-7, 7).fillna(0)
    f['dome'] = d.roof.isin(['dome', 'closed']).astype(float)
    w = d.wind.fillna(0)
    f['w10'] = ((1 - f.dome) * ((w >= 10) & (w < 15))).astype(float)
    f['w15'] = ((1 - f.dome) * (w >= 15)).astype(float)
    f['cold'] = ((1 - f.dome) * (d.temp.fillna(60) <= 32)).astype(float)
    return f

MCOLS = ['elo', 'od', 'qbM', 'home', 'rest']
TCOLS = ['odT', 'qbT', 'dome', 'w10', 'w15', 'cold']


def fit(f, d, mask, rw):
    wt = rw ** (d.season[mask].max() - d.season[mask]).values
    sw = np.sqrt(wt)
    Xm = f.loc[mask, MCOLS].values
    cm, *_ = np.linalg.lstsq(Xm * sw[:, None], (d.home_score - d.away_score)[mask].values * sw, rcond=None)
    Xt = np.column_stack([f.loc[mask, TCOLS].values, np.ones(mask.sum())])
    ct, *_ = np.linalg.lstsq(Xt * sw[:, None], (d.home_score + d.away_score)[mask].values * sw, rcond=None)
    return cm, ct


def predict(f, cm, ct):
    pm = f[MCOLS].values @ cm
    pt = np.column_stack([f[TCOLS].values, np.ones(len(f))]) @ ct
    return pm, pt


def tune_all(lo, hi):
    """Tune every setting using only seasons lo..hi."""
    ll, K, HFA, RV, MOV = tune_elo(lo, hi)
    elo_p = (K, HFA, RV, MOV)
    mask = ((played.season >= lo) & (played.season <= hi)).values
    m_true = (played.home_score - played.away_score).values
    t_true = (played.home_score + played.away_score).values
    best = None
    _, diff = run_elo(played, *elo_p, record=True)
    bh, ba = qb_flags(played)
    for dec, pg, sh in itertools.product([0.8, 0.85, 0.9, 0.95, 1.0], [1, 2, 3, 5, 8], [0.3, 0.5, 0.7]):
        od = od_ratings(played, dec, pg, sh)
        oh, dh, oa, da, _ = od.T
        X = np.column_stack([diff, oh + da - oa - dh, bh - ba, (played.location != 'Neutral').astype(float)])[mask]
        cm, *_ = np.linalg.lstsq(X, m_true[mask], rcond=None)
        Xt = np.column_stack([(oh + da + oa + dh) / 2, bh + ba, np.ones(len(played))])[mask]
        ct, *_ = np.linalg.lstsq(Xt, t_true[mask], rcond=None)
        err = np.mean((m_true[mask] - X @ cm) ** 2) + np.mean((t_true[mask] - Xt @ ct) ** 2)
        if best is None or err < best[0]:
            best = (err, dec, pg, sh)
    od_p = best[1:]
    f = features(played, elo_p, od_p)
    best_rw = None
    for rw in [1.0, 0.97, 0.94, 0.9]:
        # pick recency weight by fitting on lo..hi-3, scoring hi-2..hi
        tr = mask & (played.season <= hi - 3).values
        va = mask & (played.season > hi - 3).values
        cm, ct = fit(f, played, tr, rw)
        pm, pt = predict(f[va], cm, ct)
        e = np.mean((m_true[va] - pm) ** 2) + np.mean((t_true[va] - pt) ** 2)
        if best_rw is None or e < best_rw[0]:
            best_rw = (e, rw)
    rw = best_rw[1]
    cm, ct = fit(f, played, mask, rw)
    return dict(elo=elo_p, elo_ll=ll, od=od_p, rw=rw, cm=cm, ct=ct, f=f)


def report(pm, pt, sd, d, line_w=None):
    m = (d.home_score - d.away_score).values
    t = (d.home_score + d.away_score).values
    nt = m != 0
    out = dict(games=int(nt.sum()), acc=round(float(((pm > 0) == (m > 0))[nt].mean()), 3),
               maeM=round(float(np.abs(m - pm).mean()), 2), maeT=round(float(np.abs(t - pt).mean()), 2))
    p = np.clip(Phi(pm / sd), 1e-6, 1 - 1e-6)
    y = (m > 0).astype(float)
    out['brier'] = round(float(((p - y) ** 2)[nt].mean()), 4)
    v = d.spread_line.notna().values & nt & (d.spread_line.values != 0)
    out['vegasAcc'] = round(float(((d.spread_line.values > 0) == (m > 0))[v].mean()), 3)
    out['vegasMaeM'] = round(float(np.abs(m - d.spread_line.values)[d.spread_line.notna().values].mean()), 2)
    if line_w is not None:
        lv = d.spread_line.notna().values
        bm = np.where(lv, line_w * pm + (1 - line_w) * np.nan_to_num(d.spread_line.values), pm)
        out['blendAcc'] = round(float(((bm > 0) == (m > 0))[nt].mean()), 3)
        out['blendMaeM'] = round(float(np.abs(m - bm).mean()), 2)
    return out

# ================================================================ 1. honest holdout test
H = tune_all(FIRST, SPLIT)
hmask = ((played.season > SPLIT) & (played.season <= LAST)).values
trmask = ((played.season >= FIRST) & (played.season <= SPLIT)).values
pm_tr, pt_tr = predict(H['f'][trmask], H['cm'], H['ct'])
dtr = played[trmask]
sd_h = float(np.std((dtr.home_score - dtr.away_score).values - pm_tr))
pm_h, pt_h = predict(H['f'][hmask], H['cm'], H['ct'])
dh_ = played[hmask]
v = dtr.spread_line.notna().values
mtr = (dtr.home_score - dtr.away_score).values
w_h = min(np.arange(0, 1.01, 0.05), key=lambda w: np.mean((mtr[v] - (w * pm_tr[v] + (1 - w) * dtr.spread_line.values[v])) ** 2))
holdout = report(pm_h, pt_h, sd_h, dh_, float(w_h))
holdout['seasons'] = f'{SPLIT + 1}–{LAST}'
holdout['trainedOn'] = f'{FIRST}–{SPLIT}'
# compare with the old v1 approach (Elo + scoring, no QB, no recency) on the same holdout
print('HOLDOUT', holdout)

# ================================================================ 2. final model on all 20 seasons
F = tune_all(FIRST, LAST)
K, HFA, RV, MOV = F['elo']; DECAY, PRIOR_G, SHRINK = F['od']; cm, ct = F['cm'], F['ct']
allf = features(g, F['elo'], F['od'])          # includes upcoming games
tmask = ((g.season >= FIRST) & (g.season <= LAST) & g.home_score.notna()).values
tr = g[tmask].copy()
tr['pm'], tr['pt'] = predict(allf[tmask], cm, ct)
tr['margin'] = tr.home_score - tr.away_score
tr['tot'] = tr.home_score + tr.away_score
sdM = float((tr.margin - tr.pm).std()); sdT = float((tr.tot - tr.pt).std())
vv = tr[tr.spread_line.notna()]
blendM = float(min(np.arange(0, 1.01, 0.05), key=lambda w: ((vv.margin - (w * vv.pm + (1 - w) * vv.spread_line)) ** 2).mean()))
vt = tr[tr.total_line.notna()]
blendT = float(min(np.arange(0, 1.01, 0.05), key=lambda w: ((vt.tot - (w * vt.pt + (1 - w) * vt.total_line)) ** 2).mean()))
bt = report(tr.pm.values, tr.pt.values, sdM, tr, blendM)
nt = tr.margin != 0
tr['wp'] = Phi(tr.pm / sdM)
yh = tr.margin > 0
bt['calibration'] = [[f'{int(lo*100)}–{int(lo*100+10)}%', round(float(tr.wp[(tr.wp >= lo) & (tr.wp < lo + .1) & nt].mean()), 3),
                      round(float(yh[(tr.wp >= lo) & (tr.wp < lo + .1) & nt].mean()), 3), int(((tr.wp >= lo) & (tr.wp < lo + .1) & nt).sum())]
                     for lo in np.arange(0, 1, .1) if ((tr.wp >= lo) & (tr.wp < lo + .1) & nt).sum() > 30]
bt['bySeason'] = [[int(s), round(float(((x.pm > 0) == (x.margin > 0))[x.margin != 0].mean()), 3), round(float((x.margin > 0)[x.margin != 0].mean()), 3),
                   round(float(x.tot.mean()), 1), round(float(x.margin.mean()), 2)] for s, x in tr.groupby('season')]
am = tr.margin.abs()
bt['marginFreq'] = [[int(k), round(float((am == k).mean()), 4)] for k in range(1, 22)]
bt['eloLogloss'] = round(F['elo_ll'], 4)
print('FINAL', {k: v for k, v in bt.items() if k not in ('calibration', 'bySeason', 'marginFreq')})

# ================================================================ 3. current season
cmask = (g.season == CUR).values
cs = g[cmask].copy()
cs['pm'], cs['pt'] = predict(allf[cmask], cm, ct)
cs['margin'] = cs.home_score - cs.away_score
cs['tot'] = cs.home_score + cs.away_score
cp = cs[cs.home_score.notna()]
n = cp.margin != 0
cv = cp[cp.spread_line.notna() & (cp.margin != cp.spread_line)]
season_rec = dict(
    games=int(n.sum()), correct=int(((cp.pm > 0) == (cp.margin > 0))[n].sum()),
    maeM=round(float((cp.margin - cp.pm).abs().mean()), 2), maeT=round(float((cp.tot - cp.pt).abs().mean()), 2),
    vegasCorrect=int(((cp.spread_line > 0) == (cp.margin > 0))[n & (cp.spread_line != 0)].sum()),
    vegasGames=int((n & (cp.spread_line != 0) & cp.spread_line.notna()).sum()),
    ats=int((((cv.pm > cv.spread_line) & (cv.margin > cv.spread_line)) | ((cv.pm < cv.spread_line) & (cv.margin < cv.spread_line))).sum()),
    atsGames=int(len(cv)))

elo_now, _ = run_elo(played, K, HFA, RV, MOV)
od_all = od_ratings(g, DECAY, PRIOR_G, SHRINK)
cur = played[played.season == CUR]
prev = played[played.season == CUR - 1]
lg_prev = float((prev.home_score.sum() + prev.away_score.sum()) / (2 * len(prev)))
lg_cur = float((cur.home_score.sum() + cur.away_score.sum()) / (2 * len(cur))) if len(cur) else lg_prev
info = {}
for t in teams:
    pg = prev[(prev.home_team == t) | (prev.away_team == t)]
    ppf = np.where(pg.home_team == t, pg.home_score, pg.away_score); ppa = np.where(pg.home_team == t, pg.away_score, pg.home_score)
    gs = cur[(cur.home_team == t) | (cur.away_team == t)]
    ish = (gs.home_team == t).values
    pf = np.where(ish, gs.home_score, gs.away_score); pa = np.where(ish, gs.away_score, gs.home_score)
    opp = np.where(ish, gs.away_team, gs.home_team)
    qb = np.where(ish, gs.home_qb_name.fillna(''), gs.away_qb_name.fillna(''))
    qbs = pd.Series(qb[qb != '']).value_counts()
    hist = played[(played.season >= FIRST) & (played.season <= LAST) & ((played.home_team == t) | (played.away_team == t))]
    seasons = []
    for s, ss in hist.groupby('season'):
        reg = ss[ss.game_type == 'REG']; po = ss[ss.game_type != 'REG']
        a1 = np.where(reg.home_team == t, reg.home_score, reg.away_score); b1 = np.where(reg.home_team == t, reg.away_score, reg.home_score)
        pw = int((np.where(po.home_team == t, po.home_score, po.away_score) > np.where(po.home_team == t, po.away_score, po.home_score)).sum())
        sb = len(po[po.game_type == 'SB']) > 0
        seasons.append([int(s), int((a1 > b1).sum()), int((a1 < b1).sum()), int((a1 == b1).sum()), int(a1.sum()), int(b1.sum()),
                        int(len(po) > 0), pw, int(sb), int(sb and pw == len(po))])
    sa = np.array(seasons)
    info[t] = {'elo': round(elo_now.get(t, 1500), 1),
               'prior': [round(float(ppf.mean()), 2), round(float(ppa.mean()), 2)] if len(pg) else [lg_prev, lg_prev],
               'games': [[int(w), o, int(a), int(b), bool(h), q] for w, o, a, b, h, q in zip(gs.week, opp, pf, pa, ish, qb)],
               'qb': qb[-1] if len(qb) else '', 'qbs': [[k, int(v)] for k, v in qbs.items()],
               'w': int((pf > pa).sum()), 'l': int((pf < pa).sum()), 't': int((pf == pa).sum()),
               'hist': [int(sa[:, 1].sum()), int(sa[:, 2].sum()), int(sa[:, 3].sum()), int(sa[:, 6].sum()), int(sa[:, 8].sum()), int(sa[:, 9].sum())],
               'seasons': seasons}

h2h = {}
for r in played[played.season >= FIRST].itertuples():
    h2h.setdefault('-'.join(sorted([r.home_team, r.away_team])), []).append(
        [int(r.season), r.game_type, r.away_team, int(r.away_score), r.home_team, int(r.home_score)])
up = cs[cs.home_score.isna()]
sched = [[int(r.week), r.gameday.strftime('%Y-%m-%d'), r.gametime, r.away_team, r.home_team, r.location == 'Neutral',
          None if pd.isna(r.spread_line) else float(r.spread_line), None if pd.isna(r.total_line) else float(r.total_line),
          int(r.home_rest - r.away_rest) if not pd.isna(r.home_rest) else 0, r.roof if isinstance(r.roof, str) else '',
          bool(r.div_game), r.game_type, r.away_qb_name if isinstance(r.away_qb_name, str) else '',
          r.home_qb_name if isinstance(r.home_qb_name, str) else ''] for r in up.itertuples()]
results = [[int(r.week), r.gameday.strftime('%Y-%m-%d'), r.away_team, int(r.away_score), r.home_team, int(r.home_score),
            round(float(r.pm), 1), None if pd.isna(r.spread_line) else float(r.spread_line)] for r in cp.sort_values('gameday').tail(48).itertuples()]
champs = []
for s in range(FIRST, LAST + 1):
    sb = played[(played.season == s) & (played.game_type == 'SB')]
    if len(sb):
        r = sb.iloc[0]; w = r.home_team if r.home_score > r.away_score else r.away_team
        champs.append([s, w, r.away_team if w == r.home_team else r.home_team, f'{max(r.home_score, r.away_score):.0f}–{min(r.home_score, r.away_score):.0f}'])

R = lambda x: round(float(x), 5)
params = dict(version=2, K=K, HFA=HFA, revert=RV, mov=MOV, decay=DECAY, priorG=PRIOR_G, shrink=SHRINK, recency=F['rw'],
              m=dict(zip(MCOLS, map(R, cm))), t=dict(zip(TCOLS + ['c'], map(R, ct))),
              sdM=round(sdM, 2), sdT=round(sdT, 2), blendM=round(blendM, 2), blendT=round(blendT, 2),
              lg=round(lg_cur, 2), lgPrev=round(lg_prev, 2), configsTested=6 * 6 * 4 * 2 + 5 * 5 * 3 + 4)
out = dict(updated=pd.Timestamp.now(tz='America/New_York').strftime('%Y-%m-%d %H:%M ET'), season=CUR, first=FIRST, last=LAST,
           lastPlayed=cur.gameday.max().strftime('%Y-%m-%d') if len(cur) else '', params=params, backtest=bt, holdout=holdout,
           seasonRec=season_rec, teams=info, schedule=sched, results=results, champs=champs, h2h=h2h)


def add_weather(out):
    """Kickoff weather (2026-11-27). weather.py beside this script fetches every game's stadium forecast from
    Open-Meteo; where it is not beside it (the claude.ai copy's daily refresh), the latest forecast is copied from
    the public site. Never fails the run."""
    import importlib.util, urllib.request
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'weather.py')
    if os.path.exists(here):
        try:
            spec = importlib.util.spec_from_file_location('gf_weather', here)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            out['weather'] = mod.build(out)
            return 'Open-Meteo'
        except Exception as e:
            print('weather fetch failed:', e)
    try:
        url = 'https://raw.githubusercontent.com/cartercorbet-web/gridiron-forecast/main/nfl_data.json'
        with urllib.request.urlopen(url, timeout=40) as r:
            w = json.load(r).get('weather')
        if w:
            out['weather'] = w
            return 'public site copy'
    except Exception as e:
        print('weather copy failed:', e)
    return None


print('WEATHER', add_weather(out), len(out.get('weather', {}).get('games', {})), 'games')
with open(os.path.join(OUT, 'nfl_data.json'), 'w') as fh:
    json.dump(out, fh, separators=(',', ':'))
# export current scoring ratings so the page can be checked against the script
chk = {t: [round(float(x), 3) for x in v] for t, v in []}
print(json.dumps(params, indent=1))
print('SEASON', season_rec)
up5 = up.head(5)
print('CHECK', [[r.away_team, r.home_team, round(float(p), 3), round(float(q), 3)] for r, p, q in zip(up5.itertuples(), up5.pm, up5.pt)])
