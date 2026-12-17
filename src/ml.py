"""Feature e modelli di machine learning per le probabilità 1X2 (notebooks/05_modelli.ipynb e
src/verifica_avanti.py).

Solo analisi: la previsione della classifica usa il Poisson di modello.py. Richiede le librerie
di requirements-ml.txt (scikit-learn, xgboost).
"""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from elo import calcola_elo
from modello import previsioni

ESITI = ["H", "D", "A"]
P = ["pH", "pD", "pA"]
SEED = 42

# le 17 feature di notebooks/04_feature.ipynb (data/processed/feature.csv)
FEATURE_04 = ["elo_home", "elo_away", "elo_diff"] + [
    f"{lato}_{c}" for lato in ("home", "away")
    for c in ("punti_5", "gf_5", "gs_5", "punti_20", "gf_20", "gs_20", "riposo")]
FEATURE_TIRI = [f"{lato}_{c}_{n}" for lato in ("home", "away") for c in ("tf", "tc") for n in (5, 20)]
FEATURE_POISSON = ["pois_pH", "pois_pD", "pois_pA", "pois_lam", "pois_mu"]


def feature_04(df):
    """Le 17 feature di notebooks/04_feature.ipynb, calcolate qui invece che lette da feature.csv
    (stessi valori, stessi NaN): Elo prima della partita (src/elo.py, K = 20, HOME_ADV = 25) e,
    per ogni squadra, punti, gol fatti e subiti medi nelle ultime 5 e 20 partite e giorni di
    riposo (al massimo 14). Formato lungo per squadra, ordine per data, shift(1): solo partite
    precedenti, anche di stagioni passate. df ordinato per data (carica_dati); stesso indice."""
    partite, _ = calcola_elo(df, K=20, HOME_ADV=25)
    elo = pd.DataFrame({"elo_home": partite["elo_home"], "elo_away": partite["elo_away"]}, index=df.index)
    elo["elo_diff"] = elo["elo_home"] - elo["elo_away"]

    casa = df[["Date", "HomeTeam", "FTHG", "FTAG", "FTR"]].rename(columns={"HomeTeam": "team", "FTHG": "gf", "FTAG": "gs"})
    casa["punti"] = casa["FTR"].map({"H": 3, "D": 1, "A": 0})
    casa["in_casa"] = 1
    trasf = df[["Date", "AwayTeam", "FTAG", "FTHG", "FTR"]].rename(columns={"AwayTeam": "team", "FTAG": "gf", "FTHG": "gs"})
    trasf["punti"] = trasf["FTR"].map({"A": 3, "D": 1, "H": 0})
    trasf["in_casa"] = 0
    lunga = pd.concat([casa, trasf]).drop(columns="FTR").sort_values(["team", "Date"])
    g = lunga.groupby("team")
    for n in (5, 20):
        for c in ("punti", "gf", "gs"):
            lunga[f"{c}_{n}"] = g[c].transform(lambda s: s.shift(1).rolling(n, min_periods=1).mean())
    lunga["riposo"] = g["Date"].diff().dt.days.clip(upper=14)
    col = ["punti_5", "gf_5", "gs_5", "punti_20", "gf_20", "gs_20", "riposo"]
    h = lunga[lunga["in_casa"] == 1][col].add_prefix("home_")
    a = lunga[lunga["in_casa"] == 0][col].add_prefix("away_")
    return elo.join(h).join(a)[FEATURE_04]


def feature_tiri(df):
    """Tiri in porta fatti (tf) e concessi (tc) medi nelle ultime 5 e 20 partite di ogni squadra,
    prima della partita: stessa logica di 04_feature (formato lungo per squadra, ordine per data,
    shift(1) e media mobile con min_periods=1; le partite precedenti possono essere di stagioni
    passate). Colonne home_tf_5, home_tc_5, ..., away_tc_20, stesso indice di df."""
    casa = pd.DataFrame({"Date": df["Date"], "team": df["HomeTeam"], "tf": df["HST"], "tc": df["AST"], "in_casa": 1})
    trasf = pd.DataFrame({"Date": df["Date"], "team": df["AwayTeam"], "tf": df["AST"], "tc": df["HST"], "in_casa": 0})
    lunga = pd.concat([casa, trasf]).sort_values(["team", "Date"])
    g = lunga.groupby("team")
    for n in (5, 20):
        for c in ("tf", "tc"):
            lunga[f"{c}_{n}"] = g[c].transform(lambda s: s.shift(1).rolling(n, min_periods=1).mean())
    col = [f"{c}_{n}" for c in ("tf", "tc") for n in (5, 20)]
    h = lunga[lunga["in_casa"] == 1][col].add_prefix("home_")
    a = lunga[lunga["in_casa"] == 0][col].add_prefix("away_")
    return df[[]].join(h).join(a)[FEATURE_TIRI]


def feature_poisson(df, prior, xi):
    """Probabilità 1X2 (normalizzate) e gol attesi del Poisson walk-forward come feature.

    Dal 2019/20 sono esattamente quelle di produzione (previsioni con finestra di 3 stagioni);
    per le prime stagioni, che non hanno 3 stagioni prima, si usa tutta la storia disponibile
    (finestra 1 per la seconda stagione dei dati, 2 per la terza). Con xi = 0,003 le partite di
    3 anni prima pesano circa il 4%: la differenza è piccola."""
    stagioni = sorted(df["Season"].unique())
    parti = []
    for finestra in (1, 2, 3):
        r = previsioni(df, prior, xi=xi, finestra=finestra, con_intensita=True)
        tieni = r["Season"].isin(stagioni[finestra:finestra + 1] if finestra < 3 else stagioni[3:])
        parti.append(r[tieni])
    r = pd.concat(parti).sort_index()
    p = r[P].div(r[P].sum(axis=1), axis=0)
    return pd.DataFrame({"pois_pH": p["pH"], "pois_pD": p["pD"], "pois_pA": p["pA"],
                         "pois_lam": r["lam"], "pois_mu": r["mu"]}, index=r.index)


def etichette(ftr):
    """FTR -> 0 (H), 1 (D), 2 (A), l'ordine delle colonne di predict_proba."""
    return ftr.map({"H": 0, "D": 1, "A": 2}).to_numpy()


def logistica(C):
    """Regressione logistica multinomiale con L2: mediana del training per i valori mancanti,
    standardizzazione (allenata solo sul training), poi softmax su 3 classi."""
    return Pipeline([("imputa", SimpleImputer(strategy="median")), ("scala", StandardScaler()),
                     ("lr", LogisticRegression(C=C, max_iter=5000))])


def xgboost(max_depth, learning_rate, min_child_weight, n_alberi, early_stopping=None, seed=SEED):
    """XGBoost multi:softprob (3 classi); i valori mancanti li gestisce da solo. Un thread per
    modello (i modelli si allenano in parallelo con joblib) e seed fisso: risultati riproducibili."""
    return XGBClassifier(objective="multi:softprob", n_estimators=n_alberi, max_depth=max_depth,
                         learning_rate=learning_rate, min_child_weight=min_child_weight,
                         subsample=0.8, colsample_bytree=0.8, tree_method="hist", eval_metric="mlogloss",
                         early_stopping_rounds=early_stopping, random_state=seed, n_jobs=1)


def perdite(p, y):
    """Per partita: log-loss, Brier 1X2 e 1 se l'esito più probabile è quello avvenuto.
    p: array (n, 3) nell'ordine H, D, A; y: etichette 0/1/2."""
    p = np.asarray(p, dtype=float)
    p = p / p.sum(axis=1, keepdims=True)
    n = np.arange(len(y))
    return pd.DataFrame({"ll": -np.log(p[n, y]), "brier": ((p - np.eye(3)[y]) ** 2).sum(axis=1),
                         "giusto": (p.argmax(axis=1) == y).astype(float)})
