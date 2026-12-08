"""Modello di Poisson per la Serie A: stima delle forze, previsioni walk-forward,
valutazione e simulazione Monte Carlo della classifica finale.

Usato da notebooks/03_poisson.ipynb, 03b_tuning_pesi.ipynb e 03c_backtest_classifica.ipynb.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import poisson

NEOPROMOSSA = (1.0, 1.0)


def carica_dati(cartella_raw):
    """Tutte le stagioni di cartella_raw/seriea_*.csv, ordinate per data."""
    files = sorted(Path(cartella_raw).glob("seriea_*.csv"))
    df = pd.concat([pd.read_csv(f).assign(Season=f.stem[-4:]) for f in files], ignore_index=True)
    df = df[["Season", "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"]].dropna()
    df[["FTHG", "FTAG"]] = df[["FTHG", "FTAG"]].astype(int)
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, format="mixed")
    df = df.sort_values("Date").reset_index(drop=True)
    return df


def stima_forze(train, prior=0, xi=0.0, oggi=None):
    """Forze di attacco/difesa con pesi temporali exp(-xi * giorni) e shrinkage verso 1.

    Con prior=0 e xi=0 sono le medie semplici di gol fatti/subiti divise per la media gol.
    """
    if oggi is None:
        oggi = train["Date"].max()
    w = np.exp(-xi * (oggi - train["Date"]).dt.days.to_numpy())
    casa = pd.DataFrame({"team": train["HomeTeam"], "gf": train["FTHG"], "gs": train["FTAG"], "w": w})
    trasf = pd.DataFrame({"team": train["AwayTeam"], "gf": train["FTAG"], "gs": train["FTHG"], "w": w})
    tutte = pd.concat([casa, trasf])
    tutte["wgf"] = tutte["w"] * tutte["gf"]
    tutte["wgs"] = tutte["w"] * tutte["gs"]
    media_gol = tutte["wgf"].sum() / tutte["w"].sum()
    g = tutte.groupby("team")[["w", "wgf", "wgs"]].sum()
    forze = pd.DataFrame({
        "att": (g["wgf"] + prior * media_gol) / (g["w"] + prior) / media_gol,
        "dif": (g["wgs"] + prior * media_gol) / (g["w"] + prior) / media_gol,
    })
    mc = (w * train["FTHG"]).sum() / w.sum()
    mt = (w * train["FTAG"]).sum() / w.sum()
    return forze, mc, mt


def prob_partita(casa, trasf, forze, media_casa, media_trasf, max_gol=10):
    att_c, dif_c = forze.loc[casa] if casa in forze.index else NEOPROMOSSA
    att_t, dif_t = forze.loc[trasf] if trasf in forze.index else NEOPROMOSSA
    lam = media_casa * att_c * dif_t
    mu = media_trasf * att_t * dif_c
    gol = np.arange(max_gol + 1)
    matrice = np.outer(poisson.pmf(gol, lam), poisson.pmf(gol, mu))
    p_casa = np.tril(matrice, -1).sum()
    p_pari = np.trace(matrice)
    p_trasf = np.triu(matrice, 1).sum()
    return p_casa, p_pari, p_trasf, matrice


def previsioni(df, prior, aggiorna=True, finestra=3, xi=0.0):
    """Probabilità 1X2 walk-forward: per ogni giorno si allena sulle `finestra` stagioni
    precedenti più (se aggiorna) le partite già giocate della stagione."""
    stagioni = sorted(df["Season"].unique())
    righe = []
    for i, s in enumerate(stagioni):
        if i < finestra:
            continue
        passate = df[df["Season"].isin(stagioni[i-finestra:i])]
        corrente = df[df["Season"] == s]
        for giorno, partite in corrente.groupby("Date"):
            if aggiorna:
                train = pd.concat([passate, corrente[corrente["Date"] < giorno]])
            else:
                train = passate
            forze, mc, mt = stima_forze(train, prior, xi, oggi=giorno)
            for row in partite.itertuples():
                p1, px, p2, _ = prob_partita(row.HomeTeam, row.AwayTeam, forze, mc, mt)
                righe.append({"idx": row.Index, "pH": p1, "pD": px, "pA": p2})
    return df.join(pd.DataFrame(righe).set_index("idx"), how="inner")


def valuta(ris, inizio, fine="2100-01-01"):
    """Accuratezza e log-loss 1X2 delle partite con inizio <= Date < fine."""
    t = ris[(ris["Date"] >= inizio) & (ris["Date"] < fine)]
    probs = t[["pH", "pD", "pA"]].to_numpy()
    probs = probs / probs.sum(axis=1, keepdims=True)
    pred = np.array(["H", "D", "A"])[probs.argmax(axis=1)]
    col = t["FTR"].map({"H": 0, "D": 1, "A": 2}).to_numpy()
    acc = (pred == t["FTR"]).mean()
    logloss = -np.log(probs[np.arange(len(t)), col]).mean()
    return acc, logloss


def numero_giornata(corrente):
    """Giornata raggiunta: numero di partite giocate più frequente tra le squadre (moda).

    Con recuperi in sospeso o anticipi le squadre non hanno tutte lo stesso numero di
    partite: in quel caso stampa un avviso con quelle diverse dalla moda. A parità di
    frequenza vince il numero più alto.
    """
    partite = pd.concat([corrente["HomeTeam"], corrente["AwayTeam"]]).value_counts()
    g = int(partite.mode().max())
    diverse = partite[partite != g].sort_index()
    if len(diverse):
        elenco = ", ".join(f"{s} {n}" for s, n in diverse.items())
        print(f"ATTENZIONE: giornata {g}, ma non tutte le squadre hanno giocato {g} partite: {elenco}")
    return g


def _intensita(forze, mc, mt, restanti):
    lam = np.array([mc * forze.at[c, "att"] * forze.at[t, "dif"] for c, t in restanti])
    mu = np.array([mt * forze.at[t, "att"] * forze.at[c, "dif"] for c, t in restanti])
    return lam, mu


def simula_classifica(df, stagione, n_giocate, modo, xi, prior, B=200, N=10000, seed=42,
                      xi_range=(0.002, 0.003, 0.004), con_punti=False):
    """Monte Carlo della classifica finale di `stagione` dopo le prime `n_giocate` partite.

    Training: 3 stagioni precedenti + le prime n_giocate partite di `stagione` (ordine per data).
    modo: "fisso" (forze stimate una volta), "bootstrap" (B ricampionamenti delle partite di
    training) o "bootstrap_xi" (come bootstrap, con xi estratto a caso da xi_range).
    Spareggi: punti, poi differenza reti, poi sorteggio.

    Restituisce (tabella, posizioni): tabella con punti_ora, punti_finali, scudetto, top4,
    retrocessione (ordinata per punti_finali); posizioni = DataFrame N x squadre con la
    posizione finale (1-20) in ogni simulazione. Con con_punti=True aggiunge la matrice dei
    punti finali (N x squadre, stesso ordine di colonne).
    """
    stagioni = sorted(df["Season"].unique())
    i = stagioni.index(stagione)
    if i < 3:
        raise ValueError(f"{stagione}: servono 3 stagioni precedenti nei dati")
    tutta = df[df["Season"] == stagione]
    if not 0 <= n_giocate <= len(tutta):
        raise ValueError(f"n_giocate={n_giocate}, ma {stagione} ha {len(tutta)} partite nei dati")
    giocate_df = tutta.iloc[:n_giocate]
    train = pd.concat([df[df["Season"].isin(stagioni[i-3:i])], giocate_df])

    squadre = sorted(set(tutta["HomeTeam"]) | set(tutta["AwayTeam"]))
    idx = {s: k for k, s in enumerate(squadre)}
    giocate = set(zip(giocate_df["HomeTeam"], giocate_df["AwayTeam"]))
    restanti = [(c, t) for c in squadre for t in squadre if c != t and (c, t) not in giocate]

    punti0 = np.zeros(len(squadre))
    dr0 = np.zeros(len(squadre))
    for r in giocate_df.itertuples():
        c, t = idx[r.HomeTeam], idx[r.AwayTeam]
        punti0[c] += 3 if r.FTR == "H" else 1 if r.FTR == "D" else 0
        punti0[t] += 3 if r.FTR == "A" else 1 if r.FTR == "D" else 0
        dr0[c] += r.FTHG - r.FTAG
        dr0[t] += r.FTAG - r.FTHG

    def forze_complete(forze):
        return forze.reindex(squadre).fillna({"att": NEOPROMOSSA[0], "dif": NEOPROMOSSA[1]})

    rng = np.random.default_rng(seed)
    if modo == "fisso":
        forze, mc, mt = stima_forze(train, prior, xi)
        lam, mu = _intensita(forze_complete(forze), mc, mt, restanti)
        gc = rng.poisson(lam, size=(N, len(restanti)))
        gt = rng.poisson(mu, size=(N, len(restanti)))
    elif modo in ("bootstrap", "bootstrap_xi"):
        assert N % B == 0, "N deve essere multiplo di B"
        oggi = train["Date"].max()
        blocchi_c, blocchi_t = [], []
        for b in range(B):
            campione = train.iloc[rng.choice(len(train), size=len(train), replace=True)]
            xi_b = rng.choice(xi_range) if modo == "bootstrap_xi" else xi
            forze_b, mc_b, mt_b = stima_forze(campione, prior, xi_b, oggi=oggi)
            lam_b, mu_b = _intensita(forze_complete(forze_b), mc_b, mt_b, restanti)
            blocchi_c.append(rng.poisson(lam_b, size=(N // B, len(restanti))))
            blocchi_t.append(rng.poisson(mu_b, size=(N // B, len(restanti))))
        gc = np.concatenate(blocchi_c)
        gt = np.concatenate(blocchi_t)
    else:
        raise ValueError(f"modo sconosciuto: {modo}")

    punti = np.tile(punti0, (N, 1))
    dr = np.tile(dr0, (N, 1))
    for j, (c, t) in enumerate(restanti):
        ic, it = idx[c], idx[t]
        pari = gc[:, j] == gt[:, j]
        punti[:, ic] += 3 * (gc[:, j] > gt[:, j]) + pari
        punti[:, it] += 3 * (gt[:, j] > gc[:, j]) + pari
        dr[:, ic] += gc[:, j] - gt[:, j]
        dr[:, it] += gt[:, j] - gc[:, j]

    chiave = punti + dr / 1000 + rng.random(punti.shape) / 1e6
    posizione = (-chiave).argsort(axis=1).argsort(axis=1) + 1

    tabella = pd.DataFrame({
        "punti_ora": punti0.astype(int),
        "punti_finali": punti.mean(axis=0),
        "scudetto": (posizione == 1).mean(axis=0),
        "top4": (posizione <= 4).mean(axis=0),
        "retrocessione": (posizione >= 18).mean(axis=0),
    }, index=squadre).sort_values("punti_finali", ascending=False)
    posizioni = pd.DataFrame(posizione, columns=squadre)
    if con_punti:
        return tabella, posizioni, pd.DataFrame(punti, columns=squadre)
    return tabella, posizioni
