"""Modello di Poisson per la Serie A: stima delle forze, previsioni walk-forward,
valutazione e simulazione Monte Carlo della classifica finale.

Usato da notebooks/03_poisson.ipynb, 03b_tuning_pesi.ipynb, 03c_backtest_classifica.ipynb,
03d_backtest_drift.ipynb, 03e_confronto_quote.ipynb, 03f_pareggi_casa.ipynb e da src/aggiorna.py.
"""
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import poisson

NEOPROMOSSA = (1.0, 1.0)


COLONNE_BASE = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"]


def carica_dati(cartella_raw, colonne_extra=()):
    """Tutte le stagioni di cartella_raw/seriea_*.csv, ordinate per data.

    Legge solo le colonne base (più Season, dal nome del file) e quelle in colonne_extra (per
    esempio le quote B365H, B365D, B365A, AvgH, AvgD, AvgA): una colonna extra che manca in una
    stagione resta NaN. Le righe senza una delle colonne base vengono scartate.
    """
    files = sorted(Path(cartella_raw).glob("seriea_*.csv"))
    colonne = COLONNE_BASE + [c for c in colonne_extra if c not in COLONNE_BASE]
    parti = []
    for f in files:
        parte = pd.read_csv(f, usecols=lambda c: c in colonne)
        mancanti = [c for c in COLONNE_BASE if c not in parte.columns]
        if mancanti:
            raise ValueError(f"{f.name}: mancano le colonne {mancanti}")
        parte = parte.reindex(columns=colonne)   # colonne extra assenti -> NaN
        parte.insert(0, "Season", f.stem[-4:])
        parti.append(parte)
    df = pd.concat(parti, ignore_index=True)
    df = df.dropna(subset=["Season"] + COLONNE_BASE)
    df[["FTHG", "FTAG"]] = df[["FTHG", "FTAG"]].astype(int)
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, format="mixed")
    df = df.sort_values("Date").reset_index(drop=True)
    return df


def gol_con_tiri(train, w, w_tiri):
    """Gol "misti" (in casa, in trasferta) per stima_forze: w_tiri · gol reali + (1 − w_tiri) ·
    gol attesi, con gol attesi = tiri in porta (HST, AST) × conversione del campionato.
    Conversione = Σ w·gol / Σ w·tiri in porta sul training, con gli stessi pesi temporali w
    (gol e tiri in casa e in trasferta insieme: nessuna informazione dal futuro)."""
    conv = (w * (train["FTHG"] + train["FTAG"])).sum() / (w * (train["HST"] + train["AST"])).sum()
    casa = w_tiri * train["FTHG"] + (1 - w_tiri) * conv * train["HST"]
    trasf = w_tiri * train["FTAG"] + (1 - w_tiri) * conv * train["AST"]
    return casa, trasf


def stima_forze(train, prior=0, xi=0.0, oggi=None, xi_casa=None, w_tiri=None):
    """Forze di attacco/difesa con pesi temporali exp(-xi * giorni) e shrinkage verso 1.

    Con prior=0 e xi=0 sono le medie semplici di gol fatti/subiti divise per la media gol.
    xi_casa: peso temporale delle medie gol in casa e in trasferta (mc, mt), cioè del vantaggio
    casa; None = stesso xi delle forze (il modello di sempre).
    w_tiri: forze da un mix di gol reali e gol attesi dai tiri in porta (vedi gol_con_tiri;
    servono le colonne HST e AST); 1 = soli gol, 0 = soli tiri, None = il modello di sempre.
    mc e mt restano dai gol reali.
    """
    if oggi is None:
        oggi = train["Date"].max()
    giorni = (oggi - train["Date"]).dt.days.to_numpy()
    w = np.exp(-xi * giorni)
    w_casa = w if xi_casa is None else np.exp(-xi_casa * giorni)
    if w_tiri is None:
        gol_c, gol_t = train["FTHG"], train["FTAG"]
    else:
        gol_c, gol_t = gol_con_tiri(train, w, w_tiri)
    casa = pd.DataFrame({"team": train["HomeTeam"], "gf": gol_c, "gs": gol_t, "w": w})
    trasf = pd.DataFrame({"team": train["AwayTeam"], "gf": gol_t, "gs": gol_c, "w": w})
    tutte = pd.concat([casa, trasf])
    tutte["wgf"] = tutte["w"] * tutte["gf"]
    tutte["wgs"] = tutte["w"] * tutte["gs"]
    media_gol = tutte["wgf"].sum() / tutte["w"].sum()
    g = tutte.groupby("team")[["w", "wgf", "wgs"]].sum()
    forze = pd.DataFrame({
        "att": (g["wgf"] + prior * media_gol) / (g["w"] + prior) / media_gol,
        "dif": (g["wgs"] + prior * media_gol) / (g["w"] + prior) / media_gol,
    })
    mc = (w_casa * train["FTHG"]).sum() / w_casa.sum()
    mt = (w_casa * train["FTAG"]).sum() / w_casa.sum()
    return forze, mc, mt


def intensita_partita(casa, trasf, forze, media_casa, media_trasf):
    """Gol attesi (lam in casa, mu in trasferta); squadre senza forze = neopromosse (1, 1)."""
    att_c, dif_c = forze.loc[casa] if casa in forze.index else NEOPROMOSSA
    att_t, dif_t = forze.loc[trasf] if trasf in forze.index else NEOPROMOSSA
    return media_casa * att_c * dif_t, media_trasf * att_t * dif_c


def rho_limitato(lam, mu, rho):
    """rho effettivo per partita (array) e maschera delle partite in cui è stato limitato.

    I fattori tau di Dixon-Coles restano >= 0 solo se max(-1/lam, -1/mu) <= rho <= min(1/(lam·mu), 1):
    fuori da quell'intervallo rho viene portato al bordo per quella partita."""
    lam, mu = np.asarray(lam, dtype=float), np.asarray(mu, dtype=float)
    r = np.clip(rho, np.maximum(-1 / lam, -1 / mu), np.minimum(1 / (lam * mu), 1.0))
    return r, r != rho


def correggi_matrice(matrice, lam, mu, rho=0.0, delta=0.0):
    """Corregge la matrice dei risultati (righe = gol in casa, colonne = gol in trasferta) e la
    rinormalizza (è troncata a max_gol). Funziona su una matrice o su una pila (..., n, n), con
    lam e mu della stessa forma iniziale (...).

    rho (Dixon-Coles): celle 0-0, 0-1, 1-0, 1-1 moltiplicate per tau = 1 − lam·mu·rho, 1 + lam·rho,
      1 + mu·rho, 1 − rho (rho < 0: più 0-0 e 1-1, meno 1-0 e 0-1); rho limitato per partita, vedi
      rho_limitato.
    delta (inflazione dei pareggi): diagonale moltiplicata per 1 + delta.
    Sono alternative: non si possono usare insieme. Restituisce (matrice, numero di partite con
    rho limitato)."""
    if rho and delta:
        raise ValueError("rho e delta sono alternativi: usane uno solo")
    m = np.array(matrice, dtype=float)
    limitate = 0
    if rho:
        r, lim = rho_limitato(lam, mu, rho)
        lam, mu = np.asarray(lam, dtype=float), np.asarray(mu, dtype=float)
        limitate = int(np.sum(lim))
        m[..., 0, 0] *= 1 - lam * mu * r
        m[..., 0, 1] *= 1 + lam * r
        m[..., 1, 0] *= 1 + mu * r
        m[..., 1, 1] *= 1 - r
    if delta:
        n = m.shape[-1]
        m[..., np.arange(n), np.arange(n)] *= 1 + delta
    m = m / m.sum(axis=(-2, -1), keepdims=True)
    return m, limitate


def matrici_risultati(lam, mu, rho=0.0, delta=0.0, max_gol=10):
    """Versione vettoriale: matrici (len(lam), max_gol+1, max_gol+1) per array di lam e mu, con
    correggi_matrice se rho o delta. Restituisce (matrici, partite con rho limitato)."""
    gol = np.arange(max_gol + 1)
    lam, mu = np.asarray(lam, dtype=float), np.asarray(mu, dtype=float)
    m = poisson.pmf(gol, lam[..., None])[..., :, None] * poisson.pmf(gol, mu[..., None])[..., None, :]
    if rho or delta:
        return correggi_matrice(m, lam, mu, rho, delta)
    return m, 0


def prob_1x2(matrici):
    """pH, pD, pA da una pila di matrici (..., n, n)."""
    n = matrici.shape[-1]
    i, j = np.indices((n, n))
    return ((matrici * (i > j)).sum(axis=(-2, -1)), (matrici * (i == j)).sum(axis=(-2, -1)),
            (matrici * (i < j)).sum(axis=(-2, -1)))


def prob_partita(casa, trasf, forze, media_casa, media_trasf, max_gol=10, rho=0.0, delta=0.0):
    """pH, pD, pA e matrice dei risultati. Con rho=0 e delta=0: Poisson indipendenti (il modello
    di sempre, matrice non rinormalizzata); altrimenti vedi correggi_matrice."""
    lam, mu = intensita_partita(casa, trasf, forze, media_casa, media_trasf)
    gol = np.arange(max_gol + 1)
    matrice = np.outer(poisson.pmf(gol, lam), poisson.pmf(gol, mu))
    if rho or delta:
        matrice, _ = correggi_matrice(matrice, lam, mu, rho, delta)
    p_casa = np.tril(matrice, -1).sum()
    p_pari = np.trace(matrice)
    p_trasf = np.triu(matrice, 1).sum()
    return p_casa, p_pari, p_trasf, matrice


def previsioni(df, prior, aggiorna=True, finestra=3, xi=0.0, xi_casa=None, rho=0.0, delta=0.0,
               con_intensita=False, w_tiri=None):
    """Probabilità 1X2 walk-forward: per ogni giorno si allena sulle `finestra` stagioni
    precedenti più (se aggiorna) le partite già giocate della stagione.

    xi_casa, w_tiri, rho, delta: vedi stima_forze e correggi_matrice (default = il modello di sempre).
    con_intensita: aggiunge le colonne lam e mu (gol attesi), per applicare rho/delta dopo."""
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
            forze, mc, mt = stima_forze(train, prior, xi, oggi=giorno, xi_casa=xi_casa, w_tiri=w_tiri)
            for row in partite.itertuples():
                p1, px, p2, _ = prob_partita(row.HomeTeam, row.AwayTeam, forze, mc, mt,
                                             rho=rho, delta=delta)
                riga = {"idx": row.Index, "pH": p1, "pD": px, "pA": p2}
                if con_intensita:
                    riga["lam"], riga["mu"] = intensita_partita(row.HomeTeam, row.AwayTeam, forze, mc, mt)
                righe.append(riga)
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


def colonne_quote(prefisso):
    """Colonne delle quote 1X2 di football-data per un prefisso: "Avg" -> AvgH, AvgD, AvgA;
    "AvgC" (chiusura) -> AvgCH, AvgCD, AvgCA; "B365", "B365C", "PS", "PSC" allo stesso modo."""
    return [f"{prefisso}{e}" for e in "HDA"]


def margine_quote(df, prefisso):
    """Margine del bookmaker per partita: somma di 1/quota su H, D, A meno 1 (NaN se manca una quota)."""
    return (1 / df[colonne_quote(prefisso)]).sum(axis=1, min_count=3) - 1


def prob_da_quote(df, prefisso, metodo="proporzionale"):
    """Probabilità 1X2 (colonne pH, pD, pA, stesso indice di df) dalle quote, tolto il margine.

    q_i = 1/quota_i (la loro somma supera 1 di quanto vale il margine).
    metodo "proporzionale": p_i = q_i / (q_H + q_D + q_A).
    metodo "potenza": p_i = q_i^k, con k tale che la somma sia 1 (bisezione per partita);
      toglie più margine agli sfavoriti, su cui i bookmaker ne caricano di più.
    Righe con una quota mancante: NaN.
    """
    q = 1 / df[colonne_quote(prefisso)].to_numpy(dtype=float)
    if metodo == "proporzionale":
        p = q / q.sum(axis=1, keepdims=True)
    elif metodo == "potenza":
        basso = np.full(len(q), 0.1)
        alto = np.full(len(q), 10.0)
        for _ in range(100):   # somma di q^k decrescente in k (q < 1): bisezione
            k = (basso + alto) / 2
            troppo = (q ** k[:, None]).sum(axis=1) > 1
            basso = np.where(troppo, k, basso)
            alto = np.where(troppo, alto, k)
        p = q ** ((basso + alto) / 2)[:, None]
        p = p / p.sum(axis=1, keepdims=True)   # toglie il residuo numerico (~1e-15)
    else:
        raise ValueError(f"metodo sconosciuto: {metodo}")
    return pd.DataFrame(p, index=df.index, columns=["pH", "pD", "pA"])


def numero_giornata(corrente, avvisa=True):
    """Giornata raggiunta: numero di partite giocate più frequente tra le squadre (moda).

    Con recuperi in sospeso o anticipi le squadre non hanno tutte lo stesso numero di
    partite: in quel caso (se avvisa) stampa un avviso con quelle diverse dalla moda. A parità di
    frequenza vince il numero più alto.
    """
    partite = pd.concat([corrente["HomeTeam"], corrente["AwayTeam"]]).value_counts()
    g = int(partite.mode().max())
    diverse = squadre_fuori_giornata(corrente, g)
    if diverse and avvisa:
        elenco = ", ".join(f"{s} {n}" for s, n in diverse.items())
        print(f"ATTENZIONE: giornata {g}, ma non tutte le squadre hanno giocato {g} partite: {elenco}")
    return g


def squadre_fuori_giornata(corrente, g):
    """{squadra: partite giocate} per le squadre che non hanno giocato esattamente g partite."""
    partite = pd.concat([corrente["HomeTeam"], corrente["AwayTeam"]]).value_counts()
    diverse = partite[partite != g].sort_index()
    return {s: int(n) for s, n in diverse.items()}


SUFFISSI_MODO = {"fisso": "", "bootstrap": "_boot", "bootstrap_xi": "_bootxi",
                 "bootstrap_xi_drift": "_bootxi_drift"}


def suffisso_modo(xi, modo):
    """Suffisso del file di previsione: "_pesi" se ci sono pesi temporali, più quello del modo."""
    return ("_pesi" if xi > 0 else "") + SUFFISSI_MODO[modo]


def leggi_parametri(file):
    """xi e prior da parametri.json (scritto da 03b_tuning_pesi). Se il file manca: xi=0,
    prior=5 (nessun peso temporale) con un avviso. Restituisce (parametri, messaggio)."""
    file = Path(file)
    if file.exists():
        par = json.loads(file.read_text(encoding="utf-8"))
        par = {**par, "xi": float(par["xi"])}
        return par, f"Parametri da {file}: xi={par['xi']}, prior={par['prior']}"
    par = {"xi": 0.0, "prior": 5}
    return par, f"ATTENZIONE: {file} non trovato, uso xi={par['xi']}, prior={par['prior']} (nessun peso temporale)"


def previsione_corrente(df, parametri, modo="bootstrap_xi", B=1000, N=20000, seed=42,
                        xi_range=(0.002, 0.003, 0.004), sigma=0.0, con_punti=False, avvisa=True,
                        w_tiri=None):
    """Previsione della classifica finale dell'ultima stagione nei dati, con tutte le sue
    partite giocate (training: 3 stagioni precedenti + partite giocate, vedi simula_classifica).

    Restituisce (tabella, g, avvisi): tabella come la salva salva_previsione, g = giornata
    (numero_giornata), avvisi = {squadra: partite} per le squadre con un numero di partite
    diverso da g. Con con_punti=True aggiunge la matrice dei punti finali (N x squadre).
    w_tiri: vedi stima_forze (None = il modello di sempre; altrimenti df deve avere HST e AST).
    """
    stagione = sorted(df["Season"].unique())[-1]
    corrente = df[df["Season"] == stagione]
    g = numero_giornata(corrente, avvisa)
    avvisi = squadre_fuori_giornata(corrente, g)
    tabella, _, punti = simula_classifica(df, stagione, len(corrente), modo, parametri["xi"],
                                          parametri["prior"], B=B, N=N, seed=seed,
                                          xi_range=xi_range, con_punti=True, sigma=sigma,
                                          w_tiri=w_tiri)
    if con_punti:
        return tabella, g, avvisi, punti
    return tabella, g, avvisi


def previsioni_salvate(cartella, g, suffisso, dal=None):
    """File già salvati per la giornata g con quel suffisso (qualunque data, o da `dal` in poi)."""
    esistenti = sorted(Path(cartella).glob(f"*_giornata{g:02d}{suffisso}.csv"))
    return [f for f in esistenti if dal is None or f.name[:10] >= str(dal)]


def salva_previsione(tabella, g, suffisso, cartella, oggi=None, dal=None):
    """Salva la tabella in cartella/<data>_giornataNN<suffisso>.csv, ma solo se la stessa giornata
    con lo stesso suffisso non è già salvata (con qualunque data): i file salvati sono lo storico
    e non vanno sovrascritti. Fine riga "\\n" su ogni sistema. Restituisce il percorso o None.

    dal (data, facoltativo): conta solo i file salvati da quella data in poi, per esempio dal
    1° luglio della stagione, così la giornata 14 di una stagione non blocca quella della
    successiva (i nomi dei file non contengono la stagione)."""
    cartella = Path(cartella)
    cartella.mkdir(parents=True, exist_ok=True)
    oggi = oggi or date.today()
    esistenti = previsioni_salvate(cartella, g, suffisso, dal)
    if esistenti:
        print(f"Giornata {g} già salvata, non salvo:", ", ".join(f.name for f in esistenti))
        return None
    file = cartella / f"{oggi}_giornata{g:02d}{suffisso}.csv"
    tabella.to_csv(file, index_label="squadra", lineterminator="\n")
    print("Salvata in", file)
    return file


def _intensita(forze, mc, mt, restanti):
    lam = np.array([mc * forze.at[c, "att"] * forze.at[t, "dif"] for c, t in restanti])
    mu = np.array([mt * forze.at[t, "att"] * forze.at[c, "dif"] for c, t in restanti])
    return lam, mu


def giornate_rimanenti(n_giocate):
    """Giornate ancora da giocare in un campionato a 20 squadre (10 partite per giornata)."""
    return 38 - n_giocate / 10


def fattori_drift(rng, sigma, R, N, n_squadre):
    """Fattori moltiplicativi (N x squadre) per attacco e difesa: forze che cambiano nel resto
    della stagione. Scarto costante d ~ Normale(0, tau²) con tau² = sigma² · R / 3 (varianza
    della media di una passeggiata casuale di R passi con incremento sigma² per giornata);
    il fattore è exp(d − tau²/2), che ha media 1 (i gol medi non cambiano)."""
    tau2 = sigma ** 2 * R / 3
    z = rng.standard_normal(size=(2, N, n_squadre))
    f = np.exp(np.sqrt(tau2) * z - tau2 / 2)
    return f[0], f[1]


def estrai_risultati(rng, lam, mu, k, rho=0.0, delta=0.0, max_gol=10):
    """k risultati per partita estratti dalla matrice corretta (rho o delta): i gol non sono
    più indipendenti, quindi si estrae una cella della matrice (distribuzione categorica sulle
    (max_gol+1)² celle, rinormalizzata). lam, mu: (partite,) oppure (k, partite).
    Restituisce gol in casa e in trasferta, matrici k x partite."""
    n = max_gol + 1
    m, _ = matrici_risultati(lam, mu, rho, delta, max_gol)            # (..., n, n)
    cdf = np.cumsum(m.reshape(*m.shape[:-2], n * n), axis=-1)       # (..., n²)
    u = rng.random((k, np.shape(lam)[-1]))
    cella = np.minimum((u[..., None] > cdf).sum(axis=-1), n * n - 1)  # residuo numerico sull'ultima cella
    return cella // n, cella % n


def simula_classifica(df, stagione, n_giocate, modo, xi, prior, B=200, N=10000, seed=42,
                      xi_range=(0.002, 0.003, 0.004), con_punti=False, sigma=0.0,
                      xi_casa=None, rho=0.0, delta=0.0, w_tiri=None):
    """Monte Carlo della classifica finale di `stagione` dopo le prime `n_giocate` partite.

    Training: 3 stagioni precedenti + le prime n_giocate partite di `stagione` (ordine per data).
    modo: "fisso" (forze stimate una volta), "bootstrap" (B ricampionamenti delle partite di
    training), "bootstrap_xi" (come bootstrap, con xi estratto a caso da xi_range) o
    "bootstrap_xi_drift" (come bootstrap_xi, più uno scarto casuale di attacco e difesa per
    squadra e per simulazione, vedi fattori_drift; sigma = deviazione standard per giornata).
    Gli scarti vengono da un generatore separato (seed, 1): il flusso principale (bootstrap, xi,
    gol) non cambia, e con sigma=0 il risultato è identico a bootstrap_xi.
    Spareggi: punti, poi differenza reti, poi sorteggio.
    xi_casa: peso temporale di mc e mt (vantaggio casa), fisso anche in bootstrap_xi (dove xi
    delle forze è estratto a caso); None = come xi (in bootstrap_xi segue xi estratto).
    rho / delta: risultati estratti dalla matrice corretta (estrai_risultati) invece che da due
    Poisson indipendenti. Con xi_casa=None, rho=0, delta=0 il codice e i numeri casuali sono
    quelli di sempre.
    w_tiri: forze anche dai tiri in porta (vedi stima_forze; df deve avere HST e AST); il
    ricampionamento bootstrap porta con sé i tiri delle partite estratte.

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
    if len(squadre) != 20:
        raise ValueError(f"{stagione}: {len(squadre)} squadre nei dati invece di 20")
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

    corretto = bool(rho or delta)
    rng = np.random.default_rng(seed)
    if modo == "fisso":
        forze, mc, mt = stima_forze(train, prior, xi, xi_casa=xi_casa, w_tiri=w_tiri)
        lam, mu = _intensita(forze_complete(forze), mc, mt, restanti)
        if corretto:
            gc, gt = estrai_risultati(rng, lam, mu, N, rho, delta)
        else:
            gc = rng.poisson(lam, size=(N, len(restanti)))
            gt = rng.poisson(mu, size=(N, len(restanti)))
    elif modo in ("bootstrap", "bootstrap_xi", "bootstrap_xi_drift"):
        assert N % B == 0, "N deve essere multiplo di B"
        drift = modo == "bootstrap_xi_drift" and sigma > 0   # con sigma=0 nessuno scarto: = bootstrap_xi
        if drift:
            f_att, f_dif = fattori_drift(np.random.default_rng([seed, 1]), sigma,
                                         giornate_rimanenti(n_giocate), N, len(squadre))
            ic = np.array([idx[c] for c, _ in restanti])
            it = np.array([idx[t] for _, t in restanti])
        oggi = train["Date"].max()
        k = N // B
        blocchi_c, blocchi_t = [], []
        for b in range(B):
            campione = train.iloc[rng.choice(len(train), size=len(train), replace=True)]
            xi_b = rng.choice(xi_range) if modo != "bootstrap" else xi
            forze_b, mc_b, mt_b = stima_forze(campione, prior, xi_b, oggi=oggi, xi_casa=xi_casa, w_tiri=w_tiri)
            lam_b, mu_b = _intensita(forze_complete(forze_b), mc_b, mt_b, restanti)
            if drift:   # matrici k x partite: lam[n, j] = lam_b[j] · att'(casa) · dif'(trasferta)
                fa, fd = f_att[b * k:(b + 1) * k], f_dif[b * k:(b + 1) * k]
                lam_b = lam_b * fa[:, ic] * fd[:, it]
                mu_b = mu_b * fa[:, it] * fd[:, ic]
            if corretto:
                c_b, t_b = estrai_risultati(rng, lam_b, mu_b, k, rho, delta)
                blocchi_c.append(c_b)
                blocchi_t.append(t_b)
            else:
                blocchi_c.append(rng.poisson(lam_b, size=(k, len(restanti))))
                blocchi_t.append(rng.poisson(mu_b, size=(k, len(restanti))))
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
