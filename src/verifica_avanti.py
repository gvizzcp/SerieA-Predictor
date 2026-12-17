"""Verifica in avanti (preregistrata) della miscela XGBoost F2 + Poisson (passo 13b).

Nel 05 (notebooks/05_modelli.ipynb) la miscela p = 0,45 · p_XGBoost_F2 + 0,55 · p_Poisson ha
migliorato il Poisson sul test (fino all'08/12/2026), ma è stata scelta tra sei varianti dopo aver
fissato i criteri: è un indizio, non una prova. Qui la si misura sulle partite giocate dopo
l'08/12/2026, che nessuna scelta ha visto. La candidata è congelata una volta sola (modello XGBoost
salvato e congelamento.json con tutte le scelte e i criteri); poi si calcolano solo le probabilità.

Comandi:
  python src/verifica_avanti.py congela     allena la candidata sulle partite fino all'08/12/2026 e la
                                            salva in data/verifica_avanti/ (si rifiuta di sovrascrivere)
  python src/verifica_avanti.py [calcola]   probabilità di Poisson, XGBoost F2, miscela e mercato per
                                            ogni partita dopo l'08/12/2026 e confronto cumulato
  python src/verifica_avanti.py controlla   controllo di riproduzione del 05 (in memoria, non salva
                                            niente; usa solo partite fino all'08/12/2026)

Solo analisi: il modello di produzione (aggiorna.py, parametri.json, workflow) non cambia.
Serve requirements-ml.txt (versioni fissate: il modello salvato deve dare sempre gli stessi numeri).
"""
import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb

import ml
from ml import P
from modello import carica_dati, colonne_quote, prob_da_quote, previsioni

RADICE = Path(__file__).resolve().parent.parent
RAW = RADICE / "data" / "raw"
CARTELLA = RADICE / "data" / "verifica_avanti"
MODELLO = CARTELLA / "modello_xgb_f2.json"
CONGELAMENTO = CARTELLA / "congelamento.json"
PROBABILITA = CARTELLA / "probabilita.csv"
CACHE_05 = RADICE / "data" / "processed"   # modelli_ml_*.csv del 05, solo per il controllo

# --- la candidata: valori fissati qui (e copiati in congelamento.json), non letti da parametri.json ---
LIMITE = "2026-12-08"        # training fino a questa data compresa; si valutano le partite dopo
STAGIONE = "2627"            # stagione della valutazione principale
PRIMA = "1718"               # prima stagione di training (il 2016/17 scalda Elo e medie mobili)
IPER = {"max_depth": 2, "learning_rate": 0.02, "min_child_weight": 20, "n_alberi": 231}   # scelti nel 05
W = 0.45                     # peso di XGBoost nella miscela (scelto sul tuning nel 05)
XI, PRIOR, FINESTRA = 0.003, 2, 3   # Poisson di produzione walk-forward
FEATURE = ml.FEATURE_04 + ml.FEATURE_TIRI   # F2: 17 di 04_feature + 8 dei tiri in porta
EFFETTO_05 = -0.0049         # miscela − Poisson sul test del 05
BLOCCHI = [(15, 15), (16, 23), (24, 31), (32, 38)]

CRITERI = {
    "valutazione_principale": "A fine stagione 2026/27 (circa 230 partite dopo l'08/12/2026), con la "
                              "differenza di log-loss appaiata miscela − Poisson, partita per partita "
                              "(IC 95% = media ± 1,96 · deviazione standard / √n).",
    "CONFERMATA": "la media è sotto zero e l'IC 95% è tutto sotto zero.",
    "COERENTE MA NON CONCLUSIVA": "la media è sotto zero ma l'IC contiene lo zero: la verifica continua nel "
                                  "2027/28 con la regola di riallenamento, e si valuta sul totale delle partite "
                                  "in avanti.",
    "SCARTATA": "la media è zero o sopra.",
    "risultati_intermedi": "Si possono guardare, ma non si cambia niente e non ci si ferma in anticipo.",
}
REGOLA_2728 = ("Da applicare solo se la verifica continua: a inizio stagione 2027/28 si riallena XGBoost con gli "
               "stessi iperparametri (stesse feature, seed 42, 231 alberi) su tutte le partite dal 2017/18 fino al "
               "30/06/2027, stesso w = 0,45 e stesso Poisson; nessun nuovo tuning.")


def md5(file):
    return hashlib.md5(Path(file).read_bytes()).hexdigest()


def carica():
    return carica_dati(RAW, colonne_extra=["HST", "AST"] + colonne_quote("Avg"))


def matrice(df):
    """Feature F2 per tutte le partite di df (ognuna calcolata solo con le partite precedenti)."""
    return ml.feature_04(df).join(ml.feature_tiri(df))[FEATURE]


def allena(df, limite):
    """XGBoost F2 su tutte le partite dal 2017/18 fino a limite compreso; le feature si calcolano
    solo con le partite fino a limite. Restituisce (modello, X, y) del training."""
    d = df[df["Date"] <= limite]
    tr = d["Season"] >= PRIMA
    X, y = matrice(d)[tr], ml.etichette(d.loc[tr, "FTR"])
    return ml.xgboost(**IPER).fit(X, y, verbose=False), X, y


def prob_poisson(df, righe):
    """Poisson di produzione walk-forward (previsioni, finestra 3) per le partite righe (indice di
    df): per ogni giorno allena sulle 3 stagioni prima e sulle partite già giocate. Normalizzate."""
    stagioni = sorted(df["Season"].unique())
    prima = stagioni.index(min(df.loc[righe, "Season"])) - FINESTRA
    r = previsioni(df[df["Season"].isin(stagioni[prima:])], PRIOR, xi=XI, finestra=FINESTRA).loc[righe, P]
    return r.div(r.sum(axis=1), axis=0)


def giornata_contabile(df):
    """Giornata per partita: 1 + (posizione nella stagione in ordine di data e squadra di casa) // 10.
    Con i recuperi è approssimata, ma i blocchi hanno sempre le stesse dimensioni."""
    ordine = df.sort_values(["Date", "HomeTeam"])
    return (ordine.groupby("Season").cumcount() // 10 + 1).reindex(df.index)


def tabella(df, righe, modello):
    """Una riga per partita (righe, indice di df): probabilità di Poisson, XGBoost F2, miscela e
    media del mercato (Avg, metodo proporzionale; solo riferimento) ed esito."""
    px = pd.DataFrame(modello.predict_proba(matrice(df).loc[righe]), index=righe, columns=P)
    pp = prob_poisson(df, righe)
    mix = W * px + (1 - W) * pp
    mix = mix.div(mix.sum(axis=1), axis=0)
    avg = prob_da_quote(df.loc[righe], "Avg")
    t = df.loc[righe, ["Date", "Season", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"]].copy()
    t.insert(2, "giornata", giornata_contabile(df).loc[righe])
    for nome, p in [("pois", pp), ("xgb", px), ("mix", mix), ("mercato", avg)]:
        for c in P:
            t[f"{nome}_{c}"] = p[c]
    return t.sort_values(["Date", "HomeTeam"])


def log_loss(t, nome):
    y = ml.etichette(t["FTR"])
    return pd.Series(-np.log(t[[f"{nome}_{c}" for c in P]].to_numpy()[np.arange(len(t)), y]), index=t.index)


def riassunto(d):
    """Media della differenza appaiata e IC 95% (media ± 1,96 · errore standard)."""
    n = len(d)
    se = d.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    return {"partite": n, "differenza": d.mean(), "IC basso": d.mean() - 1.96 * se, "IC alto": d.mean() + 1.96 * se}


def esito_criteri(r):
    if not r["differenza"] < 0:
        return "SCARTATA"
    return "CONFERMATA" if r["IC alto"] < 0 else "COERENTE MA NON CONCLUSIVA"


def riepilogo(t):
    ll = {n: log_loss(t, n) for n in ("pois", "xgb", "mix", "mercato")}
    con_quote = ll["mercato"].notna()
    r = riassunto(ll["mix"] - ll["pois"])
    print(f"Partite dopo l'{pd.Timestamp(LIMITE):%d/%m/%Y}: {len(t)} "
          f"(dal {t['Date'].min():%d/%m/%Y} al {t['Date'].max():%d/%m/%Y}, giornate {t['giornata'].min()}–{t['giornata'].max()})")
    print(f"  log-loss Poisson {ll['pois'].mean():.4f} | XGBoost F2 {ll['xgb'].mean():.4f} | miscela {ll['mix'].mean():.4f}"
          f" | mercato {ll['mercato'][con_quote].mean():.4f} ({int(con_quote.sum())} partite con quote; Poisson sulle stesse "
          f"{ll['pois'][con_quote].mean():.4f})")
    print(f"  miscela − Poisson: {r['differenza']:+.4f}, IC 95% {r['IC basso']:+.4f} … {r['IC alto']:+.4f}")
    print("Per blocchi di giornate (giornata contabile: 10 partite per giornata in ordine di data)")
    for a, b in BLOCCHI:
        d = (ll["mix"] - ll["pois"])[t["giornata"].between(a, b)]
        if len(d) == 0:
            print(f"  {a}–{b}: nessuna partita ancora")
            continue
        rb = riassunto(d)
        print(f"  {a}–{b}: {rb['partite']} partite, Poisson {ll['pois'][d.index].mean():.4f}, miscela {ll['mix'][d.index].mean():.4f}, "
              f"miscela − Poisson {rb['differenza']:+.4f}, IC 95% {rb['IC basso']:+.4f} … {rb['IC alto']:+.4f}")
    print(f"Classificazione con i criteri (provvisoria: vale solo a fine stagione, su circa 230 partite): {esito_criteri(r)}")
    return r


def potenza_attesa():
    """Larghezza attesa dell'IC dalla deviazione standard delle differenze per partita
    miscela − Poisson sul test del 05 (cache in data/processed, partite fino all'08/12/2026)."""
    prev = pd.read_csv(CACHE_05 / "modelli_ml_previsioni.csv")
    pois = pd.read_csv(CACHE_05 / "modelli_ml_poisson.csv", index_col=0)
    df = carica()
    df = df[df["Date"] <= LIMITE]
    x = prev[(prev["modello"] == "xgboost") & (prev["set"] == "F2") & (prev["schema"] == "inizio stagione")].set_index("i")[P]
    pp = pois.loc[x.index, ["pois_pH", "pois_pD", "pois_pA"]].set_axis(P, axis=1)
    t = df.loc[x.index, ["FTR"]].copy()
    for nome, p in [("pois", pp), ("mix", W * x + (1 - W) * pp)]:
        for c in P:
            t[f"{nome}_{c}"] = p[c]
    d = log_loss(t, "mix") - log_loss(t, "pois")
    sd = d.std(ddof=1)
    return {"partite_test_05": len(d), "differenza_media_test_05": round(d.mean(), 6), "sd_differenze": round(sd, 6),
            "semiampiezza_IC_230_partite": round(1.96 * sd / np.sqrt(230), 6),
            "partite_per_IC_sotto_zero_se_effetto_-0.0049": int(np.ceil((1.96 * sd / -EFFETTO_05) ** 2)),
            "partite_per_IC_sotto_zero_con_probabilita_80%": int(np.ceil(((1.96 + 0.8416) * sd / -EFFETTO_05) ** 2)),
            "probabilita_IC_sotto_zero_con_230_partite_se_effetto_-0.0049":
                round(float(_normale(-EFFETTO_05 / (sd / np.sqrt(230)) - 1.96)), 3)}


def _normale(z):
    from math import erf, sqrt
    return 0.5 * (1 + erf(z / sqrt(2)))


def stampa_potenza(pt):
    print(f"Potenza (dal test del 05: {pt['partite_test_05']} partite, differenza media {pt['differenza_media_test_05']:+.4f}, "
          f"deviazione standard per partita {pt['sd_differenze']:.4f})")
    print(f"  con 230 partite l'IC 95% è largo ± {pt['semiampiezza_IC_230_partite']:.4f}")
    print(f"  perché un effetto di −0,0049 abbia l'IC tutto sotto zero servono circa "
          f"{pt['partite_per_IC_sotto_zero_se_effetto_-0.0049']} partite (così ci si riesce una volta su due; "
          f"{pt['partite_per_IC_sotto_zero_con_probabilita_80%']} per riuscirci 8 volte su 10)")
    print(f"  con 230 partite, se l'effetto vero è −0,0049, l'IC è tutto sotto zero con probabilità "
          f"{pt['probabilita_IC_sotto_zero_con_230_partite_se_effetto_-0.0049']:.0%}")


def congela():
    if CONGELAMENTO.exists() or MODELLO.exists():
        sys.exit(f"Esiste già un congelamento in {CARTELLA}: non lo sovrascrivo.")
    df = carica()
    df = df[df["Date"] <= LIMITE]   # niente partite dopo la data limite
    modello, X, y = allena(df, LIMITE)
    CARTELLA.mkdir(parents=True, exist_ok=True)
    modello.save_model(MODELLO)
    ricaricato = xgb.XGBClassifier()
    ricaricato.load_model(MODELLO)
    assert np.array_equal(modello.predict_proba(X), ricaricato.predict_proba(X)), "il modello ricaricato dà probabilità diverse"
    pt = potenza_attesa()
    info = {
        "descrizione": "Verifica in avanti della miscela p = 0,45 · p_XGBoost_F2 + 0,55 · p_Poisson (passo 13b). "
                       "Congelata prima di calcolare qualunque probabilità sulle partite dopo la data limite.",
        "congelato_il": datetime.now().astimezone().isoformat(timespec="seconds"),
        "data_limite_training": LIMITE,
        "valutazione_su": f"partite con data > {LIMITE}; valutazione principale sulle partite del 2026/27",
        "data_valutazione": "fine della stagione 2026/27: quando tutte le 380 partite del 2026/27 sono nei dati (prevista fine maggio 2027)",
        "training": {"dalla_stagione": PRIMA, "partite": len(y), "prima_partita": f"{X.index.map(df['Date']).min():%Y-%m-%d}",
                     "ultima_partita": f"{X.index.map(df['Date']).max():%Y-%m-%d}",
                     "esiti_H_D_A": [int((y == k).sum()) for k in range(3)]},
        "modello": {"tipo": "XGBoost multi:softprob (src/ml.py, funzione xgboost)", "file": MODELLO.name, "md5": md5(MODELLO),
                    "max_depth": IPER["max_depth"], "learning_rate": IPER["learning_rate"],
                    "min_child_weight": IPER["min_child_weight"], "alberi": IPER["n_alberi"], "early_stopping": None,
                    "subsample": 0.8, "colsample_bytree": 0.8, "tree_method": "hist", "seed": ml.SEED, "n_jobs": 1},
        "feature": FEATURE,
        "feature_note": "F2: le 17 di 04_feature (ml.feature_04) + le 8 dei tiri in porta (ml.feature_tiri), "
                        "calcolate per ogni partita solo con le partite precedenti; si aggiornano normalmente.",
        "miscela": {"w_xgboost": W, "formula": "p = w · p_XGBoost + (1 − w) · p_Poisson, poi normalizzata"},
        "poisson": {"funzione": "modello.previsioni (walk-forward, aggiornato partita per partita)", "xi": XI,
                    "prior": PRIOR, "finestra": FINESTRA, "nota": "valori fissati qui, non letti da parametri.json"},
        "mercato": "media Avg, margine tolto in modo proporzionale: solo riferimento",
        "criteri": CRITERI,
        "regola_2027_28": REGOLA_2728,
        "potenza_attesa": pt,
        "versioni": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                     "scikit-learn": sklearn.__version__, "xgboost": xgb.__version__},
    }
    CONGELAMENTO.write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"Candidata congelata in {CARTELLA}: {len(y)} partite di training ({info['training']['prima_partita']} – "
          f"{info['training']['ultima_partita']}), md5 del modello {info['modello']['md5']}")
    stampa_potenza(pt)


def calcola():
    if not CONGELAMENTO.exists():
        sys.exit("Manca il congelamento: prima 'python src/verifica_avanti.py congela'.")
    info = json.loads(CONGELAMENTO.read_text(encoding="utf-8"))
    if md5(MODELLO) != info["modello"]["md5"]:
        sys.exit(f"md5 di {MODELLO.name} diverso da quello del congelamento: il modello è stato modificato.")
    assert info["feature"] == FEATURE and info["miscela"]["w_xgboost"] == W and info["data_limite_training"] == LIMITE
    assert (info["poisson"]["xi"], info["poisson"]["prior"], info["poisson"]["finestra"]) == (XI, PRIOR, FINESTRA)
    if info["versioni"]["xgboost"] != xgb.__version__:
        print(f"ATTENZIONE: xgboost {xgb.__version__}, il congelamento usa {info['versioni']['xgboost']} (requirements-ml.txt)")
    modello = xgb.XGBClassifier()
    modello.load_model(MODELLO)
    assert list(modello.get_booster().feature_names) == FEATURE

    df = carica()
    dopo = df["Date"] > LIMITE
    oltre = df[dopo & (df["Season"] > STAGIONE)]
    if len(oltre):
        print(f"{len(oltre)} partite dopo il 2026/27 escluse: serve la regola 2027/28 (nuovo congelamento), non ancora applicata.")
    righe = df.index[dopo & (df["Season"] == STAGIONE)]
    if len(righe) == 0:
        print(f"Nessuna partita dopo l'{pd.Timestamp(LIMITE):%d/%m}.")
        return
    t = tabella(df, righe, modello)
    t.to_csv(PROBABILITA, index=False, lineterminator="\n", float_format="%.6f", date_format="%Y-%m-%d")
    print(f"Salvato {PROBABILITA.relative_to(RADICE).as_posix()} ({len(t)} partite)")
    riepilogo(t)
    stampa_potenza(info["potenza_attesa"])


def controlla():
    """La pipeline riproduce il 05: allenata con data limite 2026-07-01, per le partite del 2026/27
    fino all'08/12 deve dare le probabilità di XGBoost F2 (schema "inizio stagione") e del Poisson
    salvate nelle cache del 05, quindi la stessa miscela. Tutto in memoria; solo partite fino all'08/12."""
    df = carica()
    df = df[df["Date"] <= LIMITE]
    griglia = pd.read_csv(CACHE_05 / "modelli_ml_griglia.csv")
    g = griglia[(griglia["modello"] == "xgboost") & (griglia["set"] == "F2")].groupby("iper").agg(ll=("ll", "mean"), alberi=("alberi", "mean"))
    scelta = g["ll"].idxmin()
    iper_05 = {**json.loads(scelta), "n_alberi": int(round(g.loc[scelta, "alberi"]))}
    print(f"Iperparametri scelti nel 05 per XGBoost F2: {iper_05} -> uguali a quelli congelati: {iper_05 == IPER}")

    modello, X, _ = allena(df, "2026-07-01")
    righe = df.index[df["Season"] == STAGIONE]
    t = tabella(df, righe, modello).loc[righe]
    prev = pd.read_csv(CACHE_05 / "modelli_ml_previsioni.csv")
    x05 = prev[(prev["modello"] == "xgboost") & (prev["set"] == "F2") & (prev["schema"] == "inizio stagione")].set_index("i").loc[righe, P]
    p05 = pd.read_csv(CACHE_05 / "modelli_ml_poisson.csv", index_col=0).loc[righe, ["pois_pH", "pois_pD", "pois_pA"]].set_axis(P, axis=1)
    m05 = W * x05 + (1 - W) * p05
    print(f"Partite del 2026/27 fino all'08/12: {len(righe)}; training {len(X)} partite (fino al {X.index.map(df['Date']).max():%d/%m/%Y})")
    diff = {}
    for nome, rif in [("xgb", x05), ("pois", p05), ("mix", m05)]:
        diff[nome] = np.abs(t[[f"{nome}_{c}" for c in P]].to_numpy() - rif.to_numpy()).max()
        print(f"  {nome}: differenza massima dalle cache del 05 {diff[nome]:.2e}")
    ll05 = {n: log_loss(t.assign(**{f"{n}_{c}": r[c] for c in P}), n).mean() for n, r in [("xgb", x05), ("mix", m05), ("pois", p05)]}
    print("  log-loss 2026/27 fino all'08/12, pipeline (05): " + ", ".join(
        f"{n} {log_loss(t, n).mean():.6f} ({ll05[n]:.6f})" for n in ("pois", "xgb", "mix")))
    ok = iper_05 == IPER and max(diff.values()) < 1e-6   # arrotondamenti: XGBoost lavora in float32
    print("Controllo di riproduzione del 05:", "OK" if ok else "FALLITO")
    stampa_potenza(potenza_attesa())
    return ok


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")   # la console di Windows non ha "−", "…"
    sys.stderr.reconfigure(encoding="utf-8")
    a = argparse.ArgumentParser(description="Verifica in avanti della miscela XGBoost F2 + Poisson (passo 13b)")
    a.add_argument("comando", nargs="?", default="calcola", choices=["congela", "calcola", "controlla"])
    comando = a.parse_args().comando
    if comando == "controlla":
        sys.exit(0 if controlla() else 1)
    {"congela": congela, "calcola": calcola}[comando]()
