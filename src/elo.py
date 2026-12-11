"""Rating Elo delle squadre di Serie A (usato da notebooks/02_elo.ipynb e 04_feature.ipynb).

Modulo separato da modello.py: l'Elo è un modello a sé, indipendente dal Poisson.
"""
import pandas as pd


def calcola_elo(df, K=20, HOME_ADV=25):
    """Elo partita per partita, nell'ordine di df (carica_dati: ordinato per data).

    Ogni squadra parte da 1500; HOME_ADV punti di vantaggio a chi gioca in casa; dopo ogni
    partita i rating si spostano di K * (risultato - atteso), con vittoria 1, pareggio 0,5.

    Restituisce (partite, rating):
      partite: DataFrame con lo stesso indice di df e colonne elo_home, elo_away (rating
               prima della partita) ed exp_home (risultato atteso per la squadra di casa);
      rating:  Series con il rating finale di ogni squadra, dal più alto.
    """
    ratings = {}
    elo_h, elo_a, attesi = [], [], []
    for row in df.itertuples():
        rh = ratings.get(row.HomeTeam, 1500)
        ra = ratings.get(row.AwayTeam, 1500)
        exp_home = 1 / (1 + 10 ** ((ra - (rh + HOME_ADV)) / 400))
        elo_h.append(rh)
        elo_a.append(ra)
        attesi.append(exp_home)
        score = {"H": 1, "D": 0.5, "A": 0}[row.FTR]
        ratings[row.HomeTeam] = rh + K * (score - exp_home)
        ratings[row.AwayTeam] = ra - K * (score - exp_home)
    partite = pd.DataFrame({"elo_home": elo_h, "elo_away": elo_a, "exp_home": attesi}, index=df.index)
    rating = pd.Series(ratings, name="elo").sort_values(ascending=False)
    return partite, rating
