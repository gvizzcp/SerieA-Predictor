# Serie A Predictor

Previsione della classifica finale della Serie A in corso.
Un modello di Poisson stima la forza di attacco e di difesa di ogni squadra dalle partite giocate, pesando di più quelle recenti.
Una simulazione Monte Carlo gioca 20.000 volte il resto della stagione e conta quante volte ogni squadra vince lo scudetto, arriva tra le prime 4 o retrocede.

## Installazione

Serve Python 3.14.

```
python -m venv .venv
.venv\Scripts\activate          # Windows (su Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

Le versioni in `requirements.txt` sono fissate: con altre versioni i numeri potrebbero cambiare di poco.

Per il notebook `05_modelli.ipynb` (regressione logistica e XGBoost) servono anche scikit-learn e xgboost:

```
pip install -r requirements-ml.txt
```

Il file include `requirements.txt`; il workflow del bot installa solo quest'ultimo, che resta leggero.
Le stesse versioni servono a `src/verifica_avanti.py`, perché il modello congelato dia sempre gli stessi numeri.

### Verifica in avanti della miscela XGBoost + Poisson

```
python src/verifica_avanti.py
```

Si lancia a mano, quando si vuole (il bot non lo fa).
Per ogni partita giocata dopo l'08/12/2026 calcola le probabilità 1X2 del Poisson, del modello XGBoost congelato e della miscela 0,45 · XGBoost + 0,55 · Poisson, usando solo informazioni precedenti alla partita.
Le salva in `data/verifica_avanti/probabilita.csv` e stampa il confronto cumulato (con IC 95%) e per blocchi di giornate.
I criteri di valutazione sono in `data/verifica_avanti/congelamento.json`; la valutazione principale è a fine stagione 2026/27.

## Routine dopo ogni giornata

```
python src/aggiorna.py
```

Scarica i risultati della stagione corrente da football-data.co.uk, calcola la previsione e la salva in `data/previsioni/<data>_giornataNN_pesi_bootxi.csv`.
Si può lanciare da qualunque cartella.

Stampa la giornata, le prime 5 per probabilità di scudetto e le prime 3 per retrocessione.
L'ultima riga (copiata anche in `tmp/ultimo_aggiornamento.txt`) è l'esito:

| Esito | Significato | Exit code |
|---|---|---|
| `SALVATO <file>` | nuova previsione salvata | 0 |
| `NIENTE DI NUOVO` | la giornata è già salvata (oppure, d'estate, la nuova stagione non è ancora su football-data) | 0 |
| `IN CORSO` | più di 2 squadre hanno un numero di partite diverso dalla giornata: probabilmente la giornata non è finita, non salva | 0 |
| `ERRORE ...` | download fallito o altro errore: non salva niente | 1 |

**Quando usare `--forza`**: se una giornata resta incompleta a lungo (per esempio più partite rinviate a data da destinarsi) e vuoi comunque la previsione.
Una giornata già salvata non viene mai sovrascritta, neanche con `--forza`.

Altre opzioni:
- `--modo fisso|bootstrap|bootstrap_xi` sceglie il tipo di simulazione (default `bootstrap_xi`); ogni modo salva con un suffisso diverso.
- `--tutte` riscarica tutte le stagioni dalla 2016/17.

Il solo download si fa con `python src/download.py` (con `--tutte` per tutte le stagioni).

### Aggiornamento automatico (GitHub Actions)

Il workflow `.github/workflows/aggiorna.yml` lancia `src/aggiorna.py` ogni giorno alle 06:13 UTC; si può anche lanciare a mano da Actions → "Aggiorna previsione" → Run workflow.
Se c'è una nuova previsione fa un commit "Previsione giornata NN"; se sono cambiati solo i dati scaricati, un commit "Dati aggiornati".
Il workflow fallisce (e GitHub manda un'email) solo se `aggiorna.py` esce con errore.

## Cosa c'è nel progetto

### `src/`
| File | Contenuto |
|---|---|
| `aggiorna.py` | la routine: download → previsione → controllo completezza → salvataggio |
| `download.py` | download dei CSV da football-data.co.uk in `data/raw` |
| `modello.py` | modello di Poisson: caricamento dati, stima delle forze, previsioni partita per partita, simulazione della classifica, salvataggio della previsione |
| `elo.py` | rating Elo (usato da 02 e 04) |
| `ml.py` | feature per il machine learning (quelle di 04, tiri in porta, probabilità Poisson) e modelli per 05 e per la verifica in avanti (serve `requirements-ml.txt`) |
| `verifica_avanti.py` | verifica in avanti (preregistrata) della miscela XGBoost F2 + Poisson sulle partite dopo l'08/12/2026: `congela` (già fatto, una volta sola), `calcola` (default), `controlla` |

### `notebooks/`
| Notebook | Ruolo |
|---|---|
| `02_elo.ipynb` | modello Elo: scelta di K e del vantaggio casa, accuratezza sul test, classifica Elo attuale |
| `03_poisson.ipynb` | la previsione della classifica in forma di notebook, con le stesse funzioni di `aggiorna.py`; `CONFRONTO = True` confronta i modi di simulazione |
| `03a_spiegazioni.ipynb` | materiale didattico: Poisson contro frequenze reali, esempio di una partita, shrinkage |
| `03b_tuning_pesi.ipynb` | scelta di `xi` (pesi temporali) e `prior`; scrive `data/processed/parametri.json` |
| `03c_backtest_classifica.ipynb` | backtest della calibrazione delle probabilità di classifica sulle stagioni passate (cache in `data/processed`) |
| `03d_backtest_drift.ipynb` | prova delle forze che cambiano durante la stagione (modo `bootstrap_xi_drift`, non adottato) |
| `03e_confronto_quote.ipynb` | confronto delle probabilità 1X2 del modello con quelle delle quote dei bookmaker (solo analisi) |
| `03f_pareggi_casa.ipynb` | correzioni per pareggi (Dixon-Coles, inflazione) e vantaggio casa (xi_casa): griglia, ablazione e backtest della classifica |
| `03g_tiri_in_porta.ipynb` | forze di attacco e difesa stimate anche dai tiri in porta (w_tiri): controlli, griglia, test e backtest della classifica |
| `04_feature.ipynb` | feature per partita (Elo, forma recente, riposo) in `data/processed/feature.csv` |
| `05_modelli.ipynb` | regressione logistica e XGBoost a confronto con il Poisson (solo analisi; serve `feature.csv` da 04 e `requirements-ml.txt`) |

### `data/`
| Cartella | Contenuto |
|---|---|
| `data/raw/` | CSV originali di football-data.co.uk, uno per stagione; si aggiornano solo con `download.py` |
| `data/processed/` | `parametri.json` (da 03b), cache dei backtest e delle analisi (03c, 03d, 03f, 03g, 05), `feature.csv` (da 04, fuori da Git) |
| `data/previsioni/` | una previsione per giornata: **è lo storico, non va modificato né sovrascritto** |
| `data/verifica_avanti/` | candidata congelata (`modello_xgb_f2.json`, `congelamento.json` con scelte e criteri: **non modificare**) e `probabilita.csv`, riscritto da `python src/verifica_avanti.py` |
| `tmp/` | file temporanei e di prova, ignorati da Git |

**Da non toccare a mano**: `data/previsioni` (le previsioni passate servono a vedere come sono cambiate nel tempo) e `data/raw` (si rigenera con `download.py`).
Rieseguire `03b_tuning_pesi.ipynb` riscrive `parametri.json` e cambia le previsioni successive.
