# Regole del progetto

## File da non modificare mai
- Tutto `data/previsioni/` (è lo storico delle previsioni).
- `data/verifica_avanti/modello_xgb_f2.json` e `data/verifica_avanti/congelamento.json` (candidata congelata).
- `data/raw/` si aggiorna solo con `src/download.py` o `src/aggiorna.py`, mai a mano.

## Previsione identica byte per byte
- Ogni modifica al codice deve lasciare identica byte per byte la previsione dell'ultima giornata salvata.
- L'md5 si misura sul contenuto con fine riga LF: la copia su disco Windows ha CRLF per `core.autocrlf`.
- Riferimento: giornata 15 = `da666fdb11175a6252a73aede9cd3ae5`. Per controllare si usa `/verifica-previsione`.
- Test della logica di salvataggio: python -m unittest discover -s tests -v (circa 30 s)

## Bot GitHub Actions
- Il bot committa ogni giorno su `main` (`data/raw`, `data/previsioni`).
- Lavorare su un branch e fare `git pull` prima di iniziare.
- Mai committare a mano file di previsione o dati scaricati.

## Dipendenze
- `requirements.txt` per la routine (`aggiorna.py`, usato anche dal bot).
- `requirements-ml.txt` per `05_modelli.ipynb` e `src/verifica_avanti.py`.

## Codice
- I parametri `w_tiri`, `rho`, `delta`, `sigma`, `xi_casa` sono disattivati per default ma servono ai notebook 03d/03f/03g: non eliminarli.
- Messaggi di commit in italiano.
