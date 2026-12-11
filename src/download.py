"""Scarica i CSV della Serie A da football-data.co.uk in data/raw.

    python src/download.py           # solo la stagione corrente
    python src/download.py --tutte   # tutte, dalla 1617 alla corrente

Un file viene scritto solo se il download è riuscito e il contenuto sembra un CSV della
Serie A; altrimenti il file esistente resta com'è e l'uscita è con codice 1.
"""
import argparse
import sys
from datetime import date
from pathlib import Path

import requests

RADICE = Path(__file__).resolve().parent.parent
CARTELLA_RAW = RADICE / "data" / "raw"
URL = "https://www.football-data.co.uk/mmz4281/{stagione}/I1.csv"
PRIMA_STAGIONE = 16   # 2016/17
TIMEOUT = 30          # secondi


class ErroreDownload(Exception):
    def __init__(self, messaggio, status_code=None):
        super().__init__(messaggio)
        self.status_code = status_code   # risposta HTTP, se c'è stata


def stagione_corrente(oggi=None):
    """Codice della stagione in corso, es. "2627": da luglio in poi inizia una nuova stagione."""
    oggi = oggi or date.today()
    inizio = oggi.year % 100 if oggi.month >= 7 else oggi.year % 100 - 1
    return f"{inizio:02d}{inizio + 1:02d}"


def stagioni_da_scaricare(tutte=False, oggi=None):
    corrente = int(stagione_corrente(oggi)[:2])
    primo = PRIMA_STAGIONE if tutte else corrente
    return [f"{s:02d}{s + 1:02d}" for s in range(primo, corrente + 1)]


def scarica(stagione, cartella=CARTELLA_RAW):
    """Scarica una stagione in cartella/seriea_<stagione>.csv. Solleva ErroreDownload se fallisce."""
    url = URL.format(stagione=stagione)
    try:
        r = requests.get(url, timeout=TIMEOUT)
    except requests.RequestException as e:
        raise ErroreDownload(f"{stagione}: richiesta fallita ({type(e).__name__}: {e})") from e
    if not r.ok:
        raise ErroreDownload(f"{stagione}: risposta {r.status_code} da {url}", r.status_code)
    if not r.content.strip():
        raise ErroreDownload(f"{stagione}: file vuoto da {url}")
    intestazione = r.content.lstrip(b"\xef\xbb\xbf").split(b"\n", 1)[0]
    colonne = intestazione.decode("utf-8", "replace").strip().split(",")
    if not {"Div", "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"} <= set(colonne):
        raise ErroreDownload(f"{stagione}: il contenuto non sembra un CSV di football-data "
                             f"(prima riga: {intestazione[:80]!r})")
    cartella = Path(cartella)
    cartella.mkdir(parents=True, exist_ok=True)
    file = cartella / f"seriea_{stagione}.csv"
    file.write_bytes(r.content)   # byte come arrivano (BOM e fine riga compresi)
    return file


def main(argv=None):
    """Restituisce 0 se tutti i download sono riusciti, 1 altrimenti."""
    p = argparse.ArgumentParser(description="Scarica i CSV della Serie A in data/raw.")
    p.add_argument("--tutte", action="store_true", help="tutte le stagioni dalla 1617 (default: solo la corrente)")
    p.add_argument("--cartella", type=Path, default=CARTELLA_RAW, help="cartella di destinazione (default: data/raw)")
    args = p.parse_args(argv)
    errori = 0
    for stagione in stagioni_da_scaricare(args.tutte):
        try:
            print("Scaricato", stagione, "->", scarica(stagione, args.cartella))
        except ErroreDownload as e:
            print("ERRORE download:", e, file=sys.stderr)
            errori += 1
    return 1 if errori else 0


if __name__ == "__main__":
    sys.exit(main())
