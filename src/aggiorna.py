"""Routine dopo ogni giornata: scarica i risultati, prevede la classifica finale e la salva.

    python src/aggiorna.py            # routine normale
    python src/aggiorna.py --forza    # salva anche se la giornata sembra in corso

Passi: download della stagione corrente -> carica_dati -> controllo completezza ->
previsione_corrente -> salva_previsione (mai sopra un file già salvato).

Esito (ultima riga dell'output e file tmp/ultimo_aggiornamento.txt):
  SALVATO <file>    nuova previsione in data/previsioni
  NIENTE DI NUOVO   giornata già salvata (o stagione non ancora disponibile)
  IN CORSO          più di 2 squadre con un numero di partite diverso dalla giornata: non salva
  ERRORE <motivo>   download fallito o eccezione (exit code 1)
Exit code 0 per i primi tre, 1 per ERRORE.
"""
import argparse
import sys
import traceback
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import download
from modello import (carica_dati, leggi_parametri, numero_giornata, previsione_corrente,
                     previsioni_salvate, salva_previsione, squadre_fuori_giornata, suffisso_modo)

RADICE = download.RADICE
PARAMETRI = RADICE / "data" / "processed" / "parametri.json"
CARTELLA_PREVISIONI = RADICE / "data" / "previsioni"
FILE_ESITO = RADICE / "tmp" / "ultimo_aggiornamento.txt"
MAX_FUORI_GIORNATA = 2   # al massimo una partita rinviata o anticipata


def inizio_stagione(stagione):
    """1° luglio dell'anno in cui inizia la stagione, es. "2627" -> 2026-07-01."""
    return date(2000 + int(stagione[:2]), 7, 1)


def percorso_leggibile(file):
    try:
        return Path(file).resolve().relative_to(RADICE).as_posix()
    except ValueError:
        return str(file)


def aggiorna(args):
    """Restituisce la riga di esito (SALVATO ... / NIENTE DI NUOVO ... / IN CORSO ...)."""
    raw = Path(args.raw)
    if args.senza_download:
        print("Download saltato (--senza-download)")
    else:
        for stagione in download.stagioni_da_scaricare(args.tutte):
            try:
                print("Scaricato", stagione, "->", percorso_leggibile(download.scarica(stagione, raw)))
            except download.ErroreDownload as e:
                corrente = stagione == download.stagione_corrente()
                if corrente and e.status_code == 404 and not (raw / f"seriea_{stagione}.csv").exists():
                    # a luglio/agosto football-data non ha ancora il file della nuova stagione
                    return f"NIENTE DI NUOVO (stagione {stagione} non ancora disponibile su football-data)"
                raise

    df = carica_dati(raw)
    par, messaggio = leggi_parametri(PARAMETRI)
    print(messaggio)
    stagione = sorted(df["Season"].unique())[-1]
    corrente = df[df["Season"] == stagione]
    g = numero_giornata(corrente, avvisa=False)
    avvisi = squadre_fuori_giornata(corrente, g)
    suffisso = suffisso_modo(par["xi"], args.modo)
    print(f"Stagione {stagione}: {len(corrente)} partite giocate, giornata {g}, modo {args.modo}")
    if avvisi:
        print(f"Squadre con un numero di partite diverso da {g}:", ", ".join(f"{s} {n}" for s, n in avvisi.items()))

    if len(avvisi) > MAX_FUORI_GIORNATA:
        if not args.forza:
            return (f"IN CORSO (giornata {g} probabilmente in corso: {len(avvisi)} squadre con un numero "
                    f"di partite diverso da {g}; --forza per salvare comunque)")
        print(f"--forza: salvo anche se {len(avvisi)} squadre hanno un numero di partite diverso da {g}")

    n_squadre = corrente[["HomeTeam", "AwayTeam"]].stack().nunique()
    if n_squadre < 20:   # una squadra senza partite non compare in avvisi: succede con rinvii alla 1a giornata
        return f"IN CORSO (solo {n_squadre} squadre nei dati: manca qualche partita della prima giornata)"

    dal = inizio_stagione(stagione)
    gia =previsioni_salvate(args.previsioni, g, suffisso, dal)
    if gia:
        return f"NIENTE DI NUOVO (giornata {g} già salvata: {', '.join(f.name for f in gia)})"

    tabella, g, avvisi = previsione_corrente(df, par, args.modo, avvisa=False)
    file = salva_previsione(tabella, g, suffisso, args.previsioni, dal=dal)
    print("\nPrime 5 per scudetto:")
    for sq, r in tabella.sort_values("scudetto", ascending=False).head(5).iterrows():
        print(f"  {sq:<12} {r['scudetto']:6.1%}   punti previsti {r['punti_finali']:5.1f}")
    print("Prime 3 per retrocessione:")
    for sq, r in tabella.sort_values("retrocessione", ascending=False).head(3).iterrows():
        print(f"  {sq:<12} {r['retrocessione']:6.1%}   punti previsti {r['punti_finali']:5.1f}")
    if file is None:   # non dovrebbe succedere: controllato sopra
        return f"NIENTE DI NUOVO (giornata {g} già salvata)"
    return f"SALVATO {percorso_leggibile(file)}"


def main(argv=None):
    p = argparse.ArgumentParser(description="Routine dopo ogni giornata: download, previsione, salvataggio.")
    p.add_argument("--modo", default="bootstrap_xi", choices=["fisso", "bootstrap", "bootstrap_xi", "bootstrap_xi_drift"])
    p.add_argument("--tutte", action="store_true", help="scarica tutte le stagioni dalla 1617, non solo la corrente")
    p.add_argument("--forza", action="store_true", help="salva anche se la giornata sembra in corso")
    # per le prove su copie dei dati
    p.add_argument("--senza-download", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--raw", default=download.CARTELLA_RAW, help=argparse.SUPPRESS)
    p.add_argument("--previsioni", default=CARTELLA_PREVISIONI, help=argparse.SUPPRESS)
    args = p.parse_args(argv)

    try:
        esito, codice = aggiorna(args), 0
    except download.ErroreDownload as e:
        esito, codice = f"ERRORE download: {e}", 1
    except Exception as e:
        traceback.print_exc()
        esito, codice = f"ERRORE {type(e).__name__}: {e}", 1
    FILE_ESITO.parent.mkdir(exist_ok=True)
    FILE_ESITO.write_text(esito + "\n", encoding="utf-8")
    print("\n" + esito)
    return codice


if __name__ == "__main__":
    sys.exit(main())
