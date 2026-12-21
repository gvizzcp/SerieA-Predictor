"""Hook Stop: avvisa (senza bloccare) se i file protetti risultano modificati per git,
o se ci sono file nuovi non tracciati in data/previsioni.
"""
import json
import subprocess
import sys
from pathlib import Path

RADICE = Path(__file__).resolve().parents[2]
PROTETTI = ["data/previsioni", "data/verifica_avanti/modello_xgb_f2.json", "data/verifica_avanti/congelamento.json"]


def main():
    sys.stdin.read()  # il JSON dell'hook non serve
    esito = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all", "--", *PROTETTI],
                           cwd=RADICE, capture_output=True, text=True)
    if esito.returncode != 0:
        avviso = f"Controllo file protetti non riuscito (git status): {esito.stderr.strip()}"
    elif esito.stdout.strip():
        righe = "\n".join("  " + r for r in esito.stdout.splitlines())
        avviso = ("ATTENZIONE: file protetti modificati o nuovi non tracciati (?? = nuovo):\n" + righe
                  + "\nSe non è una nuova previsione di aggiorna.py, ripristinali (vedi CLAUDE.md).")
    else:
        return 0
    print(json.dumps({"systemMessage": avviso}))  # mostrato all'utente, non blocca
    return 0


if __name__ == "__main__":
    sys.exit(main())
