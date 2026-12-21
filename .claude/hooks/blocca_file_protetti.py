"""Hook PreToolUse (Edit, Write, NotebookEdit): blocca le modifiche ai file protetti.

Legge il JSON dell'hook da stdin; esce con codice 2 (blocco, messaggio su stderr) se il file
è dentro data/previsioni/ o è uno dei due file congelati della verifica in avanti.
"""
import json
import os
import sys
from pathlib import Path

RADICE = Path(__file__).resolve().parents[2]
CARTELLE_PROTETTE = ["data/previsioni/"]
FILE_PROTETTI = ["data/verifica_avanti/modello_xgb_f2.json", "data/verifica_avanti/congelamento.json"]


def relativo(percorso, cwd):
    """Percorso relativo alla radice del repo, con '/' e minuscolo (Windows non distingue maiuscole)."""
    assoluto = os.path.abspath(os.path.join(cwd, percorso))
    try:
        rel = os.path.relpath(assoluto, RADICE)
    except ValueError:  # disco diverso: fuori dal repo
        return None
    return rel.replace("\\", "/").lower()


def main():
    dati = json.load(sys.stdin)
    ingresso = dati.get("tool_input", {})
    percorso = ingresso.get("file_path") or ingresso.get("notebook_path")
    if not percorso:
        return 0
    rel = relativo(percorso, dati.get("cwd") or RADICE)
    if rel is None:
        return 0
    if any(rel.startswith(c) for c in CARTELLE_PROTETTE) or rel in FILE_PROTETTI:
        sys.stderr.reconfigure(encoding="utf-8")  # su Windows stderr usa cp1252 e rovina le lettere accentate
        print(f"BLOCCATO: {rel} è un file protetto (vedi CLAUDE.md) e non va mai modificato. "
              "data/previsioni è lo storico; modello_xgb_f2.json e congelamento.json sono la candidata congelata.",
              file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
