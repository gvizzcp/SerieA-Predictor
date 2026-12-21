---
name: verifica-previsione
description: Rigenera una previsione salvata in data/previsioni dai dati raw del commit che l'ha aggiunta e controlla che sia identica byte per byte (md5 con fine riga LF).
argument-hint: "[file in data/previsioni, default il più recente]"
disable-model-invocation: true
---

Verifica che il codice attuale rigeneri identica la previsione `$ARGUMENTS`
(se vuoto: il file più recente in `data/previsioni/`).

Regola ferma: **non scrivere mai in `data/`**. Tutto il lavoro va in `tmp/verifica/` (è in `.gitignore`).

Esegui con lo strumento Bash, dalla radice del repo, questo script (sostituisci solo `F`):

```bash
F="$ARGUMENTS"; [ -z "$F" ] && F=$(ls data/previsioni | sort | tail -1)
F=$(basename "$F")
C=$(git log --diff-filter=A --format=%H -- "data/previsioni/$F")
[ -z "$C" ] && { echo "Nessun commit ha aggiunto data/previsioni/$F"; exit 1; }
echo "File: $F   commit: $C"

T=tmp/verifica; rm -rf "$T"; mkdir -p "$T/raw" "$T/previsioni"
# carica_dati legge tutta la cartella raw: servono tutte le stagioni com'erano in quel commit
for f in $(git ls-tree --name-only "$C" data/raw/ | grep '\.csv$'); do
  git show "$C:$f" > "$T/raw/$(basename "$f")"
done

python src/aggiorna.py --senza-download --raw "$T/raw" --previsioni "$T/previsioni" | tail -3
G=$(ls "$T/previsioni"/*.csv 2>/dev/null | head -1)
[ -z "$G" ] && { echo "DIVERSO: nessun file generato"; exit 1; }

tr -d '\r' < "$G" > "$T/nuovo.csv"
git show "HEAD:data/previsioni/$F" | tr -d '\r' > "$T/salvato.csv"
M1=$(md5sum < "$T/salvato.csv" | cut -c1-32); M2=$(md5sum < "$T/nuovo.csv" | cut -c1-32)
if [ "$M1" = "$M2" ]; then echo "IDENTICO  salvato $M1  rigenerato $M2"
else echo "DIVERSO   salvato $M1  rigenerato $M2"; diff "$T/salvato.csv" "$T/nuovo.csv" | head -20; fi
```

Note:
- Il nome del file generato ha la data di oggi, non quella originale: si confronta il contenuto, non il nome.
- `aggiorna.py` scrive anche `tmp/ultimo_aggiornamento.txt`: è fuori da `data/`, va bene.
- `data/processed/parametri.json` è quello della copia di lavoro, non quello del commit.
- Ci mette circa 45 secondi (giornata 15).

Alla fine riporta all'utente IDENTICO o DIVERSO con i due md5 e, se DIVERSO, le prime righe che cambiano.
