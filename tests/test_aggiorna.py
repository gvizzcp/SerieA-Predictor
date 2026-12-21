"""Esiti di aggiorna.main sui CSV di data/raw del commit della giornata 15, estratti in cartelle
temporanee (niente rete, niente scritture in data/, indipendente dagli aggiornamenti del bot).

    python -m unittest discover -s tests -v
"""
import contextlib
import hashlib
import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

RADICE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RADICE / "src"))
import aggiorna  # noqa: E402

COMMIT = "fc5176f"   # ha aggiunto data/previsioni/2026-12-15_giornata15_pesi_bootxi.csv
MD5_GIORNATA15 = "da666fdb11175a6252a73aede9cd3ae5"   # md5 con fine riga LF (CLAUDE.md)


def git(*args):
    return subprocess.run(["git", *args], cwd=RADICE, capture_output=True, check=True).stdout


class TestAggiorna(unittest.TestCase):
    def setUp(self):
        cartella = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.raw = cartella / "raw"
        self.previsioni = cartella / "previsioni"
        self.raw.mkdir()
        for f in git("ls-tree", "--name-only", COMMIT, "data/raw/").decode().split():
            if f.endswith(".csv"):
                (self.raw / Path(f).name).write_bytes(git("show", f"{COMMIT}:{f}"))
        self.corrente = sorted(self.raw.glob("seriea_*.csv"))[-1]

    def esegui(self):
        """(esito, exit code): l'esito è l'ultima riga stampata."""
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            codice = aggiorna.main(["--senza-download", "--raw", str(self.raw), "--previsioni", str(self.previsioni)])
        return out.getvalue().strip().splitlines()[-1], codice

    def tieni_partite(self, seleziona):
        """Riscrive il CSV della stagione corrente con l'intestazione e le partite scelte da seleziona(righe)."""
        intestazione, *righe = [r for r in self.corrente.read_bytes().splitlines() if r.strip(b", \r")]
        self.corrente.write_bytes(b"\n".join([intestazione, *seleziona(righe)]) + b"\n")

    def test_salva_una_volta_sola(self):
        esito, codice = self.esegui()
        self.assertTrue(esito.startswith("SALVATO"), esito)
        self.assertEqual(codice, 0)
        (file,) = self.previsioni.glob("*.csv")
        md5 = hashlib.md5(file.read_bytes()).hexdigest()
        self.assertEqual(hashlib.md5(file.read_bytes().replace(b"\r", b"")).hexdigest(), MD5_GIORNATA15)

        esito, codice = self.esegui()
        self.assertTrue(esito.startswith("NIENTE DI NUOVO"), esito)
        self.assertEqual(codice, 0)
        self.assertEqual(hashlib.md5(file.read_bytes()).hexdigest(), md5)

    def test_giornata_incompleta(self):
        self.tieni_partite(lambda righe: righe[:-3])
        esito, codice = self.esegui()
        self.assertTrue(esito.startswith("IN CORSO"), esito)
        self.assertEqual(codice, 0)
        self.assertFalse(list(self.previsioni.glob("*.csv")))

    def test_meno_di_20_squadre(self):
        self.tieni_partite(lambda righe: righe[:9])
        esito, codice = self.esegui()
        self.assertTrue(esito.startswith("IN CORSO (solo 18 squadre"), esito)
        self.assertEqual(codice, 0)
        self.assertFalse(list(self.previsioni.glob("*.csv")))


if __name__ == "__main__":
    unittest.main()
