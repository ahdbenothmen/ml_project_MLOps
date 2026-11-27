import os
import re
import subprocess
import sys

FILES = ["src", "main.py"]


def liste_fichiers_py():
    fichiers = []
    for p in FILES:
        if os.path.isdir(p):
            for racine, _, noms in os.walk(p):
                fichiers += [os.path.join(racine, n) for n in noms if n.endswith(".py")]
        elif os.path.exists(p):
            fichiers.append(p)
    return fichiers


def test_1_fichiers_presents():
    for p in FILES:
        assert os.path.exists(p), f"Manquant : {p}"
    print("TEST 1 OK : fichiers presents")


def test_2_bandit_code():
    r = subprocess.run(
        [sys.executable, "-m", "bandit", "-r", "-ll", "-q", *FILES],
        capture_output=True, text=True,
    )
    print(r.stdout)
    assert r.returncode == 0, "Bandit a trouve des problemes"
    print("TEST 2 OK : code securise")


def test_3_pas_de_secrets():
    pattern = re.compile(
        r"(password|passwd|secret|api_key|token)\s*=\s*['\"][^'\"]+['\"]", re.I
    )
    problemes = []
    for f in liste_fichiers_py():
        with open(f, encoding="utf-8") as fh:
            for n, ligne in enumerate(fh, 1):
                if pattern.search(ligne):
                    problemes.append(f"{f}:{n}: {ligne.strip()}")
    assert not problemes, "Secrets trouves :\n" + "\n".join(problemes)
    print("TEST 3 OK : pas de secrets en dur")


def test_4_pip_audit():
    r = subprocess.run(
        [sys.executable, "-m", "pip_audit", "-r", "requirements.txt"],
        capture_output=True, text=True,
    )
    print(r.stdout[-1500:])
    assert r.returncode == 0, "Dependances vulnerables"
    print("TEST 4 OK : dependances sures")


def test_5_bandit_detecte_les_failles():
    bad = 'import pickle\npassword = "admin123"\n'
    bad += 'def load(p):\n    return pickle.load(open(p, "rb"))\n'
    with open("bad_example.py", "w") as f:
        f.write(bad)
    try:
        r = subprocess.run(
            [sys.executable, "-m", "bandit", "-q", "bad_example.py"],
            capture_output=True, text=True,
        )
    finally:
        os.remove("bad_example.py")
    assert r.returncode == 1, "Bandit n'a rien detecte"
    print("TEST 5 OK : Bandit detecte bien les failles")
