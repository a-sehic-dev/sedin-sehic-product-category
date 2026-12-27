"""
Ucitava sacuvani model i za uneseni naziv proizvoda ispisuje kategoriju.
Izlaz: upisi kraj
"""

import pickle
from pathlib import Path

MODEL_PATH = Path(__file__).resolve().parent / "models" / "product_category_model.pkl"


def ucitaj_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Nema modela. Prvo pokreni: python train_model.py")
    with MODEL_PATH.open("rb") as f:
        return pickle.load(f)


def main():
    model = ucitaj_model()
    print("Upisi naziv proizvoda. Za izlaz upisi: kraj")
    while True:
        naziv = input("Proizvod: ").strip()
        if naziv.lower() in {"kraj", "exit", "quit"}:
            print("Gotovo.")
            break
        if not naziv:
            print("Naziv je prazan.")
            continue
        kategorija = model.predict([naziv.lower()])[0]
        print("Kategorija:", kategorija)
        print()


if __name__ == "__main__":
    main()
