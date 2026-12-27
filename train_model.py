"""
Trenira model koji iz naslova proizvoda predlaže kategoriju
i čuva ga u models/product_category_model.pkl.
"""

import pickle
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "products.csv"
MODEL_PATH = ROOT / "models" / "product_category_model.pkl"

# U fajlu iste kategorije stoje i u jednini i u množini.
SPAJANJE = {
    "fridge": "Fridges",
    "cpu": "CPUs",
    "mobile phone": "Mobile Phones",
}


def ucitaj_i_ocisti(putanja):
    df = pd.read_csv(putanja)
    df.columns = [c.strip() for c in df.columns]
    df = df.dropna(subset=["Product Title", "Category Label"]).copy()
    df["Product Title"] = df["Product Title"].astype(str).str.strip().str.lower()
    df["Category Label"] = df["Category Label"].astype(str).str.strip()
    df["Category Label"] = df["Category Label"].str.lower().replace(SPAJANJE)
    # Poslije spajanja vraćamo čitljiv naziv kategorije.
    lijepi = {
        "fridges": "Fridges",
        "cpus": "CPUs",
        "mobile phones": "Mobile Phones",
        "fridge freezers": "Fridge Freezers",
        "washing machines": "Washing Machines",
        "dishwashers": "Dishwashers",
        "digital cameras": "Digital Cameras",
        "microwaves": "Microwaves",
        "freezers": "Freezers",
        "tvs": "TVs",
    }
    df["Category Label"] = df["Category Label"].replace(lijepi)
    df = df[df["Product Title"] != ""]
    return df


def napravi_model():
    # Riječi hvataju naziv, a dijelovi riječi hvataju šifre modela kao sbs8004po.
    osobine = FeatureUnion(
        [
            ("rijeci", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
            ("dijelovi", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2)),
        ]
    )
    return Pipeline(
        [
            ("osobine", osobine),
            ("model", LinearSVC(max_iter=6000, random_state=42, dual=False)),
        ]
    )


def main():
    df = ucitaj_i_ocisti(DATA)
    print(f"Ociscenih proizvoda: {len(df)}")
    print(f"Kategorija: {df['Category Label'].nunique()}")

    X_train, X_test, y_train, y_test = train_test_split(
        df["Product Title"],
        df["Category Label"],
        test_size=0.2,
        random_state=42,
        stratify=df["Category Label"],
    )

    model = napravi_model()
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    print("Tacnost na testu:", round(accuracy_score(y_test, pred), 4))
    print("Macro F1:", round(f1_score(y_test, pred, average="macro"), 4))
    print(classification_report(y_test, pred, digits=3))

    # Finalni model uci na svim ociscenim redovima, da vidi i rijetke sifre.
    finalni = napravi_model()
    finalni.fit(df["Product Title"], df["Category Label"])

    MODEL_PATH.parent.mkdir(exist_ok=True)
    with MODEL_PATH.open("wb") as f:
        pickle.dump(finalni, f)
    print("Sacuvano:", MODEL_PATH)


if __name__ == "__main__":
    main()
