# Predikcija kategorije proizvoda

Model cita naziv proizvoda i predlaze kategoriju, na primjer `Mobile Phones` ili `Washing Machines`. Namjena je da unos novog artikla ne mora rucno da se razvrstava.

## Sta je u projektu

- `products.csv` – podaci za treniranje, oko 35.000 proizvoda
- `notebooks/product_category_analysis.ipynb` – analiza, ciscenje, poredjenje modela i zakljucak
- `train_model.py` – trenira model i cuva `models/product_category_model.pkl`
- `predict_category.py` – ucitava model i pita za naziv proizvoda

## Pokretanje

```bash
pip install -r requirements.txt
python train_model.py
python predict_category.py
```

U predikciji upisi naziv, na primjer:

```text
bosch wap28390gb 8kg 1400 spin
```

Ocekivani odgovor je `Washing Machines`. Za izlaz upisi `kraj`.

## Kako je model izabran

Naslov se pretvara u brojeve na dva nacina: po rijecima i po kratkim dijelovima rijeci. Dijelovi rijeci pomazu kad je u naslovu sifra modela, a ne cijela rijec kao `fridge`.

Na istom test skupu:

- samo rijeci, LinearSVC: tacnost oko 0.965
- rijeci plus dijelovi rijeci, LinearSVC: tacnost oko 0.991

Duzina naslova i broj cifara skoro nisu pomogli, pa nisu u finalnom modelu. Broj pregleda i ocjena prodavca nisu koristeni, jer ih nema kad kolega samo ukuca naziv novog proizvoda.

Prije treniranja spojene su iste kategorije koje su u fajlu pisane dvojako: `fridge` i `Fridges`, `CPU` i `CPUs`, `Mobile Phone` i `Mobile Phones`. Redovi bez naslova ili bez kategorije su izbaceni.

Finalni `.pkl` je treniran na svim ociscenim redovima, nakon sto je ocjena izmjerena na odvojenom test skupu.
