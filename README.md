# Neuroverkot

Eläinäänten tunnistus konvoluutioverkolla (ESC-50:n 10 eläinluokkaa). Neuroverkkokurssin loppuprojekti 4, ryhmä 2.

Tavoitteet ovat `PLAN.md`:ssä ja tehtävät `TASKS.md`:ssä.

## Näin työskentelemme

1. Aloita Claude-istunto komennolla `/jatka <nimi>` (esim. `/jatka Veijo`). Se hakee muutokset (`git pull`), kertoo mihin on jääty ja ehdottaa seuraavan tehtävän.
2. Varaa tehtävä komennolla `/varaa T07`. Se kirjoittaa varauksen `TASKS.md`:hen, pushaa sen mainiin ja luo haaran (esim. `T07-malli-a`).
3. Tee työ haarassa.
4. Kun työ on valmis, aja `/valmis`. Se merkitsee tehtävän valmiiksi `TASKS.md`:ään (`tila: valmis`, `[x]`), lisää rivin omaan AI-lokiisi (`logs/<nimi>.md`) ja avaa pull requestin. Yhdistä PR itse. Pyydä toista jäsentä katselmoimaan `src/data.py`- ja `src/augment.py`-muutokset.
   Jos työ paljastaa uuden muutoksen tai lisätehtävän, aja `/muutos <nimi>`. Se kysyy, mitä muutetaan, arvioi mihin se vaikuttaa (muiden tehtävät, tulokset, aikataulu), lisää uuden tehtävän `TASKS.md`:hen ja luo sille haaran. Kun työ on valmis, aja `/valmis`.
5. Logiikka on `src/`:ssä. Notebookeihin tulee vain ajot ja kuvat. Dataa, malleja ja `.npy`-tiedostoja ei commitoida, vaan ne jaetaan Drivessa.

## Kansiorakenne

| Kansio | Sisältö | Gitissä |
| --- | --- | --- |
| `src/` | Jaetut moduulit: `data.py`, `augment.py`, `models.py`, `train.py` | kyllä |
| `notebooks/` | Ajot, taulukot ja kuvat (logiikka `src/`:ssä) | kyllä |
| `results/` | `{malli}_fold{k}.json` (`PLAN.md`) | kyllä |
| `scripts/` | Apuskriptit, esim. `check_project.py` (T25) | kyllä |
| `logs/` | Jokaisen oma AI-loki | kyllä |
| `data/` | ESC-50 ja `.npy`-välimuisti | ei, Drive |
| `models/` | `{malli}_fold{k}.keras` | ei, Drive |

## Asennus

```
pip install -r requirements.txt
```

Colabissa TensorFlow on valmiina. Asenna puuttuvat paketit samalla komennolla.

## Data (ESC-50)

Käytämme [ESC-50](https://github.com/karolpiczak/ESC-50)-datasetin (Piczak 2015, CC BY-NC 3.0) eläinluokkia `target` 0–9: koira, kukko, sika, lehmä, sammakko, kissa, kana, hyönteiset, lammas ja varis. Niissä on 400 leikettä (40 per luokka, 5 s, 44,1 kHz, mono) ja viralliset 5 foldia (8 leikettä per luokka per foldi).

Lataus, suodatus ja tarkistus yhdellä komennolla repon juuresta:

```
python scripts/download_esc50.py                    # -> data/ESC-50
python scripts/download_esc50.py --data-dir /content/drive/MyDrive/Elainaanet-CNN/data   # Colab + Drive
```

Skripti lataa GitHubin zipin, purkaa koko metadatan (`meta/esc50.csv`) ja vain eläinluokkien 400 wav-tiedostoa (noin 170 Mt), poistaa zipin ja tarkistaa määrät, foldit ja äänitiedostojen muodon (`check_dataset`). Jos data on jo paikallaan, mitään ei ladata uudelleen. Koodissa data luetaan `src.data.load_metadata(data_dir)`-funktiolla.

## Jaettu Drive

Data (`data/`) ja koulutetut mallit (`models/`) jaetaan Drive-kansiossa: [Elainaanet-CNN (Drive)](https://drive.google.com/drive/folders/1mgNwojdqJFhWOmCDYD6WqlEpVDKGTMBK?usp=share_link). Kansio on jaettu linkillä: kuka tahansa, jolla on linkki, voi avata sen.

Colabissa:

```python
from google.colab import drive
drive.mount('/content/drive')
DATA_DIR = '/content/drive/MyDrive/Elainaanet-CNN/data'
```

Jos kansio on jaettu sinulle, lisää siitä pikakuvake Omaan Driveen (Jaettu kanssani → oikea klikkaus → Järjestä → Lisää pikakuvake), jotta polku on kaikilla sama.

Ilman Claudea: `git pull`, lue `TASKS.md`, varaa tehtävä käsin (`ottaja` ja `tila: työn alla`, commit ja push mainiin) ja tee haara `T07-malli-a`.

## Uudelleenkoulutus

Koulutetut mallit (`models/{malli}_fold{k}.keras`) ovat jaetussa Drivessa, eivät gitissä. Tulokset voi tuottaa uudelleen alusta näin. Ajot tehdään repon juuresta tai notebookeista (`notebooks/`), jotka lisäävät repon juuren polkuun itse. Colabissa vaihda `DATA_DIR` Drive-polkuun (ks. yllä).

1. **Asennus ja data:** `pip install -r requirements.txt` ja `python scripts/download_esc50.py`.
2. **Välimuistit:** log-mel-spektrogrammit lasketaan ensimmäisellä ajolla `src.data.build_cache`-funktiolla (`data/cache/`, muoto `(400, 128, 431)`). Mallin C1 YAMNet-upotukset lasketaan `src.yamnet.build_yamnet_cache`-funktiolla (16 kHz, muoto `(400, 10, 1024)`).
3. **Lopulliset 5-fold-ajot:** aja notebook tai kutsu funktiota jokaiselle foldille `k = 1–5`. Asetukset on lukittu koodiin (`A_CONFIG`, `BEST_B`, `C1_*`, `C2_CONFIG`), joten niitä ei anneta käsin.

| Malli | Notebook | Funktio |
| --- | --- | --- |
| A | `T13_malli_a_5fold.ipynb` | `run_folds(lambda: build_a(**A_CONFIG), lambda k: fold_arrays(df, k, cache), "A")` (`src.train`, `src.models`) |
| B | `T14_malli_b_5fold.ipynb` | `final_run_b(df, cache, k)` (`src.tuning`) |
| C1 | `T15_c1_5fold.ipynb` | `final_run_c1(df, emb, k)` (`src.yamnet`) |
| C2 | `T16_c2_5fold.ipynb` | `final_run_c2(df, cache, k)` (`src.models`) |
| B:n ablaatio | `T17_ablaatio_b.ipynb` | `final_run_b(df, cache, k, name=f"ablation_{s}", aug=ABLATION[s])`, `s` = `none`, `wave`, `spec` |

   Notebookeissa A, B, C1 ja ablaatio koulutetaan vain, kun `RUN_TRAINING = True`. Muuten ne lukevat valmiit tulokset `results/`-kansiosta. B, C2 ja ablaatio ohittavat foldit, joilla on jo tulostiedosto, joten keskeytynyttä ajoa voi jatkaa. Poista vastaava `results/{malli}_fold{k}.json`, jos haluat ajaa foldin uudelleen. A ja C1 kirjoittavat tulokset aina uudelleen.

   Jokainen ajo tallentaa `models/{malli}_fold{k}.keras`, `results/{malli}_fold{k}.json` ja oppimishistorian `results/history/`-kansioon. Siemen on 42, ja callbackit (EarlyStopping, ReduceLROnPlateau) käyttävät vain validointifoldia.
4. **Vertailu ja analyysi:** `T18_vertailu.ipynb` lukee tulokset `results/`-kansiosta ja tallentaa kuvat `report/kuvat/`-kansioon. `T19_virheanalyysi.ipynb` tarvitsee lisäksi mallin A tiedostot `models/A_fold{k}.keras` (Grad-CAM).
5. **Demo:** `python scripts/train_demo_c1.py` kouluttaa C1:n kaikilla 400 leikkeellä ja tallentaa `models/C1_demo.keras` ja `models/C1_demo_stats.npz`. Demo käynnistyy komennolla `python demo/app.py`.
6. **Tarkistus:** `python scripts/check_project.py` kertoo, onko kaikilla malleilla 5/5 foldia ja täyttyvätkö `PLAN.md`:n tavoitteet.

Kesto: mallin A viisi foldia kesti noin 71 min CPU:lla, ja mallin B yksi ajo noin 40 min CPU:lla. GPU nopeuttaa ajoja selvästi.

Tulokset eivät välttämättä toistu bitilleen eri TensorFlow-versioilla tai laitteilla, vaikka siemen on sama. Esimerkiksi mallin A ajot antoivat TF 2.22-rc:llä 73,5 % ja TF 2.21:llä 68,8 % (`logs/taif.md`). Raportoidut luvut ovat `results/`-kansiossa.
