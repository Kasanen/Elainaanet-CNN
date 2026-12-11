# TASKS.md: Eläinäänten tunnistus CNN:llä

Projekti: neuroverkkokurssin loppuprojekti 4. Palautus **pe 11.12.2026**, tavoite arvosana 5.
Ryhmä 2: Elias, Miska, Veijo, Taif

## Ohjeet (ihmiselle ja Claudelle)

1. Lue koko tiedosto. Valitse ylimmältä rivi, jonka `tila` on `vapaa` ja jonka `vaatii`-tehtävät ovat kaikki `valmis`.
2. Kun otat tehtävän: tee ensin `git pull`. Kirjoita nimesi kohtaan `ottaja`, vaihda `tila: vapaa` muotoon `tila: työn alla` ja commitoi ja pushaa varaus heti mainiin omana pienenä commitina. Tee sen jälkeen haara `T07-malli-a` (numero + lyhyt nimi). Näin kaksi ihmistä ei ota samaa tehtävää.
3. Kun tehtävä on valmis: tee pull request ja yhdistä se itse (toisen hyväksyntää ei vaadita). Muutokset tiedostoihin `src/data.py` ja `src/augment.py` katselmoi toinen jäsen, koska ne vaikuttavat kaikkiin malleihin. PR-kuvaukseen kirjoitetaan, kuka osaa selittää koodin. Samassa PR:ssä vaihdetaan `tila: valmis` ja ruutu `[ ]` muotoon `[x]`.
4. Älä muokkaa muiden `työn alla` -tehtäviä äläkä muuta tehtävien numeroita (`T01`...), koska `vaatii`-viittaukset käyttävät niitä.
5. Jos tehtävä paljastaa uuden työn, lisää rivi osion loppuun uudella numerolla ja `tila: vapaa`.
6. Kirjaa tekoälyn käyttö omaan lokiisi (`logs/<nimi>.md`, ks. alla AI-loki) heti, kun käytät sitä.

Claudelle: pysy tämän projektin suunnitelmassa (ESC-50:n 10 eläinluokkaa, Keras 3 + TensorFlow, mallit A, B, C1, C2). Älä ehdota uusia datasettejä tai kirjastoja ilman, että kysyt ensin. Tarkista aina: ei datavuotoa (normalisointi ja augmentaatio vain opetusdatalle, testifoldiin ei kosketa viritysvaiheessa), siemen 42, samat foldit kaikilla malleilla.

Tavoitteet: baseline (A) ≥ 70 %, paras malli ≥ 85 % tarkkuus ja makro-F1 ≥ 0,85, siirto-oppiminen vähintään 10 prosenttiyksikköä baselinea parempi. Nämä ovat arvioita ja tarkennetaan baseline-ajon jälkeen.

---

## Vaihe 1: Perusta (valmis to 26.11.)

Näiden pitää olla valmiina ennen kuin muut voivat ajaa malleja, koska kaikki käyttävät samaa dataa ja koodia.

- [x] **T01** Luo uusi GitHub-repo (kaikille neljälle kirjoitusoikeus; `main`in suojaus valinnainen ja ilman pakollista hyväksyntää), kansiorakenne, `requirements.txt`, `.gitignore` (`data/`, `models/`, `*.npy`, `.ipynb_checkpoints`, `__pycache__`) ja jaettu Drive-kansio. Ensimmäisenä commitina `CLAUDE.md`, `PLAN.md`, `TASKS.md`, `README.md` ja `private/`-ohjeet
  - vaatii: – · takaraja: to 26.11. · ottaja: Elias · tila: valmis
- [x] **T02** Lataa ESC-50, suodata eläinluokat (`target` < 10), tarkista 400 leikettä
  - vaatii: T01 · takaraja: to 26.11. · ottaja: Miska · tila: valmis
- [x] **T03** Fold-jako `split()` (testifoldi + validointifoldi + opetusfoldit, ks. `PLAN.md`) ja EDA (luokkajakauma, esimerkkispektrogrammit)
  - vaatii: T02 · takaraja: to 26.11. · ottaja: Miska · tila: valmis
- [x] **T04** Esikäsittely: `load_wave`, `log_mel`, `.npy`-välimuisti, normalisointi opetusdatan tilastoilla
  - vaatii: T02 · takaraja: to 26.11. · ottaja: Miska · tila: valmis
- [x] **T05** `PyDataset` ja augmentaatiot (aikasiirto, kohina, SpecAugment, mixup)
  - vaatii: T04 · takaraja: to 26.11. · ottaja: Veijo · tila: valmis
- [x] **T06** Yhteinen koulutusfunktio (callbackit) ja tulosten tallennus `results/`-kansioon
  - vaatii: T01 · takaraja: to 26.11. · ottaja: Miska · tila: valmis
- [x] **T25** Luo `scripts/check_project.py` (tarkistaa tulostiedostot, tavoitteet ja palautettavat)
  - vaatii: T01 · takaraja: to 26.11. · ottaja: Miska · tila: valmis

## Vaihe 2: Mallit (valmis ma 30.11. – to 3.12.)

- [x] **T07** Malli A (baseline-CNN), ajo kiinteillä foldeilla
  - vaatii: T04, T06 · takaraja: ma 30.11. · ottaja: Miska · tila: valmis
- [x] **T08** Malli B (regularisoitu CNN), ensimmäinen ajo
  - vaatii: T05, T06 · takaraja: ma 30.11. · ottaja: Taif · tila: valmis
- [x] **T09** YAMNet-upotukset kaikille leikkeille (16 kHz)
  - vaatii: T02 · takaraja: ma 30.11. · ottaja: Miska · tila: valmis
- [x] **T10** Malli C1: luokitin YAMNet-upotusten päälle
  - vaatii: T06, T09 · takaraja: to 3.12. · ottaja: Miska · tila: valmis
- [x] **T11** KerasTuner-haku mallille B (10–15 kokeilua)
  - vaatii: T08 · takaraja: to 3.12. · ottaja: Taif · tila: valmis
- [x] **T12** Malli C2: EfficientNetB0 (pää ensin, sitten hienosäätö)
  - vaatii: T04, T06 · takaraja: to 3.12. · ottaja: Veijo · tila: valmis
- [x] **T26** Vahvempi malli A: BatchNorm ja koulutusasetukset (lr, eräkoko, koko), viritys vain validoinnilla; testifoldeja ei arvioida
  - vaatii: T07 · takaraja: ke 2.12. · ottaja: Taif (Miskan luvalla 3.12.) · tila: valmis

## Vaihe 3: Lopulliset ajot ja analyysi (valmis su 6.12., koodi jäädytetään)

- [x] **T13** 5-fold-ajot: malli A
  - vaatii: T07 · takaraja: su 6.12. · ottaja: Miska (Taifin suostumuksella 3.12.) · tila: valmis
- [x] **T14** 5-fold-ajot: malli B (paras konfiguraatio)
  - vaatii: T11 · takaraja: su 6.12. · ottaja: Taif · tila: valmis
- [x] **T15** 5-fold-ajot: malli C1
  - vaatii: T10 · takaraja: su 6.12. · ottaja: Taif · tila: valmis
- [x] **T16** 5-fold-ajot: malli C2
  - vaatii: T12 · takaraja: su 6.12. · ottaja: Elias · tila: valmis
- [x] **T17** Ablaatio mallille B (4 augmentaatioasetusta × 5 foldia)
  - vaatii: T05, T11 · takaraja: su 6.12. · ottaja: Taif · tila: valmis
- [x] **T18** Vertailunotebook: taulukot, confusion matrixit, oppimiskuvaajat
  - vaatii: T13, T14, T15, T16 · takaraja: su 6.12. · ottaja: Miska · tila: valmis
- [x] **T19** Virheanalyysi ja Grad-CAM
  - vaatii: T18 · takaraja: su 6.12. · ottaja: Miska · tila: valmis

## Vaihe 4: Demo, raportti ja esitys (valmis ke 9.12.)

- [x] **T20** Gradio-demo parhaalla mallilla (paras selviää T18:ssa)
  - vaatii: T18 · takaraja: ke 9.12. · ottaja: Miska · tila: valmis
- [x] **T21** Raportti (3–5 s): tavoite ja motivaatio, data ja esikäsittely, mallit ja perustelut, koulutus ja hyperparametrit, analyysi, haasteet ja epäonnistumiset, johtopäätökset ja jatkokehitysideat, työnjako
  - vaatii: T18, T19 · takaraja: ke 9.12. · ottaja: Miska · tila: valmis
- [x] **T22** Tekoälyn käytön dokumentointi (kirjaa koko ajan, viimeistele raporttiin)
  - vaatii: – · takaraja: ke 9.12. · ottaja: Miska · tila: valmis
- [x] **T23** Esitysdiat (10–15 min) ja harjoitusesitys, kaikki puhuvat. Jokainen esittelee vähintään yhden osan, jonka hän on itse toteuttanut
  - vaatii: T18 · takaraja: ke 9.12. · ottaja: Miska · tila: valmis

## Vaihe 5: Puskuri ja palautus

- [ ] **T24** Palautuksen tarkistuslista. Notebookien `.html`-versiot ja README:n uudelleenkoulutusohje tehdään T27:ssä; tässä vain tarkistetaan, että ne ovat ajan tasalla (vie `.html` uudelleen, jos notebook on muuttunut T27:n jälkeen). Huom: 11/15 notebookista on tulosteet tyhjennetty (mm. lopulliset T13, T14, T15, T17), joten niiden `.html` näyttää vain koodin. Aja ne ennen palautusta ja vie `.html` uudelleen: T14, T15 ja T17 lukevat tulokset `results/`-kansiosta (`RUN_TRAINING = False`), mutta T13 kouluttaa mallin A aina uudelleen, joten sille tarvitaan erillinen ratkaisu
  - vaatii: kaikki · takaraja: to 10.12. (palautus pe 11.12.) · ottaja: Miska · tila: työn alla
- [x] **T27** Notebookien `.html`-versiot ja README:n uudelleenkoulutusohje (T24:stä erotettu osa, ei odota raporttia eikä dioja)
  - vaatii: T03, T07–T19, T26 · takaraja: su 6.12. · ottaja: Elias · tila: valmis

---

## AI-loki

Kurssi vaatii tarkan kirjauksen siitä, miten ja missä tekoälyä on käytetty. Jokaisella jäsenellä on oma lokitiedosto, jotta kaksi PR:ää ei muokkaa samaa taulukkoa ja aiheuta konflikteja:

- [`logs/elias.md`](logs/elias.md)
- [`logs/miska.md`](logs/miska.md)
- [`logs/veijo.md`](logs/veijo.md)
- [`logs/taif.md`](logs/taif.md)

Lisää rivi omaan tiedostoosi jokaisesta käytöstä heti. Raportin liite (T22) kootaan näistä neljästä tiedostosta. Muokkaa vain omaa lokiasi.
