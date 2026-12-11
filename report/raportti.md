# Eläinäänten tunnistus konvoluutioverkoilla

**Neuroverkot, loppuprojekti 4, Ryhmä 2:** Elias, Miska, Veijo, Taif · palautus 11.12.2026

## 1. Tavoite ja motivaatio

Tavoitteena oli tunnistaa eläin viiden sekunnin äänileikkeestä ja verrata neljää lähestymistapaa samalla datajaolla: itse rakennettu konvoluutioverkko ilman regularisointia (A) ja sen kanssa (B) sekä kaksi siirto-oppimismallia, joista toinen on esikoulutettu äänellä (C1, YAMNet) ja toinen kuvilla (C2, EfficientNetB0). Kysymyksemme oli, kuinka paljon pienellä datalla (240 opetusleikettä per ajo) voidaan voittaa regularisoinnilla ja augmentaatiolla verrattuna siirto-oppimiseen, ja onko esikoulutuksen aineistolla väliä.

Asetimme ennen ajoja mitattavat tavoitteet (`PLAN.md`): mallin A tarkkuus ≥ 70 %, parhaan mallin tarkkuus ≥ 85 % ja makro-F1 ≥ 0,85, siirto-oppiminen vähintään 10 prosenttiyksikköä mallia A parempi sekä mallin B augmentaatioiden ablaatio.

## 2. Data ja esikäsittely

**Data.** ESC-50:n kymmenen eläinluokkaa (koira, kukko, sika, lehmä, sammakko, kissa, kana, hyönteiset, lammas, varis): 400 leikettä, 40 per luokka, kaikki 5 s, 44,1 kHz, mono. Käytimme datasetin virallisia viittä foldia, koska saman lähdeäänitteen leikkeet ovat samassa foldissa (T02) ([T03_eda.ipynb](../notebooks/T03_eda.ipynb)).

**Jako.** Ajossa k testinä on foldi k, validointina seuraava foldi (5 → 1) ja opetuksena kolme muuta (240 / 80 / 80 leikettä, 24 / 8 / 8 per luokka). Jokainen foldi on testinä ja validointina kerran. EarlyStopping, ReduceLROnPlateau ja KerasTuner näkevät vain validointifoldin; testifoldi arvioidaan kerran lopullisessa ajossa (`src/data.py: split`).

**Esikäsittely (A, B, C2).** Log-mel-spektrogrammi: 128 mel-kaistaa, ikkuna 2048 ja hyppy 512 näytettä, eli syöte 128 × 431. Spektrogrammit lasketaan kerran välimuistiin, ja normalisoinnin tilastot lasketaan vain opetusfoldeista (`fit_normalizer`, T04). **C1** käyttää YAMNetin omaa esikäsittelyä (16 kHz:n aaltomuoto), mikä on suunnitelmassa sovittu poikkeus.

**Augmentaatio (vain opetusdatalle, malli B).** Aaltomuodossa aikasiirto täyttämällä (ei kierrättämällä, jotta ääni ei katkea), voimakkuus ±6 dB, kohina SNR 10–30 dB, pieni venytys (0,9–1,1) ja sävelkorkeus ±1 puolisävel; spektrogrammissa SpecAugment (2 taajuus- ja 2 aikamaskia). Augmentaatio siirrettiin log-melistä aaltomuotoon opettajan vinkistä (`PLAN.md`:n muutosloki 30.11.), joten log-mel lasketaan B:lle joka epookilla uudelleen (T05).

**Datan erikoisuus.** EDA:ssa löytyi kaksi lähdeäänitettä (`src_file` 134049 ja 234879), joista on leikattu sekä kana- että kukkoleikkeitä eri foldeihin (5 leikettä). Pidimme viralliset foldit ja tarkastelimme leikkeitä virheanalyysissä (luku 5) ([T03_eda.ipynb](../notebooks/T03_eda.ipynb)).

## 3. Mallit ja perustelut

| Malli | Rakenne | Parametrit | Perustelu |
|---|---|---|---|
| **A** | 4 × [Conv 3×3 – BatchNorm – ReLU – MaxPool], suodattimet 32–256, GlobalAveragePooling, Dense 64 | 406 858 | Lähtötaso ilman Dropoutia, L2:ta ja augmentaatiota |
| **B** | Sama runko kuin A + Dropout 0,2, L2 1e-4, augmentaatio | 406 858 | Mittaa regularisoinnin ja augmentaation vaikutuksen |
| **C1** | YAMNet-upotukset (10 × 1024 per leike) → max-pooling → standardointi → lineaarinen luokitin | 10 250 | Äänelle (AudioSet) esikoulutettu malli |
| **C2** | EfficientNetB0 (ImageNet) log-mel-kuvalle, uusi luokittelupää | 4 062 381 | Kuville esikoulutettu malli; vertailu C1:een |

**A** oli aluksi pienempi (suodattimet 16–128, ei BatchNormia, 106 058 parametria). Se vahvistettiin T26:ssa pelkän validoinnin perusteella vaihe kerrallaan (BatchNorm 0,617 → 0,698 ja suodattimet 32–256 → 0,725; muutos hyväksyttiin vain, jos se paransi validointitarkkuutta vähintään 2,5 %-yks.). Nyt A:lla ja B:llä on sama runko, joten niiden ero mittaa vain regularisointia ja augmentaatiota ([T07_malli_a.ipynb](../notebooks/T07_malli_a.ipynb), [T26_vahvempi_a.ipynb](../notebooks/T26_vahvempi_a.ipynb)).

**B:n** asetukset haettiin KerasTunerilla (12 kokeilua foldilla k = 1), ja kaksi parasta vahvistettiin viidellä validointiajolla. Valittiin kokeilu, jolla oli pienempi validointihäviö kaikilla viidellä ajolla (val_acc 0,840 ± 0,031). Haussa kahden parhaan ero oli yhden leikkeen verran, mutta viidellä ajolla valittu oli parempi jokaisessa (0,840 vs. 0,745). Mixup ei auttanut, ja pidempi `lr_patience` (10) auttoi, koska augmentaation kanssa validointihäviö heiluu ([T08_malli_b.ipynb](../notebooks/T08_malli_b.ipynb), [T11_kerastuner_b.ipynb](../notebooks/T11_kerastuner_b.ipynb)).

**C1:ssä** YAMNet ajetaan mallin ulkopuolella (`hub.load`, koska `hub.KerasLayer` ei toimi Keras 3:ssa) ja upotukset tallennetaan kerran. Max-pooling valittiin validoinnissa keskiarvon sijaan, ja piilokerros jätettiin pois, koska se ei parantanut tulosta mutta lisäsi parametreja noin 25-kertaisesti ([T09_yamnet.ipynb](../notebooks/T09_yamnet.ipynb), [T10_c1.ipynb](../notebooks/T10_c1.ipynb)).

**C2:ssa** z-pisteytetty spektrogrammi skaalataan EfficientNetin syötealueelle ja monistetaan kolmeksi kanavaksi. Koulutus on kaksivaiheinen: ensin vain uusi pää (lr 1e-3), sitten rungon 20 viimeistä kerrosta avataan (lr 1e-5). Augmentaatio jätettiin pois, koska validointi oli ilman sitä parempi (0,725 vs. 0,650) ([T12_malli_c2.ipynb](../notebooks/T12_malli_c2.ipynb)).

## 4. Koulutus ja hyperparametrit

Kaikki mallit käyttävät samaa koulutuskoodia (`src/train.py`, T06): Adam, siemen 42 jokaisessa ajossa, EarlyStopping (`val_loss`, kärsivällisyys 15, parhaat painot palautetaan), ReduceLROnPlateau (kerroin 0,5, kärsivällisyys 5, B:llä 10), ModelCheckpoint ja CSVLogger. Enimmäisepookit: A 100, B 120, C1 200, C2 100 + 100.

Tärkein koulutuksen havainto oli **BatchNormin momentum**. Kerasin oletus 0,99 ei toimi, kun epookissa on vain 8 erää: liukuvat keskiarvot eivät ehdi asettua, ja malli on päättelytilassa lähes arvaustasolla (B:n ensimmäinen versio validoinnissa 0,162, A:n ensimmäinen BatchNorm-viritys 0,210). Momentumilla 0,9 sama B nousi 0,587:ään. Liian vahva dropout (SpatialDropout + 2 × Dropout 0,5) pudotti B:n 0,363:een, joten dropoutia kevennettiin ([T08_malli_b.ipynb](../notebooks/T08_malli_b.ipynb), [T26_vahvempi_a.ipynb](../notebooks/T26_vahvempi_a.ipynb)).

Viritys tehtiin aina validointifoldeilla. B:n ja C1:n validointi ennusti testiä hyvin (B 0,840 → 0,825, C1 0,900 → 0,875, C2 0,715 → 0,722), mikä tukee sitä, ettei viritys ylisovittunut validointiin ([T14_malli_b_5fold.ipynb](../notebooks/T14_malli_b_5fold.ipynb)–[T16_c2_5fold.ipynb](../notebooks/T16_c2_5fold.ipynb)).

## 5. Tulokset ja analyysi

Taulukossa on testitulokset viidestä foldista (keskiarvo ± keskihajonta; 400 testileikettä per malli) ([T13_malli_a_5fold.ipynb](../notebooks/T13_malli_a_5fold.ipynb)–[T16_c2_5fold.ipynb](../notebooks/T16_c2_5fold.ipynb), [T18_vertailu.ipynb](../notebooks/T18_vertailu.ipynb)).

| Malli | Tarkkuus | Makro-F1 |
|---|---|---|
| A | 0,735 ± 0,092 | 0,731 ± 0,089 |
| B | 0,825 ± 0,055 | 0,819 ± 0,061 |
| **C1** | **0,875 ± 0,071** | **0,874 ± 0,071** |
| C2 | 0,722 ± 0,006 | 0,715 ± 0,009 |

![Testitarkkuus](kuvat/T18_tarkkuus.png)

**Tavoitteet** (`scripts/check_project.py`): kaikki täyttyvät virallisilla tuloksilla. A 73,5 % (≥ 70 %), paras malli C1 87,5 % ja makro-F1 0,874 (≥ 85 % ja ≥ 0,85), siirto-oppiminen C1 +14,0 %-yks. A:han (≥ +10). C2 ei täytä siirto-oppimisen tavoitetta (−1,2). A:n tavoite on kuitenkin rajatapaus (luku 6).

**Parittainen vertailu.** Koska mallit ajettiin samoilla foldeilla, vertasimme niitä fold kerrallaan. C1 oli A:ta parempi neljällä foldilla viidestä (ka +0,140, yksi tasan) ja B A:ta kolmella (ka +0,090, kaksi tasan). C1:n etu B:hen on pieni (+0,050; parempi 3/5, tasan 1/5), ja se on hajontaa pienempi. Viidellä foldilla emme tehneet tilastollista testiä ([T18_vertailu.ipynb](../notebooks/T18_vertailu.ipynb)).

**C2** oli heikoin mutta vakain: neljällä foldilla tarkkuus oli täsmälleen 58/80. Se ylisovittui (opetus 0,988, validointi 0,715), ja hienosäätö paransi validointia vain vähän (0,690 → 0,715). Kuvilla esikoulutettu malli ei siirtynyt spektrogrammeihin yhtä hyvin kuin äänellä esikoulutettu YAMNet ([T16_c2_5fold.ipynb](../notebooks/T16_c2_5fold.ipynb)).

**Ablaatio (B).** Ilman augmentaatiota 0,790 ± 0,046, vain aaltomuotoaugmentaatio 0,788 ± 0,036, vain SpecAugment 0,753 ± 0,048 ja molemmat 0,825 ± 0,055. Hyöty tuli vain yhdistelmästä (+3,5 %-yks., parempi 3/5 foldilla), ja SpecAugment yksinään heikensi tulosta. Todennäköinen syy on, että maskit peittävät lyhyistä äänistä tunnistukseen tarvittavan osan (sika 28/40 → 19/40); tätä ei testattu erikseen. Augmentaatio pienensi opetuksen ja validoinnin eroa selvästi (0,171 → 0,009), mutta erot testitarkkuudessa ovat hajontaa pienempiä, joten johtopäätös on suuntaa antava ([T17_ablaatio_b.ipynb](../notebooks/T17_ablaatio_b.ipynb)).

![Confusion matrixit](kuvat/T18_confusion.png)

**Virheanalyysi.** Yleisimmät sekaannukset olivat A:lla hyönteiset → lammas (9/40), B:llä kissa → kukko (8/40), C2:lla lammas → lehmä (8/40) ja C1:llä hyönteiset → lehmä (7/40). 200 leikettä 400:sta meni oikein kaikilla malleilla ja 9 väärin kaikilla; niistä kolme on saman foldin sikaleikkeitä, mikä viittaa epätyypillisiin äänitteisiin. Kanaleike `2-134049-A-6`, jonka lähdeäänitteestä on leikattu myös kukkoleike, meni väärin kaikilla malleilla. Fold 1 oli vaikea vain A:lle (A 0,575, B 0,900, C1 0,887), joten se kertoo A:n epävakaudesta eikä foldin datasta ([T19_virheanalyysi.ipynb](../notebooks/T19_virheanalyysi.ipynb)).

**Kuunneltavat esimerkit.** Alla on leikkeitä, jotka kaikki neljä mallia luokittelivat väärin (ennusteet T19:n taulukosta). Äänitiedostot ovat kansiossa `liitteet/aanet/` (5 s, ESC-50, lisenssi CC BY-NC) ([T19_virheanalyysi.ipynb](../notebooks/T19_virheanalyysi.ipynb)).

| Leike (ääni) | Oikea luokka | A | B | C1 | C2 |
|---|---|---|---|---|---|
| [2-134049-A-6](https://github.com/Kasanen/Elainaanet-CNN/raw/main/report/liitteet/aanet/2-134049-A-6.wav) | kana | kukko | kukko | kukko | koira |
| [5-103416-A-2](https://github.com/Kasanen/Elainaanet-CNN/raw/main/report/liitteet/aanet/5-103416-A-2.wav) | sika | lehmä | lehmä | lehmä | lehmä |
| [5-103420-A-2](https://github.com/Kasanen/Elainaanet-CNN/raw/main/report/liitteet/aanet/5-103420-A-2.wav) | sika | kissa | kissa | kana | lehmä |
| [5-103422-A-2](https://github.com/Kasanen/Elainaanet-CNN/raw/main/report/liitteet/aanet/5-103422-A-2.wav) | sika | kissa | hyönteiset | varis | koira |

Vertailuksi [3-134049-A-1](https://github.com/Kasanen/Elainaanet-CNN/raw/main/report/liitteet/aanet/3-134049-A-1.wav) on kukkoleike samasta lähdeäänitteestä kuin kanaleike `2-134049-A-6`; se on eri foldissa, ja kolme mallia neljästä tunnisti sen oikein (vain B sanoi kissa).

**Hiljaisuus selittää virheitä, erityisesti C1:llä.** C1:n väärin luokitelluissa leikkeissä oli hiljaisuutta keskimäärin 0,37, oikein luokitelluissa 0,17. Max-pooling poimii virheissä 46 % arvoistaan hiljaisista YAMNet-kehyksistä, vaikka niitä on 28 %. Grad-CAM näyttää saman suunnan mallille A: virheissä 20,5 % lämpökartan painosta osuu hiljaisiin kehyksiin, oikeissa 12,2 % ([T19_virheanalyysi.ipynb](../notebooks/T19_virheanalyysi.ipynb)).

![Grad-CAM, malli A](kuvat/T19_gradcam_A.png)

**Oppimiskäyrät**: A ylisovittuu (opetus noin 1,0, validointi noin 0,65), B:n käyrät kulkevat yhdessä ja nousevat vielä 120 epookin rajalla, ja C1 oppii noin 20 epookissa ([T18_vertailu.ipynb](../notebooks/T18_vertailu.ipynb)).

## 6. Haasteet ja epäonnistumiset

- **Ensimmäinen A ja testituloksen nähtyään tehty vahvistus.** Ensimmäinen A (ilman BatchNormia) sai testissä 0,525 ± 0,083, alle oman tavoitteemme. Emme virittäneet sitä testituloksen perusteella, vaan perustimme uuden tehtävän, jossa A vahvistettiin pelkällä validoinnilla. Päätös virittää syntyi kuitenkin testituloksen nähtyä, mikä on heikkous. Lopullisen A:n testitulos (0,735) vastasi validointia (0,725), joten arvio ei näytä optimistiselta ([T26_vahvempi_a.ipynb](../notebooks/T26_vahvempi_a.ipynb)).
- **A:n tulos riippuu ympäristöstä.** Taif ajoi lopullisen A:n rinnakkain toisella koneella (TensorFlow 2.21) samalla koodilla ja siemenellä: 0,688 ± 0,087, heikompi kaikilla viidellä foldilla (ka −4,7 %-yks.). Virallinen tulos on 0,735 (TensorFlow 2.22-rc), mutta **A:n tavoite ≥ 70 % täyttyy vain toisessa ympäristössä, joten se on rajatapaus**. B ja C1 ajettiin samalla koneella kuin rinnakkaisajo; samassa ympäristössä C1 − A on +18,8 %-yks., joten siirto-oppimisen tavoite täyttyy kummallakin A:n tuloksella (`results/T13_a_tf221.csv`, PR #45, issue #44).
- **Ympäristöt.** Lopulliset ajot tehtiin eri koneilla (A TF 2.22-rc CPU, B TF 2.21 CPU, C1 CPU, C2 TF 2.22 GPU). Siemen ei takaa samoja lukuja eri ympäristöissä, eivätkä koulutusajat ole vertailukelpoisia ([T18_vertailu.ipynb](../notebooks/T18_vertailu.ipynb)).
- **BatchNormin momentum** (luku 4) vei yhden viritysajon: ensimmäinen T26-ajo hylättiin ja ajettiin uudelleen ([T26_vahvempi_a.ipynb](../notebooks/T26_vahvempi_a.ipynb)).
- **Muisti.** B:n ajo k = 5 kaatui kolme kertaa muistin loppumiseen, kun koneella oli muita raskaita ohjelmia; ajo onnistui neljännellä yrityksellä ([T14_malli_b_5fold.ipynb](../notebooks/T14_malli_b_5fold.ipynb)).
- **Hitaus CPU:lla.** Augmentaatio lasketaan joka epookilla, joten B:n ajo kesti CPU:lla 16–46 min, KerasTuner-haku 5,6 h ja T26:n viritys 5,9 h ([T11_kerastuner_b.ipynb](../notebooks/T11_kerastuner_b.ipynb), [T14_malli_b_5fold.ipynb](../notebooks/T14_malli_b_5fold.ipynb), [T26_vahvempi_a.ipynb](../notebooks/T26_vahvempi_a.ipynb)).
- **C2** jäi alle odotusten, ja CPU:lla koulutus kesti noin 64 min per foldi, joten lopulliset ajot tehtiin GPU:lla ([T12_malli_c2.ipynb](../notebooks/T12_malli_c2.ipynb), [T16_c2_5fold.ipynb](../notebooks/T16_c2_5fold.ipynb)).
- **Ympäristö ja alusta.** Kehitysympäristöt erosivat toisistaan: Miskan koneella oli TensorFlow 2.22-rc ja Keras 3.16 (dev), eikä se vastannut Colabin versioita, ja Eliaksen piti ratkaista, ajetaanko C2 Colabissa vai omalla koneella (Windows CPU vai WSL2 + GPU). C2:n notebookissa on Colab-asennussolu, mutta lopulliset ajot tehtiin omalla GPU:lla ([T16_c2_5fold.ipynb](../notebooks/T16_c2_5fold.ipynb), [T12_malli_c2.ipynb](../notebooks/T12_malli_c2.ipynb)).
- **Git ja yhteistyö.** Eliaksella `git push` ei aluksi toiminut, koska gitin käyttäjä ja tunnistautuminen puuttuivat (korjattu `git config` ja `gh auth setup-git`, T16). Työnjako muuttui kesken työn: T13 siirtyi Miskalle Taifin suostumuksella ja T26 Taifille Miskan luvalla (`TASKS.md`). Työnjako ja päätökset käsiteltiin issuessa #44 (`TASKS.md`, issue #44) ([T16_c2_5fold.ipynb](../notebooks/T16_c2_5fold.ipynb), [T13_malli_a_5fold.ipynb](../notebooks/T13_malli_a_5fold.ipynb), [T26_vahvempi_a.ipynb](../notebooks/T26_vahvempi_a.ipynb)).
- **Suunnitelman ja datan epäselvyydet.** `PLAN.md` kertoi virheellisesti "kaksi foldia", mikä korjattiin kolmeen opetusfoldiin, ja kana- ja kukkoluokan lähdeäänitteistä jouduttiin päättämään ryhmässä (T02/T03) ([T03_eda.ipynb](../notebooks/T03_eda.ipynb)).

## 7. Johtopäätökset ja jatkokehitys

Äänelle esikoulutettu malli (C1) oli paras (87,5 %), vaikka siinä on vain 10 250 koulutettavaa parametria ja koulutus kestää sekunteja. Regularisointi ja augmentaatio nostivat saman CNN-rungon 73,5 %:sta 82,5 %:iin. Kuville esikoulutettu EfficientNetB0 (C2) jäi A:n tasolle, joten esikoulutuksen aineistolla oli tässä suuri merkitys. Erot C1:n ja B:n välillä ovat pieniä suhteessa foldien väliseen hajontaan.

**Jatkokehitys:**
1. **Hiljaisten kehysten pudotus ennen C1:n max-poolingia**, koska hiljaisuus oli C1:n tärkein virhelähde ([T19_virheanalyysi.ipynb](../notebooks/T19_virheanalyysi.ipynb)).
2. **Äänelle esikoulutettu CNN** C2:n tilalle (ImageNet-painot eivät siirtyneet hyvin).
3. **B:n ja C1:n yhdistelmä:** mallit tekivät eri virheitä (vain C1 oikein 51 leikkeessä, vain B 31:ssä; T15) ([T15_c1_5fold.ipynb](../notebooks/T15_c1_5fold.ipynb)).
4. **Toistettavuus:** kiinteä ympäristö (sama TensorFlow-versio kaikille) ja useampi siemen, jotta ympäristön ja satunnaisuuden vaikutus voidaan erottaa mallien eroista.

## 8. Työnjako ja opitut asiat

Työ jaettiin tehtäviin (`TASKS.md`), jotka jokainen varasi itselleen ja vei mainiin pull requestilla. Git-historia ja `ottaja`-kentät näyttävät tekijät.

| Jäsen | Tehtävät |
|---|---|
| Elias | Repo, työnkulku ja Drive (T01), C2:n 5-fold-ajot GPU:lla ja niiden analyysi (T16), notebookien HTML-versiot ja uudelleenkoulutusohje (T27) |
| Miska | Data ja jako (T02, T03), esikäsittely (T04), koulutuskoodi (T06), malli A (T07, T13), YAMNet ja C1 (T09, T10), vertailu, virheanalyysi ja demo (T18–T20), AI-dokumentointi (T22), tarkistusskripti (T25), raportin kokoaminen (T21) |
| Taif | Malli B (T08), KerasTuner (T11), B:n ja C1:n 5-fold-ajot (T14, T15), ablaatio (T17), vahvempi A (T26) |
| Veijo | Augmentaatio ja PyDataset (T05), malli C2 (T12), suunnitelma ja työnkulun seuraaminen |

Esitys (T23): Miska on tehnyt diapakan (`report/esitys.pdf`), jossa on mm. Grad-CAM-kuva kolmesta esimerkistä. Palautuksen viimeistely (T24): notebookien HTML-versiot ja README:n uudelleenkoulutusohje tehtiin T27:ssä (Elias), ja Miska tarkistaa palautettavat T24:ssä.

**Opitut asiat:**
- **Elias:** Opin, että kuvilla esikoulutettu EfficientNetB0 ei siirry spektrogrammeihin automaattisesti: C2 ylisovittui (opetus 0,988, validointi 0,715) ja jäi selvästi C1:stä, vaikka hienosäätö oli tehty huolella. Opin myös, että laskenta-alusta ratkaisee työn aikataulun, sillä CPU:lla yksi C2-foldi kesti noin 64 min, joten lopulliset ajot piti siirtää GPU:lle. Lisäksi opin, että ajon oikeellisuus pitää tarkistaa erikseen (datajako, normalisointi, siemen, callbackit ja testin kertakäyttö), eikä pelkkä hyvältä näyttävä tulos riitä. Repon ja työnkulun pystytys (T01) näytti, että yhteinen rakenne ja selkeät säännöt helpottavat neljän ihmisen työtä.
- **Miska:** Opin, että datavuodon estäminen on rakennettava jakoon ja esikäsittelyyn alusta asti, ja että suurin houkutus tulee vasta, kun testitulos jää alle tavoitteen: mallia A ei saanut virittää testin perusteella, vaan vahvistus piti tehdä validoinnilla ja kertoa avoimesti. Yllätyin siitä, kuinka herkkä tulos oli ympäristölle ja pienille yksityiskohdille, kuten BatchNormin momentumille ja TensorFlow-versiolle. Opin myös, että äänelle esikoulutettu malli voitti selvästi kuvilla esikoulutetun, ja että virheanalyysi ja Grad-CAM paljastivat hiljaisuuden virhelähteeksi, jota pelkkä tarkkuus ei näyttänyt.
- **Taif:** Opin, että yhden foldin tulos voi johtaa harhaan: KerasTunerin paras asetus vaihtui, kun ajoja oli viisi, ja foldien välinen vaihtelu oli usein mallien välisiä eroja suurempi. Yllätyin siitä, että BatchNormin oletusasetus esti mallia oppimasta pienellä datalla, ja että augmentaatio vähensi ylisovittumista selvästi, vaikka tarkkuus nousi vain vähän. Opin myös, että datavuodon välttäminen vaatii kurinalaisuutta: asetukset lukitaan ennen testiä, vaikka tulos houkuttelisi jatkamaan.
- **Veijo:** Ymmärsin augmentaation virheet ja tärkeyden malleissa, jotka käsittelevät ääniä. Opin seuraamaan projektin kulkua ja yhteistyön tärkeyden. Ääntä pitää kuunnella, ei vain mitata. Yhden foldin tulos oli epävarmaa ja siksi 5-foldin ajot olivat tarpeellisia. Merkittävin asia, jonka opin projektia tehdessä: C2 ei hyötynyt siirto-oppimisesta, vaikka C1 hyötyi. EfficientNetB0 esikoulutettu malli ei auttanut tarkkuuteen.

## Liitteet

**Notebookit lähteinä.** Raportin väitteet perustuvat alla oleviin notebookeihin (`notebooks/`, linkit avaavat `.ipynb`-tiedoston, ja valmiit `.html`-versiot ovat samassa kansiossa). Pääasialliset ovat T18 ja T19.

| Raportin kohta | Notebook |
|---|---|
| 2. Data ja esikäsittely, EDA | [T03_eda.ipynb](../notebooks/T03_eda.ipynb) |
| 3. Malli A ja sen vahvistus | [T07_malli_a.ipynb](../notebooks/T07_malli_a.ipynb), [T26_vahvempi_a.ipynb](../notebooks/T26_vahvempi_a.ipynb) |
| 3. Malli B ja KerasTuner | [T08_malli_b.ipynb](../notebooks/T08_malli_b.ipynb), [T11_kerastuner_b.ipynb](../notebooks/T11_kerastuner_b.ipynb) |
| 3. Malli C1 (YAMNet) | [T09_yamnet.ipynb](../notebooks/T09_yamnet.ipynb), [T10_c1.ipynb](../notebooks/T10_c1.ipynb) |
| 3. Malli C2 (EfficientNetB0) | [T12_malli_c2.ipynb](../notebooks/T12_malli_c2.ipynb) |
| 5. 5-fold-tulokset: A, B, C1, C2 | [T13_malli_a_5fold.ipynb](../notebooks/T13_malli_a_5fold.ipynb), [T14_malli_b_5fold.ipynb](../notebooks/T14_malli_b_5fold.ipynb), [T15_c1_5fold.ipynb](../notebooks/T15_c1_5fold.ipynb), [T16_c2_5fold.ipynb](../notebooks/T16_c2_5fold.ipynb) |
| 5. Ablaatio (B) | [T17_ablaatio_b.ipynb](../notebooks/T17_ablaatio_b.ipynb) |
| 5. Vertailutaulukot, confusion matrixit, oppimiskäyrät | [T18_vertailu.ipynb](../notebooks/T18_vertailu.ipynb) |
| 5. Virheanalyysi ja Grad-CAM | [T19_virheanalyysi.ipynb](../notebooks/T19_virheanalyysi.ipynb) |

**Muut liitteet ja lähteet**
- Koodi: `src/` (`data.py`, `augment.py`, `models.py`, `train.py`), tulokset `results/*.json`, suunnitelma `PLAN.md`, tehtävät `TASKS.md`
- Data: [ESC-50](https://github.com/karolpiczak/ESC-50); lataus ja uudelleenkoulutus: `README.md`
- Esikoulutetut mallit: [YAMNet (TensorFlow Hub)](https://tfhub.dev/google/yamnet/1), EfficientNetB0 (Keras Applications, ImageNet-painot)
- Demo: `python demo/app.py` (T20)
- Esitys: `report/esitys.pdf`
