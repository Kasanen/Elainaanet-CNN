# Tekoälyn käytön dokumentointi

> **LUONNOS (T22, Miska, 3.12.2026).** Perustuu ryhmän AI-lokeihin (`logs/*.md`) 3.12. tilanteessa. Ryhmän pitää tarkistaa ja täydentää teksti ennen palautusta, ja luvut päivitetään, kun liite generoidaan viimeisen kerran (`python scripts/ai_appendix.py`). Hakasulkeissa olevat kohdat ovat avoimia.

## Työkalut ja kirjaustapa

Ryhmä käytti koko projektin ajan Anthropicin Claudea koodausavustajana (Claude Code, mallit Opus 5.5 ja Sonnet 5.5). Jokainen jäsen käytti omaa istuntoaan, ja jokainen käyttökerta kirjattiin heti jäsenen omaan lokiin `logs/<nimi>.md` sarakkeilla päivä, tehtävä, työkalu, mitä pyydettiin ja mitä käytettiin tai muutettiin. Liite [Tekoälyn käyttö](liitteet/ai_kaytto.md) on koottu näistä lokeista skriptillä `scripts/ai_appendix.py` muuttamatta rivejä. 3.12. mennessä kirjauksia oli 72 (Elias 2, Miska 28, Taif 28, Veijo 14). [Päivitä luvut lopullisesta liitteestä.]

Projektin säännöt tekoälylle kirjattiin tiedostoon `CLAUDE.md`, jonka Claude lukee jokaisen istunnon alussa: ei datavuotoa, siemen 42, samat foldit kaikille malleille, logiikka jaettuihin moduuleihin, ei keksittyjä tuloksia, ja `PLAN.md`:n tavoitteita saa muuttaa vain ryhmän päätöksellä. Toistuvat työvaiheet (tehtävän varaus, valmiiksi merkitseminen, tilannekatsaus ja muutoksen vaikutusarvio) tehtiin Clauden kanssa kirjoitetuilla komennoilla `/varaa`, `/valmis`, `/jatka` ja `/muutos`.

## Mihin tekoälyä käytettiin

- **Projektin rakenne ja työnkulku:** dokumentaation vertailu tehtävänantoon, git-työnkulku (varaus, haara per tehtävä, pull request) ja edellä mainitut komennot (Veijo, Elias).
- **Koodi:** datan lataus ja fold-jako (`src/data.py`), augmentaatiot (`src/augment.py`), mallit A, B, C1 ja C2 (`src/models.py`, `src/yamnet.py`), yhteinen koulutus- ja tallennuskoodi (`src/train.py`), KerasTuner-haku (`src/tuning.py`) sekä tarkistus- ja liiteskriptit (`scripts/`). Jokainen funktio savutestattiin ennen käyttöä, ja jäsen vahvisti ennen PR:ää osaavansa selittää koodin. Claude selitti koodin riveittäin pyydettäessä.
- **Ajot ja vianetsintä:** osa koulutusajoista ajettiin Clauden kautta paikallisesti tai Colabissa. Claude luki tulostiedostot ja kirjoitti notebookien havainnot ajojen todellisista luvuista.
- **Dokumentaatio:** README, notebookien selitykset, PR-kuvaukset, AI-liite ja tämä luku.

## Miten käyttöä valvottiin

- **Tulokset ovat ajettuja, eivät tekoälyn tuottamia.** Kaikki raportin luvut tulevat tiedostoista `results/*.json` ja `results/*.csv`, ja `scripts/check_project.py` laskee tavoitteiden täyttymisen niistä.
- **Datavuodon esto oli myös tekoälyn sääntö.** Viritys tehtiin vain validointifoldilla, ja testifoldi arvioitiin kerran lopullisessa ajossa. Kun mallin A ensimmäinen testitulos (52,5 %) jäi alle ryhmän oman tavoitteen ja Claudea pyydettiin "saavuttamaan tavoite", se kieltäytyi virittämästä mallia testituloksen perusteella ja ehdotti vaihtoehtoja. Ryhmä valitsi uuden tehtävän (T26), jossa A:ta vahvistetaan vain validoinnilla, ja muutos raportoidaan avoimesti.
- **Muutokset jaettuun koodiin** (`src/data.py`, `src/augment.py`) katselmoi toinen jäsen.
- **Ryhmän päätökset** (esim. augmentaation siirto aaltomuotoon opettajan vinkin perusteella) kirjattiin `PLAN.md`:n muutoslokiin päättäjän kanssa.

## Havaitut virheet ja rajoitukset

- **BatchNormin oletusasetus.** Clauden ensimmäinen BatchNorm-versio käytti Kerasin oletusmomentumia 0,99. Kun opetusdatassa on vain noin 8 erää per epookki, liukuvat keskiarvot eivät ehtineet asettua, ja malli toimi validoinnissa lähes arvaustasolla (mallin A virityksessä 0,210, mallin B ensimmäisessä ajossa 0,175). Virhe löytyi vertaamalla tarkkuutta koulutus- ja päättelytilassa, ja korjaus (momentum 0,9) nosti validointitarkkuuden ajossa k = 1 noin 0,59:ään (A 0,588; B ilman dropoutia 0,587). Ensimmäinen viritysajo hylättiin ja ajettiin uudelleen.
- **Ympäristöt.** Osa ajoista tehtiin paikallisesti (TensorFlow 2.22.0-rc1, CPU) ja osa Colabissa, ja yksi lopullinen ajo kaatui muistin loppumiseen ja ajettiin uudelleen. [Täydennä lopulliset ympäristöt mallikohtaisesti T18:ssa.]
- **Itsenäisesti tehdyt tehtävät.** Osassa tehtävistä jäsen antoi Claudelle luvan viedä tehtävän loppuun ja yhdistää PR:n itse (lokissa merkintä "itsenäisesti"). Näissä jäsenen pitää jälkikäteen tarkistaa tulokset ja pystyä selittämään koodi. [Ryhmä vahvistaa, että tämä on tehty.]
- **Tekoälyn ehdotukset vaativat tarkistusta.** Lokeissa on kohtia, joissa Clauden ensimmäinen ratkaisu ei toiminut (esim. tulosteen suodatin piilotti ajon edistymisen, kuvaajan tekstit menivät päällekkäin, `np.roll`-aikasiirto katkaisi äänen) ja se korjattiin tarkistuksen jälkeen.

## Yhteenveto

Tekoäly nopeutti koodin kirjoittamista, vianetsintää ja dokumentointia, mutta ryhmä teki tavoitteita, malleja ja rajausta koskevat päätökset, ja kaikki raportin luvut on laskettu ajetuista tulostiedostoista. Tarkka käyttö on liitteessä [Tekoälyn käyttö](liitteet/ai_kaytto.md).
