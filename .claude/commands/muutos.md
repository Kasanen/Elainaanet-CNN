---
description: Lisää uusi tehtävä ja haara, kun jotain pitää muuttaa, ja arvioi vaikuttaako se muiden työhön
argument-hint: "[oma nimi], esim. Veijo"
---

Auta käyttäjää tekemään muutos projektiin: lisää `TASKS.md`:hen uusi tehtävä ja arvioi, mihin muutos vaikuttaa. Argumentit: `$ARGUMENTS`. Jos tässä on nimi (Elias, Miska, Veijo tai Taif, kirjainkoolla ei väliä), käytä sitä äläkä kysy nimeä uudelleen. Jos nimi on muu, kerro se ja kysy oikea nimi. Jos nimeä ei ole eikä se ilmene istunnosta, kysy se.

Tämä komento ei toteuta itse muutosta, vaan kirjaa sen tehtäväksi, varaa sen käyttäjälle ja luo sille haaran (kuten `/varaa`) sekä kertoo seuraukset. Työ tehdään haarassa, ja kun se on valmis, käyttäjä ajaa `/valmis`, joka avaa PR:n. Tämä komento ei avaa PR:ää. Älä muokkaa muiden `työn alla` -tehtäviä, älä muuta tehtävien numeroita äläkä muuta `PLAN.md`:n tavoitteita, rajausta tai kynnyksiä itse (`CLAUDE.md` kohdat 6 ja 10).

## 1. Selvitä tila
1. Aja `git status --short`. Jos työpuussa on commitoimattomia muutoksia, pysähdy ja pyydä käyttäjää commitoimaan tai tallentamaan ne ensin (stash).
2. Aja `git switch main`, `git pull`, `git log -10 --oneline` ja `gh pr list`. Jos jokin epäonnistuu, kerro se äläkä arvaa.
3. Lue `TASKS.md` ja `PLAN.md`. Aja `python scripts/check_project.py`, jos tiedosto on olemassa, ja katso, mitkä `results/`-tiedostot ovat jo olemassa.

## 2. Kysy, mitä muutetaan
Kysy käyttäjältä ensin, **mitä halutaan muuttaa tai lisätä** (esimerkiksi uusi ominaisuus, korjaus, uusi kokeilu tai muutos jaettuun koodiin), ja odota vastausta. Älä arvioi vaikutuksia ennen kuin vastaus on saatu. Jos vastaus on epäselvä, kysy tarkentavat kysymykset: mitä tiedostoja se koskee, ketä se koskee ja onko se pakollinen palautukseen.

## 3. Arvioi vaikutukset
Käy läpi ja raportoi tiiviisti suomeksi. Ole konkreettinen ja nimeä tehtävät (`T01`...) ja ottajat. Älä arvaa: jos et tiedä, sano se.

1. **Mitä muutos koskee:** mitkä tiedostot (`src/data.py`, `src/augment.py`, `src/models.py`, notebookit, `results/`).
2. **Riippuvuudet ylöspäin:** mitkä tehtävät pitää olla `valmis`, ennen kuin muutoksen voi tehdä (uuden tehtävän `vaatii`).
3. **Riippuvuudet alaspäin:** mitkä tehtävät `vaatii`-ketjussa (myös epäsuorasti) käyttävät muutettavaa. Lista tilan mukaan:
   - `valmis`: pitääkö tehtävä tehdä tai ajaa uudelleen? Ovatko vanhat `results/*.json`-tulokset vielä päteviä, vai pitääkö ne laskea uudelleen? (Esimerkiksi muutos `src/data.py`:hen tai esikäsittelyyn mitätöi kaikkien mallien tulokset.)
   - `työn alla`: kenen tehtävä on ja täytyykö hänelle kertoa. Älä muokkaa hänen tehtäväänsä.
   - `vapaa`: muuttuuko sen `vaatii`-lista tai sisältö.
3b. **Muiden avoimet haarat (varoitus kesken olevalle työlle):** aja `git fetch --all --prune`, listaa muut kuin `main`- ja omat haarat (`git branch -r`) ja `gh pr list`. Jokaiselle muulle haaralle selvitä muuttamansa tiedostot (`git diff --name-only origin/main...origin/<haara>`) ja ottaja `TASKS.md`:stä (tehtävän numero haaran nimessä). Vertaa niitä tiedostoihin, joita uusi muutos koskee. Jos sama tiedosto on molemmissa, tai muutos koskee jaettua tiedostoa (`src/data.py`, `src/augment.py`, `src/models.py`, `src/train.py`), jota jokin toinen haara käyttää, raportoi: `VAROITUS: <haara> (<ottaja>) koskee samoja tiedostoja / käyttää muutettavaa rajapintaa`. Ehdota, mitä ottajalle pitää kertoa (esim. "päivitä haara muutoksen jälkeen: `git merge origin/main`") ja missä järjestyksessä muutokset kannattaa yhdistää. Älä muokkaa heidän haaraansa. Jos et voi päätellä vaikutusta diffistä, sano se.
4. **Tulosten vertailukelpoisuus:** säilyvätkö samat foldit, sama esikäsittely ja siemen 42 kaikilla malleilla? Syntyykö datavuodon riski?
5. **Aikataulu:** mahtuuko työ ennen seuraavaa takarajaa (tarkista tämän päivän päivämäärä ja vaiheiden takarajat) ja koodin jäädytys su 6.12. Jos ei mahdu, sano se suoraan.
6. **PLAN.md:** muuttuuko tavoite, rajaus, kynnys, valmiin määritelmä tai arvosana 5 -tarkistuslista? Jos muuttuu, **ehdota** muutoslokiriviä käyttäjälle. Kirjaa se vasta, kun ryhmä on päättänyt (päättäjä-sarake).
7. **Päätös ryhmälle:** onko muutos suunnitelman ulkopuolella (uusi datasetti, malli, kirjasto tai kehys)? Silloin kerro, että ryhmän pitää päättää siitä ensin (`PLAN.md`, rajaus), äläkä lisää tehtävää ennen sitä.
8. **Johtopäätös:** yksi virke: vaikuttaako muutos muiden tekemiseen (ei / vähän / paljon) ja keneen.

## 4. Ehdota uusi tehtävä ja kysy vahvistus
Kirjoita käyttäjälle valmis ehdotus tehtävästä ennen kuin muokkaat mitään:
- **Numero:** seuraava vapaa (suurin nykyinen numero + 1, esim. T26). Älä muuta olemassa olevia numeroita.
- **Kuvaus:** yksi tiivis lause samaan tapaan kuin muissa tehtävissä.
- **vaatii:** vain pakolliset edeltäjät.
- **takaraja:** realistinen, ja ennen kuin tehtävää tarvitsevat tehtävät erääntyvät.
- **ottaja ja tila:** kysy, tekeekö käyttäjä tehtävän itse. Jos kyllä: `ottaja: <Nimi>` ja `tila: työn alla`. Jos ei: `ottaja: –` ja `tila: vapaa`, jolloin haaraa ei luoda ja joku muu varaa sen komennolla `/varaa`.
- **Vaihe:** mihin vaiheeseen rivi lisätään (osion loppuun, `TASKS.md` ohje 5).
- Jos muutos pakottaa toisen tehtävän tekemään uudelleen, ehdota **uutta** tehtävää uudelleenajolle. Älä avaa valmista tehtävää uudelleen äläkä muuta sen riviä.

Kysy: "Lisätäänkö tämä tehtävä?" ja odota vahvistusta. Jos käyttäjä haluaa muutoksia, tee ne ensin.

## 5. Lisää tehtävä ja luo haara
Tämä on, `/varaa`-komennon tapaan, ainoa tilanne, jossa saa pushata suoraan `mainiin`: pelkkä uusi tehtävärivi omana pienenä commitina. Kaikki muu työ tehdään haarassa ja viedään PR:llä.

Vahvistuksen jälkeen:
1. Aja `git switch main` ja `git pull`. Jos pull epäonnistuu, kerro virhe äläkä arvaa. Tarkista, ettei uusi numero ole ehtinyt tulla muulle käyttöön.
2. Lisää `TASKS.md`:hen vain uusi rivi vaiheen loppuun muodossa:
   ```
   - [ ] **Txx** <kuvaus>
     - vaatii: <tehtävät> · takaraja: <päivä> · ottaja: <Nimi tai –> · tila: <työn alla tai vapaa>
   ```
   Älä koske muihin riveihin, numerointiin tai muiden ruutuihin.
3. Commitoi vain `TASKS.md` viestillä `Lisää Txx: <lyhyt kuvaus>` (jos käyttäjä ottaa tehtävän itse: `Lisää ja varaa Txx: <Nimi>`) ja viimeiselle riville Co-Authored-By-attribuutio. Pushaa `mainiin` (`git push origin main`). Jos push hylätään, aja `git pull --rebase`, tarkista numeron vapaus ja yritä uudelleen. Jos tunnistautuminen epäonnistuu (https-remote), käytä `git -c credential.helper='!gh auth git-credential' push origin main`.
4. Jos käyttäjä ottaa tehtävän itse: muodosta haaran nimi (tehtävän numero + 1–3 sanan lyhyt nimi, pienillä kirjaimilla, ilman ääkkösiä ja välilyöntejä, esim. `T26-augmentaatio`), aja `git switch -c <haara>` ja `git push -u origin <haara>`.
5. Älä kirjaa AI-lokiin tässä. Rivi tulee omaan lokiin komennolla `/valmis`, kun työ on tehty. Muistuta kuitenkin käyttäjää kirjaamaan tekoälyn käyttö heti, kun hän alkaa käyttää sitä työhön.
6. Älä avaa PR:ää.

## 6. Lopuksi
Kerro lyhyesti suomeksi:
- mikä tehtävä lisättiin (numero, vaatii, takaraja, ottaja) ja mikä haara luotiin,
- keneen muutos vaikuttaa ja mitä heille pitää kertoa,
- mitä `PLAN.md`:n muutoksia ehdotetaan ryhmälle päätettäväksi,
- mitä tiedostoja tehtävä koskee ja mitkä säännöt koskevat sitä (ei datavuotoa, siemen 42, samat foldit, tulokset `results/{malli}_fold{k}.json`).

Muistuta:
- Kun työ on valmis, aja `/valmis`. Se päivittää `tila: valmis`, `[x]` ja AI-lokin ja avaa PR:n. Kerro, tarvitseeko PR katselmoinnin (`src/data.py`, `src/augment.py`).
- Tehtävä ei ole valmis ennen kuin PR on yhdistetty `mainiin`. Muut näkevät työn vasta sitten.

Älä aloita tehtävän varsinaista työtä, ennen kuin käyttäjä pyytää. Älä keksi tuloksia, lukuja tai lähteitä.
