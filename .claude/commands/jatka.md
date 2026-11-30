---
description: Kerro mihin projektissa on jääty ja anna konkreettiset ohjeet, miten jatketaan
argument-hint: "[oma nimi: Elias, Miska, Veijo tai Taif]"
---

Auta käyttäjää jatkamaan projektia siitä, mihin se jäi. Tämä komento on vain lukeva: älä varaa tehtävää, muokkaa tiedostoja äläkä commitoi, ennen kuin käyttäjä vahvistaa.

Käyttäjän antama nimi: `$ARGUMENTS`. Jos tässä on nimi (Elias, Miska, Veijo tai Taif, kirjainkoolla ei väliä), käytä sitä äläkä kysy nimeä uudelleen. Jos nimi on muu kuin nämä neljä, kerro se ja kysy oikea nimi.

## 1. Selvitä tila
1. Aja `git pull`, `git log -10 --oneline`, `git branch --show-current`, `git branch -a` ja `gh pr list`. Jos jokin epäonnistuu, kerro se äläkä arvaa.
2. Lue `CLAUDE.md`, `TASKS.md` ja `PLAN.md`.
3. **Haaran ajantasaisuus ja varoitukset** (vain lukevia komentoja, älä yhdistä mitään). Tee tämä, kun olet muussa haarassa kuin `main`, ja myös käyttäjän oman tehtävähaaran osalta, vaikka olisit `mainissa`:
   1. Aja `git fetch --all --prune`.
   2. Montako committia haara on mainin takana ja edellä: `git rev-list --left-right --count origin/main...HEAD` (vasen luku = takana, oikea = edellä).
   3. Jos haara on jäljessä: listaa mainiin tulleet commitit (`git log --oneline HEAD..origin/main`) ja muuttuneet tiedostot (`git diff --name-only $(git merge-base HEAD origin/main) origin/main`).
   4. Vertaa niitä haaran omiin muutoksiin (`git diff --name-only origin/main...HEAD`). Jos sama tiedosto on muuttunut molemmissa, varoita siitä erikseen.
   5. Konfliktitarkistus ilman yhdistämistä: `git merge-tree --write-tree HEAD origin/main`. Jos paluukoodi ei ole 0, listaa konfliktitiedostot. Jos komento ei ole käytettävissä, sano se äläkä arvaa.
   6. Jaetut tiedostot (`src/data.py`, `src/augment.py`, `src/models.py`, `src/train.py`) vaikuttavat kaikkiin malleihin. Jos main on muuttanut niitä, kerro erikseen **mitä rajapintaa muutos koskee** (esim. funktion nimi tai parametrit) lukemalla diffistä, ja että oma koodi voi rikkoutua, vaikka konfliktia ei ole.
   7. Näytä tulos näin:
      - `VAROITUS`: main on edennyt ja koskee samoja tiedostoja tai jaettuja tiedostoja, tai konflikti löytyi. Kerro tiedostot ja suositus.
      - `HUOM`: haara on jäljessä, mutta muutokset eivät osu omiin tiedostoihin.
      - `OK`: haara on ajan tasalla.
      Ehdota komento `git merge origin/main` omassa haarassa. Älä aja sitä ilman käyttäjän pyyntöä.
   8. Jos käyttäjän oma haara on `T..`-haara ja käyttäjä on jollain toisella haaralla (esim. `main`), neuvo vaihtamaan omaan haaraan (`git switch <haara>`).
4. Nimi: käytä komennon argumenttia, jos se on annettu. Muuten kysy käyttäjän nimi (Elias, Miska, Veijo tai Taif), ellei se ilmene muualta. Git-käyttäjänimi ei kerro sitä. Käytä nimeä `ottaja`-kentässä ja AI-lokissa, ja kerro raportissa, mitkä `työn alla` -tehtävät ovat käyttäjän omia.

## 2. Kerro mihin on jääty
Raportoi suomeksi tiiviisti:
- **Edistyminen:** montako tehtävää `[x]` kaikista, nykyinen vaihe ja sen takaraja suhteessa tämän päivän päivämäärään.
- **Viimeisin työ:** mitä viimeiset commitit ja yhdistetyt PR:t tekivät, ja mikä tehtävä niistä valmistui.
- **Työn alla:** `työn alla` -tehtävät ja ottajat. Jos käyttäjällä on oma keskeneräinen tehtävä, kerro sen haara ja avoin PR, ja ehdota jatkamaan siitä.
- **Muistutus PR:stä:** jos käyttäjän haarassa on pushaamattomia tai commitoimattomia muutoksia, haara on pushattu mutta PR puuttuu (`gh pr list --head <haara>`), tai käyttäjän PR on auki yhdistämättä, muistuta siitä selvästi ja kerro seuraava askel: pushaa haara, avaa PR (`gh pr create --base main`) ja yhdistä se itse. Älä avaa tai yhdistä PR:ää ilman käyttäjän pyyntöä. Muistuta myös, että työ ei ole `main`issa ennen kuin PR on yhdistetty, joten muut eivät näe sitä.
- **Myöhässä tai jumissa:** `työn alla` -tehtävät, joiden takaraja on ohi, ja avoimet PR:t, jotka odottavat yhdistämistä.
- **Tarkistus:** aja `python scripts/check_project.py`, jos tiedosto on olemassa. Jos sitä ei ole (tehtävä T25), sano se äläkä väitä tarkistusta tehdyksi.

## 3. Ehdota seuraava tehtävä
Valitse ylin rivi, jonka `tila` on `vapaa` ja jonka `vaatii`-tehtävät ovat kaikki `valmis`. Jos käyttäjällä on jo keskeneräinen tehtävä, ehdota sitä ensin. Kerro tehtävän numero, kuvaus, takaraja ja mitä se avaa muille.

## 4. Anna ohjeet, miten jatketaan
Kirjoita valitulle tehtävälle valmis lista, jossa komennot on täytetty tehtävän numerolla ja lyhyellä nimellä (esim. `T02-data`):
1. Varaus ja haara: kehota käyttäjää antamaan komento `/varaa T02 <Nimi>` (täytä tehtävän numero ja käyttäjän nimi). Se kirjoittaa `ottaja`-kenttään nimen, vaihtaa `tila: työn alla`, pushaa varauksen `mainiin` omana pienenä commitina ja luo haaran (esim. `T02-data`). Älä neuvo tekemään varausta käsin.
2. Työ: kerro, mitä tehtävä vaatii ja missä tiedostoissa se tehdään (`src/`, notebookit, `results/`).
3. Muistuta säännöt, jotka koskevat tätä tehtävää (ei datavuotoa, siemen 42, samat foldit, tulokset `results/{malli}_fold{k}.json`).
4. Valmis: aja `/valmis`. Se tekee PR:n mainiin, jossa `tila: valmis`, `[x]` ja rivi omaan AI-lokiin (`logs/<nimi>.md`). Kerro, tarvitseeko PR katselmoinnin (`src/data.py`, `src/augment.py`).
5. Muistuta lopuksi: tehtävä ei ole valmis ennen kuin PR on yhdistetty `mainiin`. Älä unohda PR:ää työn päätteeksi.

## 5. Lopuksi
Älä keksi tuloksia, lukuja tai lähteitä, äläkä väitä tavoitteen täyttyneen ilman skriptiä ja tulostiedostoja. Kysy, aloitetaanko ehdotettu tehtävä, ja muistuta, että varaus tehdään komennolla `/varaa <tehtävä> <Nimi>` (`CLAUDE.md` kohta 4). Älä varaa tehtävää tämän komennon sisällä.
