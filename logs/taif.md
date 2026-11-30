# AI-loki: Taif

Kirjaa tähän jokainen tekoälyn käyttökerta heti, kun käytät sitä. Kurssi vaatii tarkan kirjauksen. Tämän tiedoston muokkaa vain Taif, joten tiedosto ei aiheuta konflikteja muiden kanssa.

| Päivä | Kuka | Tehtävä | Työkalu | Mitä pyydettiin | Mitä käytettiin ja muutettiin |
| --- | --- | --- | --- | --- | --- |
| 30.11.2026 | Taif | – (perehdytys) | Claude Code (Opus 5.5) | Projektin tutkiminen ja käyttöohjeet arabiaksi: tila, rakenne, säännöt, työnkulku | Selitys käytettiin perehdytykseen. Tiedostoja ei muutettu |
| 30.11.2026 | Taif | – (ympäristö) | Claude Code (Opus 5.5) | Koneen asennus: Python 3.12 -venv, `requirements.txt`, ESC-50:n lataus, `gh`-kirjautuminen | Claude loi `.venv`:n ja asensi paketit. `tensorflow-hub` vaati `setuptools<81` (`pkg_resources`). Data ladattiin ja `build_cache` sekä `fold_arrays(df, 1)` testattiin. Repon tiedostoja ei muutettu |
| 30.11.2026 | Taif | T08 | Claude Code (Opus 5.5) | Varaus `/varaa T08 Taif` | Claude varasi T08:n `TASKS.md`:hen ja loi haaran `T08-malli-b` |
| 30.11.2026 | Taif | T08 | Claude Code (Opus 5.5) | A:n ja B:n eron selitys ja `build_b`-funktio | Claude selitti BatchNormin, Dropoutin, L2:n ja augmentaation ja kirjoitti `build_b`:n `src/models.py`:n loppuun (A:n runko + BatchNorm, SpatialDropout2D, Dropout, L2, mixup-häviö). Savutesti: malli rakentuu ja oppii 1 epookin 32 leikkeellä ilman mixupia ja mixupin kanssa. Taif hyväksyi koodin |
| 30.11.2026 | Taif | T08 | Claude Code (Opus 5.5) | Ajonotebook mallille B | Claude kirjoitti `notebooks/T08_malli_b.ipynb`:n T07:n mallin mukaan (augmentaation tarkistuskuva, koulutus k = 1, vertailu A:han `T07_a_validointi.csv`:stä, valinnainen 5 ajon validointi). Notebook testattiin 2 epookilla (toimii, noin 15–20 s/epookki CPU:lla). Varsinaista ajoa ei vielä tehty, havainnot täytetään ajon jälkeen |
