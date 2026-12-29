# elprisprognos

Prognos för spotpriset i elområde SE3, timme för timme, sex dygn bortom de priser som redan är kända. **Beta.**

Resultatet ligger i grenen [`prognos`](../../tree/prognos):

- `prognos.json`: den senaste prognosen. `p` = troligast, `lo`–`hi` = troligt spann (80 %). Öre/kWh, spotpris exkl. moms, svensk tid.
  `vecka` är veckoprognosen i ord: rubrik, orsaker, väder dag för dag, veckosnittets spann och hur tidigare veckor har gått. `{e:25}` i texten är en skillnad i öre.
- `logg.csv`: varje dygns första prognos, sparad i förväg och aldrig ändrad. Den används till facit.

## Så fungerar det

1. `hamta.py` hämtar öppna data: väderprognoser för ett trettiotal platser i norra Europa och spotpriser för SE3 och grannområden.
   `umm.py` hämtar Nord Pools öppna marknadsmeddelanden om stopp i kärnkraften, med publiceringstid, så att modellen bara vet det som var känt.
2. `modell.py` väger ihop tre modeller (två trädmodeller och en linjär) efter hur de har träffat de senaste tre veckorna. De tränas på väderprognoserna *som de såg ut 1–7 dygn i förväg*, inte på det väder som blev.
3. `prognos.py` gör prognosen, sätter spannet efter hur fel modellen har haft tidigare och räknar facit.
4. `veckan.py` skriver veckoprognosen i ord av samma data. Hur mycket vind, temperatur, kärnkraft och helger betyder räknas av modellen själv: dagarna räknas om med senaste veckans värden och skillnaden är sakens del.
5. `testa.py` är bakåttestet: modellen tränas om var 14:e dag och får gissa på dagar den inte har sett.

Allt körs i GitHub Actions fyra gånger per dygn. Kör `Elprisprognos` manuellt med `test` för ett nytt bakåttest.

## Begränsningar

Kärnkraften i Sverige och Finland och den väntade förbrukningen på helger, helgdagar, mellandagar och i industrisemestern är inräknade i behovet efter vind. Överföring, vattenmagasin, lastprognoser, gaspris och mjuk uppstart efter reaktorstopp är provade (`lage=jamfor`) men förbättrade inte prognosen och används därför inte. Gaspriset nämns bara i texten. Pristoppar och plötsliga stopp fångas dåligt, och felet växer med antalet dygn framåt. Använd den som vägledning, inte som facit.

## Källor

- Väder: [Open-Meteo](https://open-meteo.com/) (CC BY 4.0)
- Marknadsmeddelanden: [Nord Pool UMM](https://umm.nordpoolgroup.com/)
- Kraftsystemdata för jämförelser: [ENTSO-E Transparency Platform](https://transparency.entsoe.eu/)
- Spotpriser och gaspris: [Energi Data Service](https://www.energidataservice.dk/) (Energinet) och [elprisetjustnu.se](https://www.elprisetjustnu.se/)
