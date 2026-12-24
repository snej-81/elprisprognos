# elprisprognos

Prognos för spotpriset i elområde SE3, timme för timme, sex dygn bortom de priser som redan är kända. **Beta.**

Resultatet ligger i grenen [`prognos`](../../tree/prognos):

- `prognos.json`: den senaste prognosen. `p` = troligast, `lo`–`hi` = troligt spann (80 %). Öre/kWh, spotpris exkl. moms, svensk tid.
- `logg.csv`: varje dygns första prognos, sparad i förväg och aldrig ändrad. Den används till facit.

## Så fungerar det

1. `hamta.py` hämtar öppna data: väderprognoser för ett trettiotal platser i norra Europa och spotpriser för SE3 och grannområden.
   `umm.py` hämtar Nord Pools öppna marknadsmeddelanden om stopp i kärnkraften, med publiceringstid, så att modellen bara vet det som var känt.
2. `modell.py` väger ihop tre modeller (två trädmodeller och en linjär) efter hur de har träffat de senaste tre veckorna. De tränas på väderprognoserna *som de såg ut 1–7 dygn i förväg*, inte på det väder som blev.
3. `prognos.py` gör prognosen, sätter spannet efter hur fel modellen har haft tidigare och räknar facit.
4. `testa.py` är bakåttestet: modellen tränas om var 14:e dag och får gissa på dagar den inte har sett.

Allt körs i GitHub Actions fyra gånger per dygn. Kör `Elprisprognos` manuellt med `test` för ett nytt bakåttest.

## Begränsningar

Kärnkraften i Sverige och Finland är inräknad i Nordens behov efter vind. Överföring, vattenmagasin och lastprognoser är provade (`lage=jamfor`) men förbättrade inte prognosen och används därför inte. Gas är inte provad. Pristoppar och plötsliga stopp fångas dåligt, och felet växer med antalet dygn framåt. Använd den som vägledning, inte som facit.

## Källor

- Väder: [Open-Meteo](https://open-meteo.com/) (CC BY 4.0)
- Marknadsmeddelanden: [Nord Pool UMM](https://umm.nordpoolgroup.com/)
- Kraftsystemdata för jämförelser: [ENTSO-E Transparency Platform](https://transparency.entsoe.eu/)
- Spotpriser: [Energi Data Service](https://www.energidataservice.dk/) (Energinet) och [elprisetjustnu.se](https://www.elprisetjustnu.se/)
