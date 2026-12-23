# Eksperymenty Chess AI

## Trening IL V10

### AdamW i NorMuon + WSD

Przy tym samym samplerze pakiet z NorMuon i WSD zakończył trening z nieco niższą stratą walidacyjną. Trafność Top‑1 Policy była praktycznie taka sama. Oba runy miały 17 mln pozycji treningowych na epokę i 3 mln pozycji walidacyjnych.

| Ustawienia treningu | Strata walidacyjna po 50 epokach | Top‑1 Policy |
| --- | ---: | ---: |
| AdamW | 2,074 | 65,56% |
| NorMuon `column` + WSD i pozostałe zmiany treningowe | 2,062 | 65,60% |

Porównanie obejmuje cały pakiet zmian, w tym harmonogram LR.

### Współdzielony dataset i sampler adaptacyjny

V10 ze współdzielonym datasetem zdobył **60,5% punktów bez MCTS** i **71,5% z MCTS** przeciw poprzedniemu V10. W MCTS oba modele miały nominalny budżet 100 symulacji na ruch.

| Przeciwnik | Tryb | Wygrane–remisy–porażki | Punkty |
| --- | --- | --- | ---: |
| Poprzedni V10 | Bez MCTS | 37–47–16 | 60,5% |
| Poprzedni V10 | MCTS, 100 symulacji | 60–23–17 | 71,5% |
| V9.9b IL | MCTS, 100 symulacji | 77–12–11 | 83,0% |

W 48 epokach sampler wykorzystał **99,59% puli 212,5 mln pozycji**, przy około 17 mln próbek na epokę i stałej walidacji na 3 mln pozycji. Na tych samych próbkach odczyt blokami obniżył medianę liczby dotykanych stron plików z **83,9 tys. do 16,3 tys. na batch**. Pomiar obejmował lokalność odczytu. Czas pełnej epoki z GPU pozostaje do porównania.

Strata walidacyjna spadła z 2,876 do 2,409, Top‑1 Policy wzrosło z 45,53% do 56,50%, a trafność WDL z 58,70% do 61,96%. Poprzedni V10 też używał NorMuon i WSD. Zmieniły się dane treningowe i walidacyjne, więc porównanie siły gry opiera się na bezpośrednich arenach.

W ocenie ze Stockfishem 17.1 model uzyskał **2206 Elo bez MCTS** oraz **2843, 2853 i 2890 Elo** przy odpowiednio 96, 192 i 384 symulacjach. Te wartości dotyczą użytego protokołu oceny.

## Trening RL V10

### Czy po kalibracji WDL sieć uczy się dalej?

**Najlepszy wynik gry uzyskałem, ucząc przez trzy rundy wyłącznie głowice value i ich zadania pomocnicze.** W nowym starcie V10 z IL parametr `value_head_warmup_iterations` wynosi 3. W tym czasie korpus i policy zachowują wagi IL. Kalibracja używa osobnych skal, a domyślna waga One-BN dla value wynosi 50%. Po trzeciej rundzie odbywa się dodatkowa arena przed odblokowaniem całej sieci. Od czwartej rundy wracają standardowe wagi strat. Wznowienie kontynuuje etap zapisany w checkpoincie. Starsze zapisy, transfer, start od losowych wag i V9 pomijają rozgrzewkę.

| Początek treningu | W–R–P przeciw IL przy MCTS192 | Punkty | Przedział 95% dla par otwarć |
|---|---:|---:|---:|
| Same głowice value, wspólna skala i 80% One-BN | 36–30–30 | 53,1% | 44,3–62,0% |
| Same głowice value, osobne skale i 50% One-BN | 42–29–25 | 58,9% | 50,0–67,7% |
| Potwierdzenie drugiego wariantu na kolejnych 48 otwarciach | 41–29–26 | 57,8% | 50,5–65,1% |

Drugi wariant zdobył 112 ze 192 punktów w 96 różnych otwarciach rozgrywanych oboma kolorami. Druga połowa otwarć była odłożona dla tego wariantu, choć te otwarcia pojawiały się też w innych eksperymentach. To jeden przebieg uczenia z zapisanego replayu. Nie wiadomo jeszcze, czy przewaga utrzyma się po odblokowaniu korpusu i policy oraz po zmianie aktora. W teście wznowienia po pierwszej rundzie wagi każdej z trzech rund odtworzyły się bit po bicie. Pierwszy wspólny krok AdamW zmienił parametry wszystkich trzech części sieci.

Na tych samych 7271 pozycjach z 96 odrębnych partii IL błąd Brier nowego wariantu spadł z 0,51120 do 0,41158 po kalibracji, a następnie do 0,40927, 0,40548 i 0,40197. Zatem po odliczeniu kalibracji samo uczenie obniżyło błąd o 0,00961 z błędem standardowym 0,00272 przy grupowaniu według partii. Pełny trening dawał jeszcze niższy Brier, lecz gorszy wynik meczowy w tej próbie.

#### Dane i wyniki treningu całej sieci

W archiwum trudnych pozycji oba kolory z biblioteki bulletchess przechodziły test `bool(turn)`. Na ruchu czarnych porównywano więc Q czarnych z wynikiem białych. Etykiety końcowe WDL miały właściwą perspektywę. Po zmianie sprawdziłem obliczenia dla obu kolorów i dla wszystkich dostępnych fragmentów 128 nowych partii. W pierwszej generacji średni błąd kwadratowy Q dla pełnych partii rozstrzygniętych wynosił 0,680 zamiast błędnie raportowanego 1,105. To korekta pomiaru, nie zmiana siły modelu. Po wznowieniu stare priorytety są odrzucane. Zapis RL84 zachował 210 432 próbki i 31 565 próbek championa.

W pierwszych 32 partiach było pięć remisów, a w losowej części kontrolnej kalibracji nie było żadnego. Nowy podział rozdziela całe partie w dwóch grupach, remisach i rozstrzygnięciach. Dopasowanie wymaga obu rodzajów wyników po obu stronach podziału. Przy ustalaniu przesunięcia logitu remisu średnia prognoza IL ma wagę 64 partii. To parametr eksperymentalny. W 29 rozłącznych próbach po 32 partie z pierwszej generacji RL84 średni Brier na pozostałych partiach spadł z 0,4778 do 0,4731 przy wspólnej skali oraz do 0,4697 przy osobnych skalach. Odchylenie standardowe średniej prognozy remisu w tych próbach spadło odpowiednio z 5,53 do 1,44 i 1,35 pkt proc. Zbiory oceny tych prób nakładają się.

W większym teście odtworzyłem trzy rundy uczenia od tych samych wag IL na zapisanych partiach RL84. Pierwszą porcję stanowiło 33 178 pozycji. Z kolejnych dwóch generacji dodałem dostępne 34 985 i 62 502 pozycje, wykluczając cele odświeżone w późniejszych iteracjach. Trzy przejścia przez rosnący replay dały kolejno 99, 135 i 141 kroków AdamW z batchami do 1024, 1536 i 2816. LR rósł do 0,000025. Zapisane partie powstały ze starszymi aktorami. Ten test izoluje uczenie z replayu i nie odtwarza całej pętli self-play.

| Model | Brier, wspólna skala | Brier, osobne skale |
|---|---:|---:|
| IL | 0,52780 | 0,52780 |
| Po samej kalibracji | 0,42183 | 0,42317 |
| Po pierwszej rundzie | 0,42538 | 0,41931 |
| Po drugiej rundzie | 0,41776 | 0,41274 |
| Po trzeciej rundzie | 0,41244 | 0,41138 |

Oba warianty od razu uczyły całą sieć. W tabeli użyłem 3844 pozycji z 48 osobnych partii. Wariant kontrolny zachowuje jeden mnożnik logitów WDL na głowicę oraz 80% wagi One-BN z checkpointu. Na dużej pierwszej generacji zmiana podziału i stabilizacja przesunięcia remisu dały identyczne wagi jak wcześniej. W wariancie eksperymentalnym osobne mnożniki regulowały różnicę logitów W i L oraz odchylenie D od ich średniej. Obie głowice value miały po 50% wagi. W 29 małych próbach ten wariant uzyskał Brier 0,4697, ale nie zachował przewagi po pełnym uczeniu na większym replayu.

Po treningu odtworzyłem dla obu wariantów te same 96 partii IL z MCTS192, ziarno 23897145. Na 7271 pozycjach otrzymałem następujące wyniki.

| Model | Brier | Entropia krzyżowa WDL | Zgodność pierwszego ruchu policy z MCTS |
|---|---:|---:|---:|
| IL | 0,51120 | 0,88304 | 47,48% |
| Po samej kalibracji | 0,41617 | 0,73616 | 47,48% |
| Po pierwszej rundzie | 0,40401 | 0,70404 | 48,23% |
| Po drugiej rundzie | 0,39657 | 0,68712 | 49,21% |
| Po trzeciej rundzie | 0,39304 | 0,67593 | 49,17% |
| Wariant eksperymentalny po trzeciej rundzie | 0,39678 | 0,68181 | 49,20% |

Sam optymalizator obniżył Brier o 0,02313 z błędem standardowym 0,00533 przy grupowaniu według partii. Średnia prognoza remisu wyniosła 27,47% wobec 27,51% obserwowanych pozycji remisowych. Zbieżność średnich nie oznacza doskonałej kalibracji. Błąd ECE remisu wyniósł 3,01 pkt proc. Różnica Brier między wariantami wyniosła 0,00374 z błędem standardowym 0,00224.

#### Rozdzielenie policy i value

Wszystkie poniższe mecze przeciw IL przy MCTS192 używały tych samych 48 otwarć ze zmianą koloru. W dwóch diagnostycznych kombinacjach uruchamiałem obie sieci i pobierałem z każdej jedno wyjście. Sprawdziłem zgodność logitów z ich źródłami. Taka podwójna inferencja służyła wyłącznie do diagnozy.

| Model po trzech rundach | W–R–P | Punkty | Przedział 95% |
|---|---:|---:|---:|
| Wspólna skala i 80% One-BN | 37–21–38 | 49,5% | 40,1–58,9% |
| Osobne skale i 50% One-BN | 28–29–39 | 44,3% | 35,9–52,6% |
| Policy z IL, value z modelu eksperymentalnego | 37–29–30 | 53,6% | 44,3–63,0% |
| Policy z modelu eksperymentalnego, value z IL | 31–30–35 | 47,9% | 39,6–56,3% |

Najlepszy wynik w tym zestawie uzyskała policy z IL w połączeniu z value po RL. To skłoniło mnie do sprawdzenia opisanej wyżej rozgrzewki w jednej sieci. Nie wymaga ona drugiej inferencji podczas gry.

#### Wpływ skali ocen na MCTS192

W osobnej próbie podzieliłem logity WDL wariantu eksperymentalnego w kopii do gry przez trzy. Takie przeskalowanie zmieniało również automatycznie dobieraną dolną granicę zakresu Q w Gumbelu. Każdy mecz z IL obejmował 48 par otwarć ze zmianą koloru. W ramach rundy użyłem tych samych otwarć dla obu wariantów.

| Model z większego replayu | Oryginalna ocena | Łagodniejsza ocena |
|---|---:|---:|
| Po pierwszej rundzie | 24–27–45, 39,1% | 31–35–30, 50,5% |
| Po trzeciej rundzie | 28–29–39, 44,3% | 29–27–40, 44,3% |

Przewaga łagodniejszej skali z pierwszej próby nie powtórzyła się po trzeciej rundzie. Wyszukiwanie zachowało dotychczasową konwersję WDL na Q. Dla ostatniego modelu przedział 95% wynosił 35,9–52,6%. Lepsze przewidywanie wyniku partii nie wystarczyło do potwierdzenia wzrostu siły gry.

#### Krótkie próby MCTS192

Pierwszy wariant rozegrał cztery generacje po 32 partie. Od drugiej generacji sześć partii na rundę zaczynało się od pozycji z poprawionego archiwum. W kolejnych próbach wykorzystałem te same 9785 pozycji. Przeciwnikiem był wyjściowy model IL. Każde otwarcie rozgrywano oboma kolorami. Przedziały 95% pochodzą z bootstrapu par otwarć. Próby z batchem 256 oraz 1024 korzystały z różnych zestawów otwarć.

| Wariant | W–R–P | Punkty | Przedział 95% |
|---|---:|---:|---:|
| Sama kalibracja małej próby | 24–18–22 | 51,6% | 41,4–61,7% |
| Wspólna skala, batch 256, 291 kroków | 20–11–65 | 26,6% | 19,3–34,4% |
| Osobne skale, batch 256, 291 kroków | 23–8–65 | 28,1% | 19,8–37,0% |
| Osobne skale, batch 1024, 78 kroków | 27–18–51 | 37,5% | 28,1–47,4% |
| Jak wyżej, połowa LR | 33–16–47 | 42,7% | 33,9–51,6% |
| Poprzednia kalibracja i 80% One-BN, batch 1024 | 26–27–43 | 41,1% | 33,3–49,0% |

Przy 291 krokach model z osobnymi skalami zdobył 33,9% w 96 partiach bezpośrednio przeciw wersji po samej kalibracji. Średnia suma ocen W−L z dwóch kolejnych półruchów na 2453 parach pozycji wzrosła z −0,012 do +0,177. Batch 1024 ograniczył ten efekt do −0,031. Poprawa WDL w końcówkach może maskować pogorszenie w grze środkowej.

### Kalibracja WDL przy przejściu z IL do RL

IL dodaje do liczników wygranych, remisów i porażek po 1/3 obserwacji. Przy jednym wyniku o wadze 1 wygrana daje więc cel (2/3, 1/6, 1/6). W RL zakończona partia daje wynik z perspektywy strony na ruchu, a urwane partie nie uczą WDL. Na 7099 nowych pozycjach z 96 partii pierwszej próby błąd Brier modelu IL wyniósł 0,50613, a zapisanego modelu RL84 po 14 iteracjach 0,40668. Oba modele oceniono po zakończeniu generowania danych.

W pierwotnej próbie przed pierwszym krokiem AdamW dopasowywałem wspólny mnożnik logitów WDL i przesunięcie logitu remisu. To rozszerzenie [skalowania temperaturą](https://proceedings.mlr.press/v70/guo17a.html). Każda głowica przechodzi osobną kontrolę na innych partiach z treningowej części replayu. Zmiana trafia do ostatniej warstwy liniowej tylko wtedy, gdy maleją zarówno entropia krzyżowa, jak i błąd Brier. Ścieżki RESUME, transfer i start od losowych wag pomijają ten krok. Wagi kotwicy IL i championa pozostają bez zmian, a zewnętrzny zbiór kontrolny służy wyłącznie do oceny.

W kontrolowanym porównaniu obie sieci uczyły się na tych samych trzech porcjach po 32 partie z MCTS192. Każda iteracja obejmowała trzy przejścia przez rosnący replay, batch do 256 pozycji i rozgrzewkę LR do 2,5e-5. Pierwszą porcję wygenerował model IL, kolejne dwie learner bez kalibracji. Tabela pokazuje błąd Brier na następnej porcji przed użyciem jej do uczenia oraz na odrębnej próbce RL84.

| Model po iteracji | Pozycje do oceny | Bez kalibracji | Z kalibracją |
|---|---|---:|---:|
| 1 | 2545 z kolejnych 32 partii | 0,49061 | 0,39791 |
| 2 | 2349 z kolejnych 32 partii | 0,47403 | 0,42238 |
| 3 | 12 288 z replayu RL84 po iteracji 10 | 0,48443 | 0,47388 |

Na tej ostatniej próbce kalibracja poprawiła łączny wynik WDL, ale zawyżyła prawdopodobieństwo remisu do 33,5% przy 31,1% zaobserwowanych remisów. Model bez kalibracji przewidywał 31,0%.

Osobny test na większym replayu objął 33 178 pozycji z pierwszej generacji RL84, 99 kroków AdamW i ocenę na 7099 pozycjach z nowych partii. Brier wyniósł 0,47616 bez kalibracji i 0,40096 po kalibracji. Dla zapisanego RL84 po 14 iteracjach sprawdziłem też, czy warto ograniczyć zmianę WDL względem sieci sprzed iteracji. Po 48 krokach na tych samych starszych batchach błąd wyniósł 0,40437 bez kary KL, 0,40486 przy wadze 0,2 i 0,40442 przy wadze 1,0. Kara pozostała wyłączona.

#### Trzy krótkie iteracje z własnym self-play i arena MCTS192

Oba warianty wystartowały od tych samych wag IL i wspólnych 32 partii. Od drugiej iteracji każdy learner sam generował obie strony. Łącznie każdy wariant dostał po 96 partii. Wariant bazowy zebrał 7099 pozycji i wykonał 168 kroków AdamW, a kalibrowany 7285 pozycji i 171 kroków. Użyłem ziarna 849220, stałego budżetu 192 symulacji i lokalnej inferencji. Ten skrócony test nie obejmował pełnej produkcyjnej rotacji replayu, ponownej analizy ani procedury promocji.

Na 12 288 pozycjach z RL84 po iteracji 10 Brier wyniósł 0,48443 dla wariantu bazowego i 0,46754 dla kalibrowanego. Na świeżych partiach wariantu kalibrowanego w drugiej i trzeciej iteracji porównanie sieci sprzed treningu danej iteracji dało odpowiednio 0,51312 wobec 0,43628 i 0,47701 wobec 0,40584. Błędy standardowe różnic z grupowaniem według partii wyniosły 0,02315 i 0,01787.

| Model | Przeciwnik | W–R–P | Punkty | 95% przedział bootstrapowy |
|---|---|---:|---:|---:|
| Bazowy po 3 iteracjach | IL | 10–15–23 | 36,46% | 25,00–47,92% |
| Kalibrowany po 3 iteracjach | IL, te same debiuty | 20–17–11 | 59,38% | 47,92–70,83% |
| Kalibrowany po 3 iteracjach | Bazowy po 3 iteracjach | 25–13–10 | 65,63% | 55,21–76,04% |
| Kalibrowany po 3 iteracjach | IL, kolejne 40 debiutów | 21–29–30 | 44,38% | 36,25–52,50% |
| Kalibrowany po 3 iteracjach | IL łącznie, 64 debiuty | 41–46–41 | 50,00% | 42,97–57,03% |

Każdy debiut rozegrano oboma kolorami. Bezpośredni mecz wariantów miał inne debiuty niż mecze przeciw IL. Przedziały obliczono przez losowanie całych par debiutowych ze zwracaniem. Pokazują zmienność między debiutami dla tych checkpointów. Próba nie określa zmienności między niezależnymi treningami.

Kalibrowany model wygrał bezpośredni mecz z wariantem bazowym. Dodatkowe 80 partii przeciw IL nie potwierdziło przewagi z pierwszych 48. W całej próbie po trzech iteracjach nie wykazano wzrostu siły względem IL.

### RL84 — wykorzystanie ponownej analizy MCTS

W RL84 ponowna analiza kończyła się po ostatnim kroku AdamW. Z kolejności pozycji w zapisanym buforze i liczby usunięć w następnej iteracji wynika, że przed pierwszą okazją do treningu wypadły 32 z 45 odświeżonych pozycji po iteracji 5 oraz 252 z 304 po iteracji 10. Teraz aktor z self-play odświeża cele po zmianie rozmiaru bufora, przed losowaniem batchy. Pole `trained_unique` w `reanalyse_log_json` zlicza odświeżone pozycje wykorzystane w co najmniej jednym udanym kroku tej samej iteracji.

W próbie na GPU oba warianty zaczęły od modelu i stanu AdamW po iteracji 14. Z replayu po iteracji 10 odłożono 160 partii z ostatniej generacji. Każdy wariant wykonał 138 kroków na tych samych pozycjach. Wariant z ponowną analizą wykorzystał wszystkie 396 odświeżonych pozycji, każdą dwa lub trzy razy.

| Wynik na 10 863 odłożonych pozycjach | Przed próbą | Stare cele | Po odświeżeniu |
|---|---:|---:|---:|
| Trafienia top-1 względem MCTS | 6008 | 6086 | 6092 |
| KL policy | 0,84234 | 0,82756 | 0,82746 |
| Brier WDL | 0,44168 | 0,44654 | 0,44639 |

Różnica między wariantami wyniosła sześć trafień. W obu wariantach błąd WDL wzrósł względem początku próby. Odłożone partie mogły być wcześniej użyte do uczenia checkpointu. Próba sprawdza wykorzystanie celów w pipeline i nie rozstrzyga o wzroście Elo.

W dodatkowej próbie bez limitu czasu na ponowną analizę MCTS udało się odświeżyć 473 z 512 celów. Po 46, 92 i 138 krokach liczba trafień na tym samym zbiorze wyniosła kolejno 6061, 6071 i 6088. KL policy było najniższe po 92 krokach (0,82571), a błąd Brier wyniósł kolejno 0,44660, 0,44685 i 0,44637. Skrócenie treningu do jednego przejścia nie usunęło pogorszenia WDL.

W osobnym pomiarze po rozgrzewce GPU porównałem stałe paczki po 16 pozycji z paczkami dobieranymi do pozostałego czasu, do 96 pozycji. Obie wersje zwalniały drzewa po każdej paczce. Dla dwóch ziaren i obu kolejności uruchomienia, przy miękkim limicie 12 s na próbę, stałe paczki dały łącznie 1315 zaakceptowanych celów, a adaptacyjne 1395. Adaptacyjne wygrały dwie z czterech par. Rozmiar paczki wpływa na kolejność symulacji, więc cele mogą się różnić. Przy stałej paczce 16 samo zwalnianie drzew zachowało identyczne indeksy i zapisane prawdopodobieństwa dla 175 zaakceptowanych pozycji w próbie 192 pozycji.

### RL84 — przyjmowanie korekt i utrata trafień

W 14 iteracjach learner rozegrał 14 tys. partii self-play. W arenie MCTS192 przeciw początkowemu modelowi uzyskał 48,05% po 4. iteracji (256 partii), 50,98% po 8. (256) i 44,14% po 12. (128). Nie było promocji. W iteracjach 9–14 na partiach odłożonych przed treningiem liczba trafień top-1 wzrosła o 101 na korektach MCTS i spadła o 138 tam, gdzie sieć i wyszukiwanie początkowo się zgadzały. Po uwzględnieniu pozostałych pozycji bilans wyniósł +10 na 12 288 przykładów.

Porównanie na GPU zaczynało się od tego samego modelu IL. Każdy wariant wykonał 48 kroków AdamW po 1024 próbki z bufora championa z pierwszej iteracji. W każdym podziale odłożono 238 całych partii, a udział korekt w obu grupach wyrównano do 38,0% przez losowanie bez zwracania. Warianty dostały te same batche dla danego ziarna. Tabela sumuje zmiany liczby trafień na odłożonych pozycjach dla ziaren 421, 733, 1459 i 7711. Podziały częściowo się pokrywają.

| Cel policy | Wszystkie pozycje | Korekty MCTS | Wcześniejsza zgodność |
|---|---:|---:|---:|
| CE i liniowa kara za ranking | +22 | +540 | −731 |
| Sama CE | +64 | +458 | −587 |
| CE i kara ograniczona przez `tanh` | +85 | +502 | −621 |

W obu głowicach V10 pełny rozkład [Gumbel MCTS](https://openreview.net/forum?id=bERaNdoegnO) nadal uczy przez entropię krzyżową. Dodatkowa kara za ranking ma teraz największy wpływ, gdy dwa ruchy są blisko siebie. Ograniczenie jej gradientu zmniejszyło straty przy wcześniejszej zgodności kosztem części nowych trafień na korektach. Na osobnym zbiorze 12 288 pozycji z replayu zapisanego po iteracji 10 bilans po 60 krokach wzrósł z +50 do +79. Trafienia względem celu MCTS nie mierzą bezpośrednio siły gry.

#### Bezpośrednie porównanie kar rankingowych przy MCTS192

W obu próbach wariant z ograniczoną karą grał przeciw wersji z liniową karą. Oba modele w danej próbie dostały te same 60 batchy po 1024 pozycje z replayu zapisanego po iteracji 10. Użyto tych samych ustawień wyszukiwania po obu stronach, ze zmianą kolorów po każdej partii. Zbiory debiutów w obu próbach były rozłączne.

| Początek próby | Debiuty | Wygrane / remisy / porażki | Punkty |
|---|---:|---:|---:|
| IL, świeży AdamW | 16 | 14 / 9 / 9 | 57,81% |
| Learner i AdamW po iteracji 14 | 32 | 22 / 17 / 25 | 47,66% |

W drugiej próbie 95-procentowy przedział bootstrapowy dla par debiutowych wyniósł 37,50–57,81%. Na tych danych nie można potwierdzić wzrostu siły gry. Druga próba bada wpływ kary przy dalszym uczeniu ze starszych danych. Nie obejmuje generowania nowych partii self-play. Żaden mecz nie zmienił championa ani zapisanych wag.

### RL84 — ważenie zmian policy względem aktora

W serii uruchomionej 21 grudnia o 17.18 w iteracjach 4–9 sieć zyskała netto 153 trafienia na korektach MCTS i straciła 184 przy wcześniejszej zgodności aktora z MCTS. Łącznie ze wszystkimi pozostałymi pozycjami bilans wyniósł +42 na 12 288 przykładów. Te liczby opisują zmianę w jednej iteracji na kolejnych świeżych zbiorach.

Z checkpointu po iteracji 9 wygenerowano 96 nowych partii z MCTS192. Do testu odłożono 64 całe partie (4982 pozycje), pozostałe 32 dały 2509 pozycji treningowych. Każde z trzech powtórzeń (ziarna 147, 582 i 3001) zaczynało się od tego samego learnera i stanu AdamW. W każdym przejściu po danych do nowych pozycji dodano 1944 pozycje championa i 34 459 z ostatniego replayu. Warianty dostały identyczne batche, po 24 kroki po 4864 pozycje w trzech przejściach. Dla próbek championa z pierwszej iteracji odtworzono preferencje aktora z modelu IL. Zwykłe próbki historyczne bez zapisu aktora zachowały pierwotne wagi.

| Zmiana na świeżych partiach | Bez ważenia | Ochrona 0,75 i dyskonto 1,0 |
|---|---:|---:|
| Utracone trafienia przy zgodności aktora i MCTS | 229 | 217 |
| Nowe trafienia na korektach MCTS | 123 | 123 |
| Utracone trafienia na korektach MCTS | 7 | 11 |
| Bilans trafień we wszystkich pozycjach | −39 | −36 |
| Średni wzrost KL do targetu MCTS | 0,001087 | 0,000684 |

Liczby trafień sumują trzy próby na tych samych partiach. Mniejszy wzrost KL wystąpił w każdej próbie, choć KL nadal rósł. Mediany czasów kroków po rozgrzewce wynosiły 450–458 ms bez ważenia i 446–472 ms z ważeniem. Oba warianty korzystały z rozszerzonego replayu. Pomiar obejmuje pobranie batcha i trening, bez generowania partii.

W bezpośrednim meczu MCTS192 po próbie z ziarnem 3001 wariant z ważeniem zdobył **37/64 punktów (57,81%)**. Wygrał 29 partii, zremisował 16 i przegrał 19. Każdy z 32 debiutów rozegrano oboma kolorami. Błąd standardowy liczony na parach wyniósł 5,43 p.p. Przybliżony przedział 95% obejmuje 50%. Mecz porównuje dwa sposoby uczenia na tych samych danych po krótkim treningu. Wzrost siły względem IL po wielu iteracjach pozostaje do sprawdzenia.

### RL84 — wpływ wersji nauczyciela na replay

Po dziewiątej iteracji w głównym buforze pozostało 231 936 pozycji. Wiersze z iteracji 6, 7, 8 i 9 były użyte średnio 11,22, 8,44, 5,66 i 2,85 razy od dodania do bufora. Średnia waga policy wynosiła około 0,92 w każdej grupie. To skutek wielokrotnych przejść po ruchomym oknie. W samej iteracji 9 przy 144 krokach i 34 761 pobraniach z bufora championa każda główna pozycja trafiła do planu dwa albo trzy razy.

W próbie z ważeniem zachowano ten sam budżet i kolejność przykładów dla porównywanych wariantów. Z 96 nowych partii MCTS192 odłożono 64 całe partie (5026 pozycji). Pozostałe 2369 pozycji połączono z 1944 próbkami championa i 34 599 pozycjami z głównego replayu. Każda próba zaczynała się od checkpointu i AdamW po iteracji 9 i obejmowała 24 kroki po 4864 pozycje w trzech przejściach. Stary replay nie zawierał numerów wersji. Na potrzeby eksperymentu odtworzono je z iteracji wstawienia i ostatniego wyszukiwania po potwierdzeniu w logach, że przez cały przebieg aktorem był learner. W produkcji nieznane wersje zachowują neutralną wagę.

| Siła ważenia | Bilans top-1 na nowych partiach | Utracone trafienia przy zgodności aktora i MCTS | Średni spadek KL | Bilans top-1 na starszej próbce championa |
|---|---:|---:|---:|---:|
| 0 | −9 | 193 | 0,001460 | +43 |
| 0,5 | +17 | 175 | 0,001712 | +49 |
| 1 | −4 | 194 | 0,002007 | +2 |

Tabela sumuje trafienia dla ziaren 147, 582 i 3001 na tych samych partiach. W dwóch kolejnych próbach (751 i 4099) wariant 0,5 uzyskał odpowiednio +3 i −2, a bazowy +21 i −7. Łącznie dla pięciu ziaren bilans wyniósł +18 wobec +5, w tym +209 wobec +210 na samych korektach. Liczba utraconych trafień przy wcześniejszej zgodności aktora i MCTS spadła z 320 do 306. Wariant 0,5 uzyskał większy spadek KL w czterech próbach z pięciu. Wynik zależał od wylosowanych danych i kolejności batchy. Powtórzenia dotyczą tych samych partii testowych.

W dwóch meczach MCTS192 wariant 0,5 grał przeciw wariantowi 0. Pierwszy mecz (ziarno 751) zakończył się wynikiem 22 wygrane, 20 remisów i 22 porażki. W drugim (4099) było 22 wygranych, 27 remisów, 14 porażek i jedna partia ucięta limitem półruchów, zaliczona za pół punktu. Użyto rozłącznych zestawów po 32 debiuty z zamianą kolorów. Łącznie wariant 0,5 zdobył **68/128 punktów (53,13%)**. Przybliżony przedział 95% na podstawie par debiutowych wynosi 46–60%. Te mecze porównują sposoby ważenia po krótkim treningu. Nie rozstrzygają, czy learner po kolejnych iteracjach pokona model IL.

Na rzeczywistym replayu RL84 porównano też samo układanie jednej pełnej permutacji z zachowaniem rund po partiach. Mediana trzech pomiarów spadła z 223 do 34 ms po zastąpieniu list pozycji każdej partii jednym tasowaniem i stabilnym sortowaniem. Szczyt alokacji rejestrowanych przez `tracemalloc` w tej funkcji spadł z 22,5 do 10,6 MiB. Ten pomiar nie obejmuje self-play, dekodowania plansz ani kroku optymalizatora.

### V10 po 44 iteracjach RL — AdamW, Muon i NorMuon

Z wag RL84 po iteracji 44 wygenerowano 288 nowych partii self-play z dynamicznym budżetem wokół 192 symulacji. W dwóch próbach zamieniono miejscami 144 partie treningowe i 144 odłożone. Każda z 23 804 nowych pozycji trafiła do oceny raz. Do treningu dodano po 2,2 starszej pozycji na każdą nową z grupy treningowej. Osobny bufor championa dostarczył 5% pobrań. Trzy przejścia przy batchu 1024 dały odpowiednio 114 i 111 kroków. W obrębie próby warianty korzystały z tych samych wag początkowych, indeksów, ziarna i LR około `2,017e-5`.

Wszystkie optymalizatory oprócz wariantu RESUME zaczęły bez momentów. Muon i NorMuon aktualizowały 16 macierzy splotów wewnętrznych (1 557 504 z 4 314 024 parametrów), a resztę aktualizował AdamW. Wznowienie wykorzystało zapisane momenty AdamW. Podział na dwie próby służy porównaniu jednej aktualizacji z tego samego checkpointu. Nie są to kolejne iteracje treningu.

| Optymalizator | Bilans top‑1 ogółem | Bilans na korektach | Utracone trafienia przy zgodności aktora i MCTS | Średni spadek KL policy | Średni spadek Brier WDL |
|---|---:|---:|---:|---:|---:|
| AdamW RESUME | −36 | +196 | 377 | −0,001904 | +0,001587 |
| AdamW od zera | −39 | +148 | 317 | −0,001261 | +0,001445 |
| Muon | −3 | +113 | 240 | +0,000453 | +0,001576 |
| NorMuon row | −18 | +111 | 243 | +0,000229 | +0,001508 |
| NorMuon column | −18 | +110 | 233 | +0,000401 | +0,001528 |

Bilans oznacza liczbę uzyskanych trafień pomniejszoną o utracone. Kolumna utraconych trafień liczy same straty. Dla KL i Brier podano średnią zmianę z dwóch prób, gdzie dodatnia wartość oznacza poprawę. Czas pętli treningowej na GPU dla obu prób łącznie wyniósł 24,44 s dla świeżego AdamW oraz 24,89 s dla NorMuon column. Pomiar obejmuje pobieranie batchy i aktualizację wag, bez self-play i audytu. [Badanie NorMuon](https://proceedings.mlr.press/v306/li26dh.html) dotyczyło wydajności pretreningu modeli językowych. Porównanie szachowe przy stałej liczbie kroków nie mierzy czasu dojścia do zadanej siły.

Wagi z pierwszej próby rozegrały dwa mecze MCTS192 na tych samych 48 otwarciach ze zmianą kolorów. Przeciw świeżemu AdamW NorMuon column wygrał 37 partii, zremisował 22 i przegrał 37. Zdobył **50,00%** punktów. Przeciw wznowionemu AdamW wygrał 29, zremisował 31 i przegrał 35. Jedna niezakończona partia dała po pół punktu. Wynik wyniósł **46,88%**. Przybliżone przedziały 95% obliczone z par otwarć wyniosły odpowiednio 40,9–59,1% i 39,2–54,5%. Mecze nie wykazały przewagi NorMuona. Nie sprawdzają też zmienności wyników między długimi przebiegami RL.

Przy LR obniżonym o 20% świeży AdamW uzyskał −35 trafień ogółem, +135 na korektach i 290 strat wcześniejszych trafień. Przy LR zwiększonym o 25% NorMuon column uzyskał odpowiednio −7, +143 i 275. Większy krok odzyskał część korekt kosztem większego zapominania. Wariantów ze zmienionym LR nie oceniano w meczach.

#### Dodatkowe cele treningowe na tym samym replayu

W osobnych próbach z zachowanymi momentami AdamW sprawdzono [pomocniczą policy z KataGo](https://github.com/lightvector/KataGo/blob/master/docs/KataGoMethods.md#auxiliary-soft-policy-target) przy temperaturze 4 oraz dodatkowy błąd między przewidywaniem WDL przeliczonym na P(wygrana) − P(porażka) i oceną Q w korzeniu. W 21 850 nowych pozycjach z dodatnią wagą policy i co najmniej dwoma ruchami o dodatniej masie zmiękczenie zmniejszyło średni udział pierwszego ruchu z 78,3% do 42,3%. Dotyczy to celu dodatkowej głowicy. Główna nadal uczyła się oryginalnego rozkładu.

| Zmiana względem RESUME | Bilans top‑1 ogółem | Bilans na korektach | Utracone wcześniejsze trafienia | Średni spadek KL policy | Średni spadek Brier WDL |
|---|---:|---:|---:|---:|---:|
| Bez zmian | −36 | +196 | 377 | −0,001904 | +0,001587 |
| Soft policy 0,025 | −28 | +197 | 366 | −0,002505 | +0,001672 |
| Soft policy 0,25 | −90 | +287 | 544 | −0,017242 | +0,001749 |
| Soft policy 8 | −566 | +670 | 1548 | −0,157787 | −0,002190 |
| Zgodność WDL z Q 0,20 | −13 | +203 | 358 | −0,001739 | +0,001565 |

Współczynnik 8 odpowiada nominalnej proporcji opisywanej przez KataGo. Skala gradientów zależy od implementacji i stanu głowicy. W tym teście większy nacisk na dodatkową policy powodował więcej zmian pierwszego ruchu w obie strony. Zgodność z Q przy 0,20 poprawiła łączny bilans policy, ale pogorszyła go w jednej z dwóch prób, a poprawa Brier była średnio nieco mniejsza niż przy samym RESUME. Te porównania dotyczą generalizacji na odłożonych partiach. Nie wyznaczają wzrostu Elo.

### RL84 — trzy aktualizacje z własnym self-play

Od tego samego checkpointu V10 po iteracji 44 uruchomiono cztery osobne przebiegi. Pierwsza generacja była wspólna. Z 224 partii 96 trafiło do treningu, a 128 do stałego testu. W drugiej i trzeciej generacji każdy wariant grał już własnymi wagami, po 120 partii, w tym 24 odłożone. Łącznie powstały 1184 partie i 93 884 pozycje z dynamicznym budżetem wokół 192 symulacji. Model grał oboma kolorami. Każda aktualizacja obejmowała 66 kroków po 1024 próbki, trzy przejścia przez bufor 22 528 pozycji i 5% pobrań z bufora championa. Wagi modeli, stany optymalizatorów i replay przechodziły między aktualizacjami. Test pomijał reanalizę, trudne starty i promocje. Pełna iteracja RL84 przed próbą miała 1000 partii i 138 kroków.

Warianty wznowione zachowały momenty AdamW. W jednym z nich włączono jedynie `value_search_consistency = 0,20`. Świeży AdamW i NorMuon column zaczęły bez momentów. Wszystkie korzystały z harmonogramu iteracji 45–47. AdamW miał LR od 2,017 do 1,977 × 10⁻⁵. Dla NorMuon column podniesiono LR o 25% dla wszystkich grup, do 2,521–2,471 × 10⁻⁵. To porównanie całych ustawień, a nie izolowanego wpływu optymalizatora.

Na 10 128 stałych pozycjach przed treningiem sieć miała 5911 trafień top‑1 (58,36%) i Brier WDL 0,43880. Wśród wcześniej trafionych ruchów 5789 było zgodnych z wyborem aktora i MCTS. Osobną grupę stanowiło 3160 wiarygodnych korekt, z których 3131 sieć początkowo pomijała. Poniższe wyniki porównują koniec trzeciej aktualizacji bezpośrednio z początkiem.

| Wariant | Utracone ruchy z 5789 | Przejęte korekty z 3131 | Bilans na 3160 korektach | Top‑1 ogółem | Brier WDL ↓ |
|---|---:|---:|---:|---:|---:|
| AdamW wznowiony | 311 (5,37%) | 164 | +145 | 57,49% | 0,44546 |
| AdamW wznowiony + Q 0,20 | 283 (4,89%) | 163 | +146 | 57,71% | 0,43924 |
| AdamW od zera | 272 (4,70%) | 141 | +121 | 57,62% | 0,44185 |
| NorMuon column, LR +25% | 220 (3,80%) | 137 | +119 | 58,02% | 0,43956 |

NorMuon stracił o 52 wcześniejsze trafienia mniej od świeżego AdamW. Różnica w odsetku zachowanych trafień wyniosła +0,90 p.p. (przybliżony przedział 95% od +0,41 do +1,39 p.p.). W porównaniu ze wznowionym AdamW dodanie Q obniżyło Brier o 0,00622 (od 0,00019 do 0,01225). Przedziały uwzględniają grupowanie pozycji według partii. Nie uwzględniają zmienności między niezależnymi przebiegami treningu. Żaden wariant nie poprawił końcowego top‑1 ani Brier względem początkowych wag na tym stałym zbiorze.

Po każdej aktualizacji sprawdzono również, które z 3131 pierwotnie nietrafionych korekt stały się pierwszym wyborem sieci. W tabeli ostatnia kolumna dotyczy tylko ruchów zdobytych w pierwszej aktualizacji i trafionych również po trzeciej. Ruch mógł w międzyczasie spaść z pierwszego miejsca.

| Wariant | Bilans top‑1 po 45 | Po 46 | Po 47 | Zachowane korekty z 45 po 47 |
|---|---:|---:|---:|---:|
| AdamW wznowiony | −61 | −54 | −88 | 51/90 (56,7%) |
| AdamW wznowiony + Q 0,20 | −49 | −72 | −66 | 56/95 (58,9%) |
| AdamW od zera | −43 | −63 | −75 | 40/77 (51,9%) |
| NorMuon column, LR +25% | −26 | −28 | −35 | 41/64 (64,1%) |

#### Mecze MCTS192 po trzeciej aktualizacji

Każdy mecz objął 96 tych samych otwarć ze zmianą kolorów, po dwie partie na otwarcie. Wynik i bilans dotyczą pierwszego modelu w wierszu. Przedziały 95% obliczono ze średnich punktacji par jako średnia ± 1,96 błędu standardowego. Pojedynczy przebieg treningowy na wariant nie wystarcza do ustalenia przewagi utrzymującej się między seriami.

| Pierwszy model | Przeciwnik | Wygrane / remisy / porażki | Punkty | Przedział 95% |
|---|---|---:|---:|---:|
| AdamW wznowiony + Q 0,20 | AdamW wznowiony | 68 / 65 / 59 | 52,34% | 46,6–58,1% |
| NorMuon column, LR +25% | AdamW od zera | 63 / 58 / 71 | 47,92% | 42,0–53,8% |
| NorMuon column, LR +25% | AdamW wznowiony | 61 / 52 / 79 | 45,31% | 39,1–51,6% |
| AdamW wznowiony | Wagi z iteracji 44 | 59 / 56 / 77 | 45,31% | 39,8–50,8% |
| AdamW wznowiony + Q 0,20 | Wagi z iteracji 44 | 73 / 55 / 64 | 52,34% | 46,4–58,3% |
| NorMuon column, LR +25% | Wagi z iteracji 44 | 61 / 57 / 73 + 1 ucięta | 46,88% | 41,3–52,4% |

W ostatnim meczu partia ucięta limitem półruchów dała po pół punktu. Wszystkie pozostałe partie zakończyły się rozstrzygnięciem lub remisem. W sześciu meczach rozegrano łącznie 1152 partie. Zestaw ewaluacyjny obejmował 96 różnych pozycji z historią. Mecze nie miały wpływu na promocję championa.

NorMuon najlepiej chronił poprzednie trafienia, ale w każdym swoim meczu zdobył poniżej 50% punktów. Wariant Q 0,20 zdobył po 52,34% przeciw wznowionemu AdamW i wagom startowym. W meczach ze wspólnym rywalem z iteracji 44 wyprzedził wznowiony AdamW o 7,03 p.p. Po sparowaniu wyników według otwarć przedział 95% dla tej różnicy wyniósł od −0,91 do +14,97 p.p. To uzasadnia dalszą próbę Q 0,20 na pełnym budżecie. Wynik nie rozstrzyga przewagi w sile gry.

### RL84 — niższy LR wspólnej części sieci

Czy wolniejsza aktualizacja backbone pozwala zachować wcześniejsze trafienia policy bez osłabienia nauki z MCTS? Z checkpointu V10 po iteracji 44 wznowiono AdamW wraz z momentami. Mnożnik LR objął wejście, wieżę rezydualną, kontekst kierunkowy i końcową normalizację wspólnej części sieci. Wszystkie głowice zachowały pełny LR. Na czas eksperymentu po wczytaniu optymalizatora wydzielono z grup backbone również parametry `search_q_fc` i `reply_*`. Przy jednolitym LR ten podział nie wpływa na wielkość kroku.

Z 288 nowych partii 96 przeznaczono do nauki, 64 do wyboru mnożnika i 128 do oceny końcowej. W pilotażu z wagą zgodności WDL z Q równą 0,20 wykonano po jednej aktualizacji z dwoma losowaniami minibatchy dla każdego mnożnika. Tabela pokazuje średnie liczby zmian pierwszego wyboru na tych samych 5183 pozycjach walidacyjnych.

| LR backbone | Utracone trafienia zgodne z MCTS ↓ | Nowe trafienia na korektach ↑ | Bilans top‑1 ogółem |
|---|---:|---:|---:|
| ×1,00 | 72 | 63,5 | +11,5 |
| ×0,75 | 65,5 | 58 | +12,5 |
| ×0,50 | 56 | 49,5 | +9 |
| ×0,25 | 40 | 40,5 | +12 |

Do trzech kolejnych aktualizacji od tego samego punktu startowego wybrano ×0,75. Był to jedyny obniżony LR, przy którym liczba przejętych korekt przekroczyła 90% wyniku pełnego LR. Użyto nowego losowania minibatchy. W pierwszej aktualizacji wszystkie trzy warianty trenowały na tych samych danych. W kolejnych dwóch każdy generował po 120 własnych partii, z czego 96 trafiało do replay. Każda aktualizacja obejmowała 66 kroków po 1024 próbki, bufor 22 528 pozycji i 5% pobrań z bufora championa. Tak jak w poprzednim porównaniu pominięto reanalizę, trudne starty i promocje. Po pierwszej aktualizacji odległość L2 wag backbone od startu zmalała z 0,342 do 0,267 przy Q 0,20. Dla policy wyniosła odpowiednio 0,200 i 0,203, a dla value 0,375 i 0,381.

W całym teście wygenerowano 1008 partii i 81 901 pozycji. Stały test obejmował 10 316 pozycji, w tym 5973 wcześniejsze trafienia zgodne z aktorem i MCTS oraz 3068 początkowo nietrafionych korekt. Dla 10 196 pozycji dostępny był wynik do pomiaru WDL. Przed treningiem top‑1 wynosiło 59,27%, a Brier WDL 0,43942.

| AdamW po trzech aktualizacjach | Utracone z 5973 ↓ | Przejęte z 3068 ↑ | Nadal trafione z przejętych w pierwszej aktualizacji | Top‑1 ogółem | Brier WDL ↓ |
|---|---:|---:|---:|---:|---:|
| Bez dodatkowego Q | 305 | 174 | 57/85 | 58,83% | 0,44193 |
| Q 0,20 | 285 | 153 | 51/94 | 58,90% | 0,44545 |
| Q 0,20 i backbone ×0,75 | 249 | 148 | 47/81 | 59,13% | 0,43961 |

Przy Q 0,20 wolniejszy backbone poprawił odsetek zachowanych trafień o 0,60 p.p. (przybliżony przedział 95% od +0,06 do +1,14 p.p.). Różnica w przejmowaniu korekt wyniosła −0,16 p.p. (od −1,03 do +0,71 p.p.). W porównaniu ze zwykłym AdamW wolniejszy wariant z Q utracił o 56 trafień mniej, ale przejął też o 26 korekt mniej. Przedziały uwzględniają zależność pozycji w ramach partii. Po pierwszej aktualizacji warianty grały już inne partie. Każdy wariant przeszedł tylko jeden taki przebieg.

Dodatkowo odrzucono pozycje, których identyczny zapis wejścia z historią znaleziono w którymkolwiek buforze z iteracji 44 lub w nowych próbkach treningowych dowolnego wariantu. Pozostało 9081 pozycji. Wśród 2860 początkowych pomyłek na korektach MCTS zwykły AdamW poprawił 137, wariant z Q 119, a wariant z Q i wolniejszym backbone 115. Ten ostatni poprawił też 33 z 208 pomyłek w odrzuconej części. Obie grupy mogą różnić się trudnością i fazą gry. Na 5020 wcześniejszych trafieniach po filtracji przewaga wolniejszego backbone nad pełnym LR z Q zmalała do +0,40 p.p. (od −0,18 do +0,98 p.p.). Filtr nie obejmował danych IL ani całej historii treningu przed iteracją 44.

W pełnym zbiorze 3068 początkowych pomyłek wydzielono ćwiartkę z największą różnicą Q według MCTS (od około 0,277). Z tych 767 ruchów zwykły AdamW przejął 32, wariant z Q 29, a wolniejszy wariant z Q 24. W pozostałych 2301 pozycjach oba warianty z Q przejęły po 124 ruchy. To analiza po eksperymencie. Duża różnica Q nie gwarantuje poprawności wyboru MCTS.

#### Mecze MCTS192 z niższym LR backbone

Każdy z pięciu meczów objął te same 96 otwarć ze zmianą kolorów. Wszystkie 960 partii zakończono bez ucięcia. Wyniki dotyczą pierwszego modelu w wierszu. Przedziały 95% wyliczono ze średnich punktacji par otwarć.

| Pierwszy model | Przeciwnik | Wygrane / remisy / porażki | Punkty | Przedział 95% |
|---|---|---:|---:|---:|
| Q 0,20 i backbone ×0,75 | Q 0,20 | 64 / 59 / 69 | 48,70% | 42,6–54,8% |
| Q 0,20 i backbone ×0,75 | Zwykły AdamW | 66 / 61 / 65 | 50,26% | 44,5–56,0% |
| Q 0,20 i backbone ×0,75 | Wagi z iteracji 44 | 73 / 59 / 60 | 53,39% | 47,6–59,2% |
| Q 0,20 | Wagi z iteracji 44 | 70 / 60 / 62 | 52,08% | 46,7–57,5% |
| Q 0,20 | Zwykły AdamW | 59 / 53 / 80 | 44,53% | 38,6–50,4% |

Przeciwko wagom startowym wolniejszy wariant zdobył o 1,30 p.p. więcej od pełnego LR z Q. Po sparowaniu otwarć przedział 95% dla różnicy wyniósł od −6,04 do +8,64 p.p. Żaden mecz nie potwierdził przewagi. Mniejszy krok ograniczał utratę wcześniejszych trafień, lecz w tej próbie spadła też liczba przyswojonych korekt. Ustawienia domyślne pozostają bez zmian.

### RL84 — adaptacyjna ochrona policy i dynamiczny LR backbone

Sprawdziliśmy, czy ograniczenie zapominania ułatwia przejmowanie korekt MCTS. Przez przejęcie rozumiemy zmianę pierwszego wyboru sieci na ruch o największej masie w docelowej policy MCTS. Podczas eksploracji silnik może zagrać inny ruch. Różnicę Q obliczamy dla zwycięzcy rozkładu docelowego względem wcześniejszego faworyta aktora.

#### Gdzie ginie sygnał

W pierwszej puli 7956 nowych pozycji treningowych sieć początkowo pomijała 2358 wiarygodnych korekt. W górnej ćwiartce różnicy Q (590 pozycji) przypisywała wskazanemu ruchowi średnio 15,9% prawdopodobieństwa, a nauczyciel MCTS 94,1%. Tylko 61,2% tych ruchów było w pierwszej trójce sieci. W 18,1% przypadków pochodna ogranicznika `tanh` w dodatkowym lossie rankingowym spadała poniżej 0,05. Główny gradient entropii krzyżowej nadal działał.

W pilotażu użyto dwóch losowań minibatchy, po 66 kroków, i tych samych 5293 pozycji z 64 partii walidacyjnych. Tabela pokazuje średnią redukcję KL na korektach MCTS. Wartość dodatnia oznacza zbliżenie rozkładu sieci do celu. Ostatnie kolumny liczą zmiany pierwszego wyboru na walidacji.

| Wariant | Redukcja KL w treningu | Redukcja KL w walidacji | Przejęte korekty | Utracone trafienia zgodne z MCTS |
|---|---:|---:|---:|---:|
| AdamW | +0,04286 | −0,01327 | 58,5 | 101,5 |
| Adaptacyjna ochrona | +0,04527 | −0,01116 | 57,5 | 102,5 |
| Zamiana tanh na atan | +0,04917 | −0,00681 | 59 | 96,5 |
| Ochrona i atan | +0,05187 | −0,00368 | 55,5 | 100,5 |

Zmiana ogranicznika zmniejszyła wzrost KL na walidacji, ale nie dała spójnej poprawy pierwszego wyboru w obu losowaniach. Do porównania głównego zachowano `tanh`.

#### Trzy skrócone iteracje od checkpointu V10 po iteracji 44

Z 288 wspólnych partii 96 zasiliło trening, 64 służyły do pilotażu i ustalenia kolejnego LR, a 128 tworzyło stały test. W kolejnych generacjach każdy odrębny aktor rozegrał 120 partii, w tym 24 walidacyjne. Po pierwszej aktualizacji pary z takim samym ustawieniem ochrony miały identyczne wagi, więc współdzieliły drugą generację danych. W trzeciej generacji każdy z czterech wariantów grał swoimi wagami. Powstało 1008 partii self-play i 82 844 pozycje. Każdy wariant przeszedł 3 × 66 kroków AdamW po 1024 próbki z replay 22 528 pozycji i 5% pobrań z bufora championa. Wznowiono momenty, pozostawiono uśrednianie końcowych wag i wyłączoną dodatkową zgodność WDL z Q. Próba pomijała reanalizę, trudne starty i promocje.

W eksperymentalnej ochronie wzmocnienie zależało od spadku prawdopodobieństwa potwierdzonego ruchu i przewagi nad najbliższym rywalem. W próbie z samym regulatorem mnożnik LR backbone wynosił kolejno 1,000, 0,865 i 0,826. Z ochroną wynosił 1,000, 0,840 i 0,840. Głowice zachowały pełny LR.

W stałym teście było 10 708 pozycji, w tym 5915 wcześniejszych trafień zgodnych z MCTS, 3474 początkowo nietrafione korekty i 10 588 pozycji z wynikiem dla WDL. Na starcie top‑1 wynosiło 56,43%, a Brier WDL 0,46320.

| AdamW | Przejęte korekty ↑ | Z drugiego miejsca | Z trzeciego lub dalszego | Utracone trafienia ↓ | Top‑1 | Brier WDL ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Bazowy | 182 | 171 | 11 | 283 | 56,14% | 0,46697 |
| Ochrona | 194 | 184 | 10 | 315 | 56,02% | 0,47126 |
| Dynamiczny LR | 177 | 164 | 13 | 305 | 55,87% | 0,46790 |
| Oba | 196 | 182 | 14 | 300 | 56,04% | 0,47912 |

Największe ograniczenie widać po podziale według początkowej pozycji ruchu w rankingu. Bazowy AdamW przejął 171 z 1663 drugich wyborów (10,28%) i 11 z 1811 dalszych (0,61%). W tej drugiej grupie 376 ruchów awansowało, a 303 spadły. W górnej ćwiartce różnicy Q aż 37 z 38 nowych trafień pochodziło z drugiego miejsca. Zmiana pierwszego wyboru pomija częściowe postępy, a sama duża różnica Q nie mówi, jak daleko sieć jest od zmiany ruchu.

Po odrzuceniu wejść identycznych z zapisami w obu buforach iteracji 44 i nowych danych treningowych zostało 9545 pozycji. Na 3306 wcześniej nietrafionych korektach bazowy AdamW przejął 148, ochrona 163, dynamiczny LR 146, a oba mechanizmy 170. Wariant łączony zwiększył jednak Brier względem startu o 0,01656 (przybliżony przedział 95% od 0,00156 do 0,03157, z grupowaniem według partii). Filtr nie obejmował danych IL ani całej historii treningu.

#### Korekta reguły ochrony

Pierwsza wersja zmniejszała wzmocnienie na pozycjach z wyraźnym prowadzeniem. Dlatego przetestowano również regułę, która traktuje dotychczasowe wzmocnienie jako minimum. W dwóch próbach obejmujących po 66 minibatchy straciła średnio 95,5 wcześniejszych trafień i przejęła 57 korekt. W dodatkowym teście przez trzy aktualizacje użyto identycznych próbek z kolejnych generacji bazowego AdamW, bez własnego self-play obu wariantów ochrony. Wynik dotyczy wspólnego, stałego testu 10 708 pozycji.

| Reguła na danych bazowego AdamW | Przejęte korekty | Utracone trafienia | Bilans top‑1 | Brier WDL ↓ |
|---|---:|---:|---:|---:|
| Bazowa | 182 | 283 | −31 | 0,46697 |
| Pierwsza wersja adaptacyjna | 184 | 293 | −38 | 0,46681 |
| Adaptacyjna z zachowaniem minimum | 180 | 280 | −31 | 0,46686 |
| Adaptacyjna z minimum i dynamiczny LR | 173 | 271 | −39 | 0,46661 |

Do kodu trafiła wersja z zachowaniem minimum. Nie osłabia dotychczasowej ochrony żadnej próbki. Różnice na tych samych danych są małe. Na tych samych danych zbadano również połączenie finalnej ochrony i regulatora. Mnożniki LR wynosiły 1,000, 0,837 i 0,837. Względem bazowego AdamW ten wariant zachował o 12 trafień więcej, ale przejął o 9 korekt mniej. Po trzeciej aktualizacji tylko 9 z 1811 ruchów startujących z trzeciego miejsca lub niżej stało się pierwszym wyborem.

#### Arena MCTS192

W każdym meczu użyto tych samych 96 otwarć ze zmianą kolorów. Wyniki dotyczą pierwszego modelu w wierszu. Przedziały 95% oparto na średniej i błędzie standardowym wyników par. Nie obejmują zmienności między przebiegami treningu ani poprawki na wielokrotne porównania.

| Wariant | Rywal | Wygrane / remisy / porażki | Punkty | Przedział 95% |
|---|---|---:|---:|---:|
| Bazowy AdamW | Start | 62 / 65 / 65 | 49,22% | 43,8–54,7% |
| Pierwsza ochrona | Bazowy AdamW | 64 / 65 / 63 | 50,26% | 44,9–55,6% |
| Dynamiczny LR | Bazowy AdamW | 70 / 63 / 59 | 52,86% | 47,5–58,2% |
| Dynamiczny LR | Start | 62 / 50 / 80 | 45,31% | 39,8–50,8% |
| Pierwsza ochrona i dynamiczny LR | Bazowy AdamW | 59 / 63 / 70 | 47,14% | 41,6–52,7% |
| Pierwsza ochrona i dynamiczny LR | Start | 61 / 52 / 79 | 45,31% | 39,4–51,3% |
| Ochrona z minimum | Bazowy AdamW | 72 / 56 / 64 | 52,08% | 45,9–58,3% |
| Ochrona z minimum i dynamiczny LR | Start | 67 / 48 / 77 | 47,40% | 41,5–53,3% |

W 1536 partiach nie było wyników uciętych przez limit. W meczach ze wspólnym rywalem z iteracji 44 finalna kombinacja zdobyła o 1,82 p.p. mniej niż bazowy AdamW. Po sparowaniu otwarć przedział 95% różnicy wyniósł od −10,04 do +6,39 p.p. Żaden mecz nie potwierdził wzrostu siły. Oba mechanizmy pozostają opcjonalne. Pierwsze sześć meczów dotyczy głównej próby, a ostatnie dwa dotyczą wariantów uczonych na danych bazowego AdamW.

### RL84 — generalizacja korekt, powtarzalność MCTS i liczba przejść

W pełnych iteracjach 35–44 średnia redukcja KL na korektach wyniosła +0,02152 w treningu i +0,00607 na odłożonych partiach. Obie wartości oznaczają poprawę. Reanaliza przed filtrem akceptacji potwierdziła pierwszy ruch w 2011 z 2705 sprawdzonych korekt (74,3%). Była to selekcja starszych pozycji, dla których zmieniały się wagi aktora i budżet. Poniższe próby oddzielają te zjawiska.

#### Czy nauczyciel powtarza decyzje?

Z 64 nowych partii walidacyjnych wylosowano 384 początkowo nietrafione korekty i 128 pozycji, w których aktor i MCTS zgadzali się co do pierwszego ruchu. Wymagano odtwarzalnej historii i liczników powtórzeń. Z wagami V10 z iteracji 44 wykonano od nowa po cztery wyszukiwania na każdej pozycji. Dwa miały niezależny szum Gumbela i budżet 192, a dwa kolejne wyłączony szum oraz odpowiednio 192 i 512 symulacji. Nie przenoszono drzewa ani wizyt. Każdy budżet sprawdzono w metadanych. Porównano najlepszy ruch z rozkładu treningowego z pierwotnym celem, niezależnie od ruchu zagranego w partii.

| Pierwotna decyzja | 192 z szumem A | 192 z szumem B | 192 bez szumu | 512 bez szumu |
|---|---:|---:|---:|---:|
| Korekta MCTS | 261/384 | 265/384 | 282/384 | 287/384 |
| Wybór zgodny z aktorem | 118/128 | 119/128 | 119/128 | 113/128 |

MCTS512 potwierdził 74,7% korekt (przybliżony przedział 95% od 70,1 do 79,4% z grupowaniem według partii). W 41 przypadkach wskazał pierwotny ruch aktora, a w 56 inny ruch. Przy przewadze Q z górnej ćwiartki walidacji potwierdził 76 z 90 korekt. Gdy docelowe prawdopodobieństwo ruchu było poniżej 0,70, potwierdził 37 z 68, a przy co najmniej 0,90 potwierdził 165 z 200. Wśród korekt powtórzonych w obu losowych wyszukiwaniach potwierdził 208 z 240, wśród pozostałych 79 ze 144. To miara stabilności tego samego nauczyciela. Nie ustala obiektywnej poprawności ruchów.

#### Pilotaż na wspólnych danych

Z 288 partii przeznaczono 96 do treningu, 64 do walidacji i 128 do końcowego testu. Każdy z 16 wariantów przeszedł jedną aktualizację z dwoma losowaniami minibatchy. Użyto tych samych wag i momentów AdamW, 22 528 pozycji replay, batcha 1024, 5% pobrań z bufora championa oraz produkcyjnego uśredniania końcowych wag. Przejście oznacza budżet równy rozmiarowi bufora. Pierwsze 22 kroki objęły 21 406 unikalnych pozycji głównego replay. Przy 44 i 66 krokach wykorzystano wszystkie 22 528. KL treningowe liczono na rzeczywiście pobranych świeżych korektach, a walidacyjne na tych samych 1618 korektach poza treningiem. Wynik dodatni oznacza zbliżenie rozkładu do celu MCTS.

| Ranking | Przejścia | Redukcja KL trening | Redukcja KL walidacja | Nowe trafienia na korektach | Utracone zgodne trafienia |
|---|---:|---:|---:|---:|---:|
| tanh, waga 0,75 | 1 | +0,01090 | −0,00703 | 40,5 | 68 |
| tanh, waga 0,75 | 2 | +0,02441 | −0,00799 | 52,5 | 70 |
| tanh, waga 0,75 | 3 | +0,04442 | −0,01112 | 60 | 88 |
| Bez rankingu | 3 | +0,02782 | −0,02441 | 63,5 | 90,5 |
| tanh, waga 0,25 | 3 | +0,03315 | −0,02037 | 59 | 90,5 |
| atan, waga 0,75 | 2 | +0,03041 | −0,00074 | 50,5 | 68 |
| atan, waga 0,75 | 3 | +0,05029 | −0,00439 | 62,5 | 92,5 |
| atan z pewnością | 2 | +0,03559 | +0,00342 | 55 | 71,5 |
| atan z pewnością | 3 | +0,05525 | +0,00102 | 64,5 | 88 |
| atan ważony tylko przewagą policy | 2 | +0,02711 | −0,00396 | 52,5 | 71,5 |

Wariant z pewnością łączył `correction_rank_curve: atan`, wagę rankingu 0,75 oraz `correction_confidence_weight: 1.0`. Korzysta z różnicy dwóch najwyższych prawdopodobieństw celu i zgodności Q najlepszego ruchu z Q korzenia. Dwa przejścia dały dodatni wynik KL na korektach w obu losowaniach, ale KL na wszystkich pozycjach walidacyjnych wzrosło średnio o 0,00300. Dlatego w dalszej części porównano również wariant z trzema przejściami i obie długości treningu bazowego.

#### Trzy skrócone iteracje z własnym self-play

Każdy wariant wznowiono z checkpointu V10 po iteracji 44. Pierwszą generację współdzielono. W kolejnych dwóch każdy wariant wygenerował własnymi wagami po 120 partii, z czego 96 trafiało do replay. Łącznie powstało 1248 partii i 100 177 pozycji. Średni rzeczywisty budżet self-play mieścił się w zakresie 190–192 symulacji w zależności od generacji. Bufor obejmował 22 528 pozycji. AdamW wykonał 132 lub 198 kroków bez pominięć. Nie zmieniano liczby wątków. Reanalizę, trudne starty i promocje pominięto. Test jest mniejszy od produkcyjnego RL84, gdzie jedna iteracja obejmowała 1000 partii i około 138 kroków.

W stałym teście 128 odłożonych partii było 10 573 pozycji, w tym 3273 korekty. Z nich 3233 nie były pierwszym wyborem sieci przed treningiem. Wyniki porównują koniec trzeciej aktualizacji z jej punktem odniesienia z iteracji 44. Znak dodatni oznacza poprawę KL.

| Ranking | Przejścia | KL korekt | KL pozostałych pozycji | Przejęte korekty | Utracone wcześniejsze trafienia zgodne z MCTS | Bilans top‑1 | Brier WDL ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| tanh | 3 | −0,01599 | −0,00285 | 194 | 283 | −3 | 0,43689 |
| tanh | 2 | −0,01010 | −0,00627 | 166 | 282 | −40 | 0,44000 |
| atan z pewnością | 2 | +0,00436 | −0,01271 | 174 | 260 | −24 | 0,43601 |
| atan z pewnością | 3 | −0,00063 | −0,01462 | 194 | 306 | −12 | 0,44450 |

Wariant z dwoma przejściami i `atan` poprawił redukcję KL korekt względem bazy o 0,02035 (przybliżony przedział 95% od 0,01424 do 0,02646). Na pozostałych pozycjach wynik pogorszył się o 0,00986 (od 0,00787 do 0,01185). Sama zmiana KL na korektach względem startu miała przedział od −0,00148 do +0,01020. Przedziały uwzględniają grupowanie pozycji według partii. Nie uwzględniają zmienności między przebiegami treningu. Brier WDL na starcie wynosił 0,43364.

#### Powtórzenie MCTS512 na końcowym teście

Spośród 3233 początkowych pomyłek 2640 spełniło kryteria odtworzenia historii i spójności etykiety z aktorem. Dla każdej wykonano 512 nowych symulacji bez szumu, z tymi samymi wagami z iteracji 44. Wyszukiwanie potwierdziło 2068 korekt (78,3%, przedział 95% od 76,8 do 79,9%). Przy docelowym prawdopodobieństwie poniżej 0,70 było to 295/465, a przy co najmniej 0,90 było to 1266/1471. Większy budżet nie jest niezależnym arbitrem.

| Ranking | Przejścia | Przejęte z 1068 potwierdzonych drugich wyborów | Przejęte z 1000 potwierdzonych dalszych wyborów | Potwierdzone przejęcia po wykluczeniu powtórzonych wejść |
|---|---:|---:|---:|---:|
| tanh | 3 | 136 | 12 | 107 |
| tanh | 2 | 111 | 13 | 91 |
| atan z pewnością | 2 | 129 | 11 | 106 |
| atan z pewnością | 3 | 129 | 10 | 104 |

Ostatnia kolumna wyklucza identyczne zakodowane wejścia z obu buforów iteracji 44 oraz ze wszystkich nowych pozycji skierowanych do treningu w dowolnym wariancie. Pozostały 2443 ponownie przeszukane pozycje. Filtr nie obejmował wcześniejszych danych IL ani całej historii replay. Nawet przy powtarzalnej decyzji MCTS ruch spoza pierwszej dwójki rzadko przejmował pierwsze miejsce.

W bazie z 121 korekt przejętych po pierwszej iteracji 71 nadal było pierwszym wyborem po trzeciej (58,7%). Dla dwóch przejść z `tanh` było to 59/94 (62,8%), dla dwóch z `atan` i pewnością 60/93 (64,5%), a dla trzech z `atan` i pewnością 71/126 (56,3%). Każdy wariant przejął inny zestaw korekt.

#### Pełne partie MCTS192 po trzeciej iteracji

W każdym meczu rozegrano te same 96 otwarć ze zmianą kolorów, łącznie 1728 partii. Użyto ziarna 716385 i 192 symulacji na ruch. Żadna partia nie została przerwana przez limit długości. Start to model z iteracji 44. Wynik liczy wygraną za jeden punkt i remis za pół. Przybliżone przedziały 95% wykorzystują odchylenie standardowe średnich wyników z par otwarć i mnożnik 1,96. Każdy końcowy wariant trenowano raz.

| Wariant | Przeciwnik | Wygrane / remisy / porażki | Punkty | Przedział 95% |
|---|---|---:|---:|---:|
| tanh × 3 | start | 59 / 52 / 81 | 44,27% | 38,1–50,5% |
| tanh × 2 | start | 69 / 63 / 60 | 52,34% | 47,0–57,7% |
| atan z pewnością × 2 | start | 66 / 46 / 80 | 46,35% | 40,4–52,3% |
| atan z pewnością × 3 | start | 64 / 46 / 82 | 45,31% | 39,0–51,6% |
| tanh × 2 | tanh × 3 | 59 / 69 / 64 | 48,70% | 43,5–53,8% |
| atan z pewnością × 2 | tanh × 3 | 60 / 67 / 65 | 48,70% | 42,9–54,5% |
| atan z pewnością × 3 | tanh × 3 | 70 / 51 / 71 | 49,74% | 43,9–55,6% |
| atan z pewnością × 2 | atan z pewnością × 3 | 78 / 53 / 61 | 54,43% | 48,4–60,4% |
| atan z pewnością × 2 | tanh × 2 | 65 / 57 / 70 | 48,70% | 42,8–54,6% |

Przeciwko modelowi startowemu dwa przejścia z `tanh` uzyskały o 8,07 p.p. więcej od trzech. Dokładny dwustronny test losowej zmiany znaku różnic dla tych samych otwarć dał p = 0,05175 przed korektą na wielokrotne porównania. Bezpośredni mecz tych wariantów dał 48,70% dla dwóch przejść. Wszystkie przedziały dla pojedynczych meczów obejmują 50%.

Pozostawiono domyślnie trzy przejścia, `tanh`, wagę rankingu 0,75 i wyłączone dodatkowe ważenie pewnością. Dwa przejścia z `tanh` wymagają o jedną trzecią mniej kroków optymalizatora przy stałym rozmiarze bufora. To kandydat do powtórzenia na pełnym budżecie z kilkoma ziarnami treningu. Wariant z `atan` i pewnością poprawiał dopasowanie rozkładu na korektach względem bazy kosztem pozostałych pozycji. Nie wykazał przewagi w grze.

### Mniejszy krok AdamW i zgodność WDL z Q

Po trzech krótkich iteracjach wariant z LR `6,25e-6` i `value_search_consistency = 0,20` zdobył **50,6% punktów przeciwko checkpointowi startowemu**. Wyniki nie potwierdziły wzrostu siły gry.

| Przeciwnik badanego wariantu | Próba 1 | Próba 2 | Łącznie W–R–P | Punkty i 95% przedział ufności |
| --- | ---: | ---: | ---: | ---: |
| Start, RL83 po 20. iteracji | 51,6% | 50,0% | 50–60–48 | 50,6% (44,9–56,4%) |
| LR `2,5e-5`, bez zgodności z Q | 58,6% | 48,4% | 53–62–45 | 52,5% (46,4–58,6%) |
| LR `6,25e-6`, bez zgodności z Q | 46,1% | 54,7% | 53–58–49 | 51,3% (45,0–57,5%) |

Każda próba zaczynała się od tych samych wag i stanu AdamW. W każdej iteracji jeden model grał obiema stronami 32 partie z MCTS192, a wszystkie warianty wykonywały po jednym przejściu po wspólnym, narastającym replay. W pierwszej próbie (seed 621920) dane generował badany wariant, w drugiej (621921) model z mniejszym LR bez zgodności z Q. Zebrano odpowiednio 7822 i 7385 pozycji. LR był stały, a `correction_confidence_weight` wynosiło zero.

Arena MCTS192 obejmowała 32 i 48 rozłącznych par otwarć ze zmianą kolorów. W drugim meczu przeciwko modelowi startowemu wyłączono jedną parę z nierozstrzygniętą partią. Przedziały t-Studenta obliczono z punktacji par otwarć. Opisują niepewność wyniku tych meczów. Dwie próby nie wystarczają do oceny zmienności między pełnymi treningami.

## Trening RL V9.9b

Wszystkie wyniki poniżej pochodzą z aren MCTS-192 po 384 partie na porównanie.

| Eksperyment | Wynik |
| --- | --- |
| A3/A4 · `challenge_delta` | 55,99% punktów przeciw baseline i 56,12% przeciw IL. Oba przedziały ufności były powyżej 50%. |
| E6 · `challenge_delta` i baseline, 70 iteracji | Oba warianty pokonały IL (54,69% i 54,04%). W bezpośrednim meczu `challenge_delta` zdobył 50,65% (95% CI 46,88–54,43%). Domyślny target pozostał bez zmian. |
| E8 · zgodność wartości z wyszukiwaniem, waga 0,10 | 54,17% przeciw baseline i 58,20% przeciw IL. Wyniki przekroczyły ustalone progi końcowej areny. Niezależne potwierdzenie do wdrożenia pozostało otwarte. |
| E9 · waga 0,10, nowy seed | 58,59% przeciw IL i 51,95% przeciw poprzedniemu najlepszemu modelowi (95% CI 47,66–56,12%). Porównanie z wariantem o wadze 0,0 pozostaje otwarte. |

## Wyszukiwanie

### V10 — wpływ Q na wybór ruchu

Obie strony korzystały z tych samych wag IL V10 z epoki 47 i z tego samego kodu wyszukiwania. Wariant testowy zwiększał `gumbel_c_scale` z 0,10 do 0,15 i ustawiał `gumbel_q_confidence_visits` na 1 zamiast 0. Odchylenie Q od wartości mieszanej było mnożone przez n/(n+1), gdzie n oznacza liczbę wizyt na krawędzi. Każde otwarcie rozegrano oboma kolorami. Budżety miały osobne zestawy otwarć.

| Symulacje na ruch | Pary otwarć | Wygrane–remisy–porażki | Punkty | Błąd standardowy po parach |
| ---: | ---: | ---: | ---: | ---: |
| 192 | 12 | 11–7–6 | 60,42% | 10,42 p.p. |
| 512 | 8 | 9–5–2 | 71,88% | 5,66 p.p. |

W dwóch zestawach łącznie 640 syntetycznych końcówek z maksymalnie trzema najlepszymi ruchami wyłączono tablice w wyszukiwaniu. Syzygy oceniało, czy ruch zachował najlepszy możliwy wynik WDL. Przy 192 symulacjach liczba takich decyzji wzrosła z 449 do 469, przy 512 z 513 do 520. Pierwszy zestaw służył również do przeglądu wariantów. Wyniki małych aren dotyczą ustawień wyszukiwania na jednym modelu. Nie mierzą zmiany Elo po treningu RL.

Po zmianie wyszukiwania sprawdzono wagi policy na 5498 pozycjach z 48 partii z losowo przypisanymi budżetami 64–320. Stała waga 1 dawała niższe KL na obu podziałach, ale na drugim obniżyła Top-1 z 56,28% do 55,82%. Została krzywa z wagą 1/6 dla 64, 0,5 dla 96 i 1 od 192 symulacji przy nominalnym budżecie 192.

### Solver, stabilność Q i szerokość Gumbel w V10

Testy wykonano na tym samym modelu IL z epoki 47, bez szumu w korzeniu i bez dostępu wyszukiwania do Syzygy. W ośmiu pozycjach K+H przeciw K z matem w dwóch ruchach niezależnie sprawdzono legalne odpowiedzi obrońcy w znalezionych liniach.

| Budżet | Ruch prowadzący do mata w dwóch bez solvera | Z solverem | Udowodnione wygrane z solverem, także dłuższe |
| --- | ---: | ---: | ---: |
| 192 | 1/8 | 3/8 | 3/8 |
| 512 | 1/8 | 4/8 | 7/8 |

Solver propaguje wynik partii, więc może wybrać dłuższą drogę do mata. W profilu V10 włączono `solver_enabled`. Na osobnej próbie 320 końcówek z czterema lub pięcioma bierkami (seed 523) przy MCTS192 oba warianty zachowały najlepszy wynik WDL w 230 pozycjach. Syzygy służyło do oceny ruchów po wyszukiwaniu. Próba obejmowała pozycje z różnymi wynikami legalnych ruchów i najwyżej trzema optymalnymi ruchami.

Przy włączonym solverze ostrożne zawężanie listy kandydatów zmieniło szerokość w 38 pozycjach i dało 228/320. Osobno sprawdzono tłumienie Q na podstawie liczby różnych liści i zmian oceny między etapami. Trafność pierwszego ruchu celu policy pozostała na poziomie 229/320, a średnia masa na najlepszych ruchach spadła z 70,27% do 70,24%. Obie opcje pozostają wyłączone (`gumbel_adaptive_width`, `gumbel_target_q_evidence`). Te pomiary nie określają zmiany Elo.

### Pełne partie V10 z solverem

Obie strony korzystały z tych samych wag IL z epoki 47 i osobnych drzew. Zmieniano tylko `solver_enabled`. Dla każdego budżetu rozegrano po dwie partie z zamianą kolorów na pierwszych 12 debiutach zestawu ewaluacyjnego. Wyłączono szum i dynamiczny przydział symulacji. Obie strony miały dostęp do tych samych tablic Syzygy. Wszystkie partie zakończyły się przed limitem 320 półruchów.

| Budżet | Wygrane / remisy / porażki solvera | Punkty | 95% przedział bootstrapowy |
| --- | ---: | ---: | ---: |
| MCTS192 | 7 / 10 / 7 | 50,0% | 41,7–58,3% |
| MCTS512 | 7 / 8 / 9 | 45,8% | 31,3–58,3% |

Przedziały obliczono z rozkładu średniej przy losowaniu całych par debiutowych ze zwracaniem. Przy 12 parach są orientacyjne. Wyniki nie potwierdzają przewagi solvera w pełnych partiach. W 39 decyzjach przy MCTS192 i 23 przy MCTS512 solver wskazał ruch na podstawie dowodu. Część tych wskazań mogła pokrywać się z pierwotnym wyborem wyszukiwania.

### V10 po trzech małych iteracjach RL

Oba przebiegi zaczynały od IL z epoki 47. W każdej iteracji aktualna sieć grała obiema stronami w 16 partiach self-play z dynamicznym budżetem wokół 192 symulacji. Dwie całe partie trafiały do walidacji. AdamW wykonywał trzy przejścia po rosnącym replay przy LR 0,000025 i `value_search_consistency` równym 0. Był to eksperyment w pamięci, bez promocji, reanalizy i zapisu wag do produkcyjnych checkpointów.

W pierwszej iteracji stary podział tworzył paczki 1024 i 12. Przy tej samej kolejności 1036 próbek podział 518 i 518 obniżył maksymalną normę gradientu przed clippingiem z 15,47 do 2,71. Oba warianty wykonały sześć kroków. Na tych samych 142 pozycjach walidacyjnych KL policy wyniosło odpowiednio 1,5190 i 1,5152, a entropia krzyżowa WDL 1,2930 i 1,2910. Od drugiej iteracji modele generowały własne partie, więc różnice obejmują też inne dane treningowe.

W obu przebiegach wykonano 24 kroki bez pominięć. Pierwszy zgromadził 3005 pozycji treningowych i 431 walidacyjnych, drugi 3161 i 459. Po każdej iteracji sieć bez wyszukiwania grała 48 partii z modelem startowym. W pierwszym przebiegu zdobywała kolejno 51,0%, 51,0% i 58,3% punktów, w drugim 49,0%, 49,0% i 41,7%. Poniżej wyniki po trzeciej iteracji. W arenach MCTS obie strony używały solvera i tych samych 12 par debiutowych co w teście solvera.

| Podział paczek | Gra | Wygrane / remisy / porażki RL | Punkty | 95% przedział bootstrapowy |
| --- | --- | ---: | ---: | ---: |
| Dotychczasowy | Sama sieć | 18 / 20 / 10 | 58,3% | 47,9–68,8% |
| Dotychczasowy | MCTS192 | 6 / 7 / 11 | 39,6% | 25,0–54,2% |
| Dotychczasowy | MCTS512 | 7 / 4 / 13 | 37,5% | 20,8–56,3% |
| Wyrównana końcówka | Sama sieć | 8 / 24 / 16 | 41,7% | 30,2–53,1% |
| Wyrównana końcówka | MCTS192 | 5 / 3 / 16 | 27,1% | 12,5–45,8% |
| Wyrównana końcówka | MCTS512 | 5 / 8 / 11 | 37,5% | 18,8–56,3% |

Na pierwszych 12 parach debiutowych sama sieć zdobyła odpowiednio 60,4% i 39,6%. Na stałej próbce walidacyjnej KL policy spadło z 1,5594 do 1,4940 i 1,5038, a błąd WDL z 1,2904 do 1,2871 i 1,2717. Poprawa tych miar nie wystarczyła do uzyskania przewagi w grze z MCTS. Wycofano eksperyment z wyrównywaniem paczek. To pojedyncze krótkie przebiegi. Przedziały opisują zmienność między debiutami i nie uwzględniają losowości kolejnych treningów.

### Rozdzielenie policy i value w V10

Odtworzono trzy iteracje na tych samych seedach. Łącznie 42 partie dały 3005 pozycji treningowych, a 6 osobnych partii dało 431 pozycji walidacyjnych. W MCTS192 porównano wyjścia dwóch kompletnych modeli z tym samym modelem IL. Przy mieszaniu wyjść każda sieć liczyła własny trunk. Sprawdzono zgodność obu wyjść z oryginalnymi predykcjami na 431 pozycjach.

| Policy | Value | Wygrane / remisy / porażki | Punkty | 95% przedział dla par |
| --- | --- | ---: | ---: | ---: |
| RL | IL | 5 / 13 / 6 | 47,9% | 35,4–60,4% |
| IL | RL | 5 / 9 / 10 | 39,6% | 25,0–56,3% |

Na osobnym zbiorze 256 końcówek (seed 610, MCTS192, Syzygy wyłącznie do oceny) kolejność była odwrotna. Policy IL z value RL zachowało najlepsze WDL w 194 pozycjach, a policy RL z value IL w 183. Pełny model IL uzyskał 189, a RL 185 trafień. Nie można przypisać całej regresji jednej głowicy.

W kolejnych generacjach 49,4%, 36,7% i 20,8% pozycji treningowych pochodziło z remisów. Po złączeniu danych było to 36,1%. Pierwsza generacja trafiła do trzech iteracji, druga do dwóch, ostatnia do jednej. W efekcie 40,7% z 18 300 pobrań pochodziło z remisów. Walidacja zawierała tylko dwie remisowe partie i 24,1% pozycji remisowych. Te proporcje opisują próbę i nie wyznaczają docelowego odsetka remisów.

Próg normalizacji Q wynosił 0,25 dla IL i po każdej iteracji. Średnie prawdopodobieństwo najlepszego legalnego ruchu spadło z 51,7% do 42,0%, a entropia wzrosła z 1,42 do 1,76 nata. Sprawdzono temperatury WDL 0,75, 1, 1,25, 1,5 i 2. Na całym zbiorze dla obu modeli najniższy błąd dawało 1, ale na pierwszych dwóch partiach najlepsze było 2, a na pozostałych czterech 0,75.

Kolejne warianty trenowano na zamrożonym replay z tymi samymi indeksami w 24 krokach AdamW. Warianty jednego zadania zachowywały wspólny trunk i One-BN, z wyłączonymi celami ruchów do końca, odpowiedzi i search Q. W pozostałych obowiązywał profil RL. KL i entropię krzyżową WDL obliczono bez ważenia na 431 pozycjach.

| Wariant | KL policy | Błąd WDL | Średnia prognoza remisu |
| --- | ---: | ---: | ---: |
| IL przed treningiem | 1,3779 | 1,0265 | 25,0% |
| Bazowy LR 0,000025 | 1,3169 | 1,0279 | 30,0% |
| Tylko policy | 1,3276 | 1,0397 | 25,1% |
| Tylko value | 1,3684 | 1,0808 | 41,5% |
| LR 0,0000125 | 1,3189 | 1,0272 | 27,1% |
| Bazowy LR i spójność Q 0,20 | 1,3145 | 1,0281 | 30,0% |
| LR 0,0000125 i spójność Q 0,20 | 1,3178 | 1,0269 | 27,1% |

Przy MCTS192 model z niższym LR zdobył przeciw IL 43,8% punktów (5/11/8, przedział dla par 31,3–56,3%), a po dodaniu spójności Q 0,20 uzyskał 37,5% (7/4/13, 20,8–54,2%). Każdy wariant grał 12 par. Porównanie dotyczy powtórnego treningu na tych samych danych, bez regeneracji partii po zmianie parametrów.

Na oryginalnym modelu po RL porównano też skalę Gumbel z domyślną wartością 0,15. Przy 0,10 było 182/256 trafień w końcówkach i 42,7% punktów w pełnych partiach (14/13/21, przedział 33,3–53,1%). Przy 0,20 było 189/256 trafień i 36,5% punktów (13/9/26, przedział 24,0–50,0%). Każde porównanie obejmowało 24 pary debiutowe. Oba warianty zachowały wagi modelu, solver i budżet MCTS192. Pozostawiono skalę 0,15.

### Koszt obliczeń w kroku treningowym RL

Na RTX 5060 Ti w teście 1024 pozycji, 4672 akcji i 46 miejsc na ruchy legalne obliczenie CE, składnika rankingowego i gradientu jednej głowicy BF16 zajmowało 3,22–4,00 ms przed zmianą i 1,83–1,87 ms po zmianie. Szczyt dodatkowej pamięci GPU w tym fragmencie spadł z 57,11 do 19,76 MiB. Osobno zmierzony czas redukcji statystyk WDL spadł z 1,68 do 0,71 ms. To mikrotesty fragmentów kroku, bez pomiaru czasu całej iteracji. Kolejność operacji w BF16 może zmienić zaokrąglenia gradientów.

### V10 — selekcja pozycji i stabilność korekt

Pierwsza próba objęła 48 partii z trzech generacji. Sprawdzono legalność ruchów i zgodność WDL z perspektywą gracza na ruchu dla 5380 pozycji. Partie skończyły się przez mat (24), trzykrotne powtórzenie (9) albo rozstrzygnięcie Syzygy (15). Przy odbiciu poziomym 4442 pozycji bez praw roszady zgadzały się zbiory 116 843 legalnych ruchów i legalność 4394 zapisanych odpowiedzi.

Przed poprawką selektor nie dostawał znacznika dowodu z historii gry. Zachował 63 z 77 wygranych pozycji potwierdzonych przez wyszukiwanie. Po przekazaniu znacznika zachował 77 z 77 przy tej samej liczbie 3651 próbek. W drugim przebiegu, już przy generowaniu nowych gier, zachował 61 z 61. Ochrona mieści się w limicie na partię. Przy większej liczbie dowodów niż miejsc zostają tylko pozycje z dowodem.

Z pierwszej próby wydzielono 42 partie treningowe i 6 walidacyjnych. Warianty trenowano od modelu IL z epoki 47 na zamrożonych trajektoriach, z ponownym wyborem pozycji treningowych. Walidacja obejmowała wszystkie 629 pozycji z odłożonych partii. Przy 3 przejściach przez rosnący bufor próbki kolejnych generacji trafiły do treningu 9, 6 i 3 razy. Łącznie 3225 pozycji dało 19 179 pobrań i 27 kroków AdamW przy stałym LR 0,000025.

| Wariant | Top-1 policy | KL policy | CE WDL |
| --- | ---: | ---: | ---: |
| IL | 53,6% | 1,004 | 1,045 |
| Ochrona dowodów, 50% miejsc na KL | 53,4% | 1,037 | 0,969 |
| Tylko pokrycie faz i ochrona dowodów | 54,2% | 1,010 | 0,963 |
| 25% miejsc na KL | 53,9% | 1,029 | 0,965 |
| 100% miejsc na KL | 55,2% | 1,049 | 0,970 |
| Wagi próbek malejące o połowę na generację | 53,9% | 1,037 | 0,981 |
| Wagi tylko dla value malejące o połowę na generację | 53,9% | 1,034 | 0,984 |
| Potęgowanie policy do 1,25 i normalizacja | 53,3% | 1,035 | 0,969 |
| Obie wagi One-BN po 0,50 | 53,1% | 1,033 | 0,942 |
| Bez celu odpowiedzi | 53,1% | 1,049 | 0,960 |
| Bez rankingu korekt | 53,7% | 1,006 | 0,959 |
| Wyrównanie ostatnich paczek | 54,2% | 1,053 | 0,957 |
| Wyrównanie i ranking 0,25 | 53,7% | 1,024 | 0,953 |
| Wyrównanie bez rankingu | 53,7% | 1,010 | 0,950 |
| Wyrównanie i obie wagi One-BN po 0,50 | 53,9% | 1,038 | 0,936 |
| Wyrównanie i spójność Q 0,20 | 53,6% | 1,053 | 0,956 |
| Wyrównanie i waga pewności korekt 1,00 | 53,9% | 1,068 | 0,960 |

Przy 1036 pozycjach ostatnia paczka liczyła 12 próbek i dostawała pełny krok AdamW. Po połączeniu z poprzednią i równym podziale obie liczyły po 518 próbek. W całym eksperymencie średnia norma gradientu policy na końcach przejść spadła z 4,99 do 1,68, a maksimum ze wszystkich kroków z 9,42 do 2,38. Pomiar obejmuje 2 379 456 parametrów wspólnych dla policy i value, z celem odpowiedzi po stronie policy. Średni cosinus przed wyrównaniem wynosił +0,016. Powtórzenie treningu po wyrównaniu z wyłączoną diagnostyką dało identyczne wagi.

W MCTS192 przeciw IL wariant przed wyrównaniem zdobył 18,8% punktów (3/3/18), po wyrównaniu 45,8% (9/4/11), a po dodatkowym wyłączeniu rankingu 47,9% (7/9/8). Każdy wariant grał 12 par. Na osobnym zestawie 256 końcówek z wyłączonymi tablicami w wyszukiwaniu IL uzyskał 175 trafień według WDL Syzygy, a wariant przed wyrównaniem 187. Lepszy wynik w końcówkach nie wystarczył do przewidzenia wyniku pełnych partii.

### V10 — trzy iteracje z odświeżaniem aktora

Druga próba objęła 48 nowych partii z dynamicznym budżetem wokół 192 symulacji. Po każdej iteracji model generował kolejną porcję danych. Użyto 3170 pozycji do treningu, a 449 z sześciu oddzielnych partii do wspólnej oceny. To mały eksperyment ze stałym LR 0,000025 i bez bramki promocji. Każdy wynik bez wyszukiwania pochodzi z 48 partii przeciw wyjściowemu IL.

| Sieć | Trafione korekty | Trafienia przy zgodności MCTS i prioru | KL policy | CE WDL | Prognoza remisu | Punkty bez MCTS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| IL | 2/190 | 203/210 | 1,221 | 1,014 | 27,4% | — |
| RL 1 | 3/190 | 207/210 | 1,205 | 1,015 | 28,0% | 52,1% |
| RL 2 | 7/190 | 201/210 | 1,191 | 1,026 | 32,2% | 49,0% |
| RL 3 | 13/190 | 197/210 | 1,189 | 1,036 | 34,9% | 49,0% |

Odsetek pozycji remisowych w walidacji wyniósł 25,4%. Średnie prawdopodobieństwo najlepszego legalnego ruchu spadło z 54,6% do 42,5%. Pozostałe 49 pozycji to zmiany ruchu niespełniające kryteriów korekty rankingowej. Pozycje z jednej partii są zależne, więc sześć gier daje bardzo niepewny obraz kalibracji.

Na tych samych 128 korektach pierwszej generacji wykonano cztery reanalizy przed filtrowaniem wyników. Przy minimum 192 symulacji (średnio 206,1) IL potwierdził 93 ruchy, a RL 3 potwierdził 88. Przy 512 symulacjach odpowiednio 89 i 86. W połowie o niższym KL model RL 3 przy 512 potwierdził 46 z 64, w połowie o wyższym KL 40 z 64. Dla niższego i wyższego przyrostu Q wyniki wyniosły 39 i 47 z 64. To pomiar powtarzalności decyzji. Nie rozstrzyga, który ruch był silniejszy.

W każdej serii ostatnia sieć grała z IL z tego samego punktu startowego. Obie strony używały tego samego budżetu i solvera. Przedziały 95% obliczono bootstrapem po 12 kompletnych parach z zamianą kolorów. Seria B korzystała z kolejnych debiutów i objęła poprawki promocji oraz dokładnych etykiet Syzygy. Zmieniły się zarówno debiuty, jak i kod, więc różnica między seriami nie mierzy wpływu samej poprawki.

| Seria | Budżet | Wygrane / remisy / porażki | Punkty RL 3 | Przedział 95% |
| --- | ---: | ---: | ---: | ---: |
| A | 192 | 8 / 5 / 11 | 43,8% | 31,3–54,2% |
| A | 512 | 5 / 6 / 13 | 33,3% | 16,7–52,1% |
| B | 192 | 7 / 6 / 11 | 41,7% | 27,1–54,2% |
| B | 512 | 9 / 3 / 12 | 43,8% | 25,0–64,6% |

Zmiana temperatury logitów policy na 0,8 przy niezmienionym value obniżyła KL policy do 1,172. W serii B przy MCTS192 dała 8/4/12, ponownie 41,7% punktów. Nie potwierdzono poprawy siły gry po RL ani korzyści ze zmiany temperatury.

Osobno wybrano 41 końcówek, w których według lokalnych tablic Syzygy gracz mógł zremisować lub przegrać. Przy 32 symulacjach wybrany ruch zachowywał remis we wszystkich przypadkach. Przed poprawką cel policy zachowywał dodatnią masę na przegrywających ruchach we wszystkich 41 pozycjach. W ośmiu brakowało wybranego ruchu w słowniku odwiedzin. Po poprawce wszystkie 41 celów zachowuje wyłącznie remisy, wartości Q wynoszą zero i wybrany ruch jest obecny bez doliczania fikcyjnych wizyt. To celowo dobrane przypadki graniczne, a ich częstość w normalnych partiach pozostaje nieznana.

### V10 — przyswajanie korekt i utrata wcześniejszych trafień

W dwóch krótkich przebiegach od IL z epoki 47 sieć po każdej z trzech iteracji generowała kolejne dane. Każdy przebieg objął 48 partii self-play, dynamiczny budżet wokół 192 symulacji, 27 kroków AdamW i stały LR 0,000025. W 24 partiach MCTS192 przeciw IL zwykły RL uzyskał 10/2/12 (45,8%), a RL z wagami KL po 10 dla policy i WDL uzyskał 5/11/8 (43,8%). Podział walidacyjny zależał jeszcze od kolejności zakończenia partii. W drugiej i trzeciej iteracji w obu przebiegach do walidacji trafiały inne identyfikatory mimo tego samego ziarna.

Po zmianie podział zależy od ziarna iteracji i identyfikatora partii. Przed losowaniem do audytu pozycje są porządkowane według generacji, partii i numeru półruchu. Daje to powtarzalne porównania dla tych samych zachowanych danych i identyfikatorów. Sam przebieg self-play może się różnić.

#### Porównanie na wspólnych danych

Połączyłem zapisane partie obu przebiegów, licząc wspólną pierwszą generację raz. Każdy wariant rozpoczął od tego samego IL i dostał te same trzy kolejne porcje danych. Do treningu trafiło 5481 pozycji z 70 partii, do walidacji 732 pozycje z 10 partii. Podział powstał po wygenerowaniu danych. W tym porównaniu aktorzy generujący partie byli wspólni dla wszystkich wariantów. Wynik dotyczy uczenia na ustalonym replay.

W pracy [Experience Replay for Continual Learning](https://proceedings.neurips.cc/paper/2019/hash/fa7cdfad1a5aaf8370ebeda47a1ff1c3-Abstract.html) autorzy CLEAR wykorzystują odtwarzanie wcześniejszych zachowań do ograniczenia zapominania. W tym eksperymencie kara KL porównuje odpowiedzi ucznia z zamrożoną kopią z początku danej iteracji na tych samych wejściach. Pomija pozycje z udowodnionym celem policy. Obie wagi domyślnie wynoszą zero. Przy zerowych wagach trener pomija tworzenie kopii i jej dodatkowy forward.

| Wariant po 36 krokach | Trafienia ogółem | Korekty MCTS | Zgodność MCTS z priorem | KL policy ↓ | CE WDL ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| IL przed treningiem | 336/732 | 3/277 | 328/340 | 1,105 | 0,885 |
| RL bez kary KL | 343/732 | 23/277 | 308/340 | 1,068 | 0,858 |
| RL z wagami KL 10 i 10 | 341/732 | 10/277 | 325/340 | 1,085 | 0,874 |

W grupie korekt zwykły RL zyskał 22 trafienia i stracił 2. Przy wcześniejszej zgodności MCTS i prioru zyskał 9 i stracił 29. Z karą KL te liczby wyniosły odpowiednio +8/−1 i +4/−7. Pozostałe 115 pozycji nie należy do żadnej z tych grup. Trafienie oznacza zgodność najlepszego legalnego ruchu sieci z celem treningowym. Samo w sobie nie przesądza o jakości ruchu.

W panelu iteracji wiersz `transfer` pokazuje liczbę zyskanych i utraconych trafień. Pełne wyniki zapisują się w `train_exposures_json.holdout_policy_transfer`. Dla 448 pozycji w porcjach po 128 mediana czasu audytu na GPU spadła z 65,0 do 52,3 ms po zgrupowaniu transferów na CPU. Pomiar obejmował 24 powtórzenia na wariant z pełnym V10 i kalibracją WDL. Dotyczy samego audytu.

#### Partie przeciw IL

Obie strony grały z tym samym budżetem i w obu kolorach. Każda seria obejmuje 96 partii na tych samych 48 debiutach. Przedziały 95% wyznaczyłem bootstrapem po pełnych parach, bez korekty na dobór wariantów. Wyniki dotyczą modeli uczonych na wspólnych danych.

| Wariant | Wyszukiwanie | Wygrane / remisy / porażki | Punkty | Przedział 95% |
| --- | --- | ---: | ---: | ---: |
| RL bez kary KL | bez MCTS | 40 / 23 / 33 | 53,6% | 43,8–63,5% |
| RL z KL 10 i 10 | bez MCTS | 36 / 40 / 20 | 58,3% | 51,0–66,1% |
| RL bez kary KL | MCTS192 | 32 / 27 / 37 | 47,4% | 39,1–55,7% |
| RL z KL 10 i 10 | MCTS192 | 38 / 26 / 32 | 53,1% | 44,3–61,5% |

W pierwszej połowie debiutów przy MCTS192 wynik zwykłego RL wyniósł 49,0%, a wariantu z KL 55,2%. W drugiej połowie było to odpowiednio 45,8% i 51,0%. Wynik z KL był wyższy o 5,7 pkt proc. na całym zestawie, z przedziałem 95% dla różnicy od −7,3 do +18,8 pkt proc. Poprawy siły gry z wyszukiwaniem nie udało się potwierdzić. Obie kary pozostają wyłączone w ustawieniach domyślnych.

W osobnym przeglądzie bez MCTS na 96 partiach na wariant zwykły RL zdobył 56,8%, a KL 10 i 10 uzyskał 57,8%. Część debiutów pokrywa się z powyższą tabelą. Czterokrotnie mniejszy LR dał 46,9%, jedna epoka zamiast trzech 44,8%, samo KL dla WDL z wagą 10 dało 51,0%, a obie wagi po 3 dały 49,0%. Ograniczenie kary policy tylko do zgodnych pozycji przy wagach 10 i 10 dało 54,7%. Próby te służyły do wyboru wariantów.

### V10 — czas inferencji i kroku RL na RTX 5060 Ti

Przetestowałem opcjonalny tryb serwera V10 z dwoma buforami wejściowymi w pamięci przypiętej. Dotychczasowy wątek przygotowuje następną porcję, a zdarzenie CUDA chroni dane trwającego transferu. Dla 384 pozycji po 84 płaszczyzny FP16 oba bufory zajmują łącznie około 7,9 MiB pamięci hosta na serwer.

W teście skompilowanego serwera BF16 dziewięć kanałów pamięci współdzielonej otrzymywało ten sam cykl czterech zestawów zapytań o różnych rozmiarach. Jeden producent odtwarzał ruch wszystkich kanałów. Dla każdego limitu po rozgrzewce wykonałem osiem serii po 100 zestawów, przełączając wariant w obrębie tego samego procesu. Wynik to suma pozycji podzielona przez czas obsługi czterech serii danego wariantu. W kontrolowanych próbkach zgadzały się skróty logitów policy i WDL.

| Limit porcji | Poprzedni transport | Podwójny bufor | Zmiana |
| --- | ---: | ---: | ---: |
| 192 | 48 199 poz./s | 49 893 poz./s | +3,5% |
| 384 | 41 203 poz./s | 48 365 poz./s | +17,4% |

W krótszych pomiarach limitu 192 w oddzielnych procesach wyniki były praktycznie równe (48 709 i 48 404 poz./s). Powyższe liczby dotyczą zapytań do serwera. Jedna pozycja rozgrywana w self-play generuje wiele takich zapytań.

W samym self-play wyższa przepustowość serwera nie wystarczyła. Przy automatycznym doborze porcji dwie serie po 54 partie dla każdego wariantu wybrały różne limity (320 i 256). Powtórzyłem pomiar na jednym skompilowanym serwerze z limitem 256 i dziewięcioma workerami, w kolejności A, B, B, A. W czterech seriach po 72 partie po odjęciu czasu uruchomienia poprzedni transport dał 156,5 rozegranej pozycji na sekundę, a pamięć przypięta 152,8. Przy 576 rozpoczętych partiach na serię z limitem 16 półruchów było to odpowiednio 254,0 i 247,2. Druga próba mierzy obciążenie debiutowe przy 64 aktywnych partiach na workera. Parametr `pinned_staging_enabled` pozostaje domyślnie wyłączony.

W automatycznym trybie lokalnego MCTS192 dla wielu korzeni V10 do utworzenia [grafu CUDA](https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-graphs) potrzeba dziesięciu obserwacji dokładnego rozmiaru porcji. Zachowano limit 13 grafów i 4% pamięci GPU na model. W 60 wywołaniach obejmujących 960 decyzji liczba odtworzeń grafu wzrosła z 754 do 1178 na 2718 wywołań sieci. Przed zmianami wyszukiwanie trwało 37,1 s. Po zmianie doboru grafów trwało 36,1 s, a po dodatkowej optymalizacji kodowania planszy 31,5 s. Dla wszystkich trzech przebiegów zgadzał się skrót ruchów, wizyt i Q. To pojedyncze porównanie lokalnego wyszukiwania. Arena korzystająca z centralnego serwera ma osobną ścieżkę inferencji.

Przy kodowaniu planszy V10 pomijam przejście po przodkach, gdy licznik półruchów wyklucza nawet jedno powtórzenie. Jeśli historia jest nieznana, nadal zwracany jest stan nieznany. Prawa do roszady korzystają z gotowego odwzorowania wszystkich 16 kombinacji. W próbie 8380 pozycji wyniki pozostały zgodne, w tym 64 pozycje z jednym i 15 z co najmniej dwoma wcześniejszymi wystąpieniami.

Po optymalizacji kodowania trzy kolejne próby po 576 początków partii z poprzednim transportem dały łącznie 277,8 poz./s wobec 254,0 poz./s wcześniej (+9,4%). Suma czasu kodowania bieżącej planszy przez dziewięć workerów spadła średnio z 18,36 do 10,71 s na serię. Każda seria obejmowała 5559 rozegranych pozycji i używała dynamicznego budżetu wokół 192 symulacji. Podane szybkości pomijają rozruch serwera i workerów.

Dwie serie po 72 pełne partie z docelowym kodowaniem dały 16 292 rozegrane pozycje w 93,55 s po odjęciu rozruchu. Wcześniejsze dwie serie przy tym samym transporcie i limicie 256 dały 16 291 pozycji w 104,07 s. Przepustowość wyniosła odpowiednio 174,1 i 156,5 poz./s (+11,2%). Wszystkie partie zostały ukończone bez restartów workerów. Przebiegi self-play różniły się pozycjami. Są to krótkie pomiary etapów bez areny promocyjnej i zapisu checkpointu.

Walidacja historii przetwarza wszystkie ramki równocześnie. Dla 1024 pozycji FP16 mediana czasu na CPU spadła z 5,96 do 4,99 ms. Sprawdziłem zgodność również dla pustych historii, brakujących ramek, danych zakodowanych liczbami całkowitymi i uszkodzonych wartości liczników.

Na replayu RL83 po 44 krokach AdamW wszystkie tensory modelu były identyczne. Mediana czasu kroku spadła z 43,6 do 42,4 ms przy 128 pozycjach oraz ze 101,4 do 100,2 ms przy 1024. Pomiar obejmował trenera bez zewnętrznego kalkulatora metryk. Zysk czasowy jest niewielki.

### Inferencja V10 po zmianie wag

Na RTX 5060 Ti z modelem IL z epoki 47 ponowne wywołanie `eval()` po załadowaniu wag wyłączało w ośmiu blokach użycie gotowych filtrów przez `torch.compile`. Serwer pozostaje teraz w trybie ewaluacji i odświeża 16 filtrów w dotychczasowych buforach. Konwolucje 3×3 i 1×1 są sumowane w FP32. Przy stałym autocast BF16 serwer przechowuje w BF16 wyłącznie wynik sumowania tych filtrów. Pozostałe parametry zachowują swoją precyzję.

W porównaniu ze skompilowanym modelem z filtrami FP32 wszystkie logity policy i WDL były identyczne dla dziewięciu rozmiarów od 1 do 384 oraz czterech kolejnych stanów wag. Próba objęła zmianę 165 tensorów zmiennoprzecinkowych i przywrócenie checkpointu. Odrzuciłem wariant z wcześniejszą konwersją wszystkich konwolucji i warstw liniowych do BF16, bo po wczytaniu zmodyfikowanych wag FP32 zmieniał część logitów.

W teście serwera z dziewięcioma klientami, pamięcią współdzieloną i limitem 256 pierwsza seria żądań po pierwszej zmianie wag zajęła 1,028 s przed poprawką i 9,5 ms po niej. Wcześniej liczba grafów Dynamo wzrastała z dwóch do trzech. Po poprawce pozostały dwa grafy przez pięć podmian wag. Po rozgrzaniu w tych pięciu seriach przepustowość wzrosła z 54 610 do 56 031 ocen sieci na sekundę (+2,6%). Dla 24 kontrolnych grup żądań wyniki po zmianie były zgodne z referencją używającą gotowych filtrów FP32. W trzech grupach po celowej zmianie wag skróty odpowiedzi różniły się od starej ścieżki ponownie składającej filtry w każdym wywołaniu. Przy każdej podmianie pomijałem pierwsze dziesięć grup żądań, następnie mierzyłem 70. Dane wejściowe w tym teście były syntetyczne.

W trzech seriach po 576 początków partii z limitem 16 półruchów, dziewięcioma workerami i stałym limitem batcha 256 każdy wariant rozegrał 16 677 pozycji przy dynamicznym budżecie wokół MCTS192. Po odjęciu rozruchu czas spadł z 60,17 do 57,32 s, a przepustowość wzrosła z 277,2 do 290,9 poz./s (+5,0%). Największa różnica przypadła na pierwszą serię po przeładowaniu modelu (21,27 wobec 19,04 s). W trzeciej było to 19,41 wobec 19,04 s.

W dłuższych partiach nie potwierdziłem przyspieszenia self-play. Przy domyślnej automatyce w dwóch seriach po 72 partie przed zmianą było 173,1 poz./s, po zmianie 164,7 poz./s. Automat wybrał odpowiednio 320 i 384. Przy stałym limicie 256 uzyskałem 168,6 poz./s wobec 174,1 we wcześniejszej próbie. W obu nowych przebiegach po jednej partii ze 144 dotarło do limitu ruchów. Nie było restartów workerów. Różne przebiegi i długości partii utrudniają oddzielenie kosztu inferencji od czasu oczekiwania na ostatnie gry. We wszystkich porównaniach self-play odjąłem rozruch i zachowałem liczbę workerów oraz budżet MCTS.

W lokalnej inferencji [graf CUDA można odtworzyć na strumieniu wywołującym](https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-graphs). Przy synchronizacji po każdym wywołaniu mediana czasu spadła z 505 do 463 µs dla jednej pozycji i z 725 do 686 µs dla 16 pozycji. Sprawdziłem też wyniki po naprzemiennych wywołaniach na dwóch strumieniach oraz po zwolnieniu i odtworzeniu grafu.

### Partie kończące się w różnym czasie i odzyskiwanie replayu

Na RTX 5060 Ti porównałem dwa zestawy rozmiarów wejścia GPU w kolejności A–B–B–A na tym samym serwerze. Model V10 z epoki 47 IL, dziewięć workerów, dynamiczny budżet wokół MCTS192 i czas oczekiwania 0,5 ms pozostały stałe. Wariant B dodawał rozmiary 16 i 96. Każda seria obejmowała 72 partie z normalnym limitem ruchów albo 576 początków partii z limitem 16 półruchów. Przepustowość oznacza sumę rozegranych pozycji podzieloną przez czas self-play po odjęciu rozruchu.

| Warunki | A (poz./s) | B (poz./s) | Zmiana |
|---|---:|---:|---:|
| Stały limit 256, pełne partie | 173,2 | 180,6 | +4,3% |
| Stały limit 256, początki partii | 291,8 | 294,3 | +0,9% |
| Automatyka do 384, pełne partie | 175,2 | 175,1 | −0,1% |

Przy limicie 256 na tych samych zarejestrowanych rozmiarach żądań wariant B wymagał o 5,9% mniej wierszy wejściowych GPU w pełnych partiach. Dla początków partii różnica wynosiła tylko 0,5%. Dodatkowe rozmiary włączyłem wyłącznie dla limitu 256. Domyślna automatyka do 384 w tym teście wybrała cel 192. Zachowałem jej dotychczasowe rozmiary, bo dodatkowe grafy nie poprawiły przepustowości. Długości partii różniły się między seriami, więc nie można z tych prób wyliczyć stałego przyspieszenia całego treningu.

W osobnej próbie zasymulowałem utratę ostatniej paczki po wyczerpaniu kolejki. Worker otrzymał zamkniętą listę z jedną brakującą partią i nowym ziarnem losowania. W drugiej próbie zaginęło tylko końcowe podsumowanie workera. W obu przypadkach oznaczono statystyki jako niepełne. W trzeciej serii ten sam serwer i pula workerów pracowały normalnie. Każda seria dostarczyła dokładnie 27 różnych identyfikatorów partii. Test używał paczek po dwie partie i limitu 16 półruchów.

Na koniec przeprowadziłem dwie serie po 72 partie z limitem batcha 256. Po każdej serii wykonałem cztery kroki AdamW po 256 próbek. Druga seria korzystała ze zaktualizowanych wag. Z 144 partii 142 zakończyły się wynikiem, a dwie osiągnęły limit ruchów. Do bufora treningowego trafiły łącznie 10 652 pozycje, do walidacji 485. W każdej serii zbiory identyfikatorów treningowych i walidacyjnych były rozłączne. Wszystkie osiem kroków zakończyło się aktualizacją, parametry pozostały skończone. Próba nie obejmowała promocji modelu ani pomiaru Elo.

### V10 — stabilność treningu i koszt zmiany ruchu

Z checkpointu IL po 47. epoce powstało 216 partii self-play z dynamicznym budżetem wokół 192 symulacji. Ze 165 partii pochodziło 12 638 pozycji treningowych. Pozostałe 51 partii dało 3923 pozycje walidacyjne, w tym 1551 wiarygodnych korekt z dodatnią różnicą Q oraz 1809 przypadków zgodności wyszukiwania z priorem. Podział nastąpił według identyfikatora partii. Dane wygenerował jeden stały aktor. Uczeń trenował na trzech kolejnych rozłącznych porcjach po trzy epoki, z AdamW i stałym LR 0,000025. To test przyswajania stałych danych. Nie mierzy wpływu ponownej generacji danych przez zmieniającego się aktora.

| Po 45 krokach, ziarno 671 | Trafienia ogółem | Nowe trafienia na korektach | Utracone trafienia przy wcześniejszej zgodności | KL policy ↓ | CE WDL ↓ |
|---|---:|---:|---:|---:|---:|
| IL przed treningiem | 1846 | — | — | 1,1305 | 0,9292 |
| RL z domyślnymi wagami | 1835 | 109 | 161 | 1,1012 | 0,8716 |
| RL z wagami KL po 10 | 1851 | 48 | 60 | 1,1050 | 0,9103 |

Liczby w środkowych kolumnach dotyczą różnych podzbiorów. Na całym zbiorze zwykły RL zyskał 159 trafień i stracił 170. Przy silnej ochronie KL zyskał 74 i stracił 69. Zgodność z celem MCTS nie rozstrzyga, który ruch wygrywa partię. Obie kary pozostają domyślnie wyłączone.

W bezpośrednim meczu z IL po 45 krokach zwykły RL uzyskał 24 wygrane, 45 remisów i 27 porażek bez wyszukiwania, czyli 48,4% punktów. Przy MCTS192 uzyskał 16 wygranych, 12 remisów i 20 porażek, czyli 45,8%. Przedziały 95% z 10 000 losowań pełnych par debiutowych wyniosły odpowiednio 42,2–54,7% i 33,3–58,3%. Próba nie potwierdziła wzrostu siły gry.

#### Wagi gałęzi i uśrednianie parametrów

W czterech kolejnościach danych (ziarna 2405, 4421, 876, 671, po 42–45 kroków) zmniejszenie obu wag One-BN z 0,8 do 0,2 obniżyło średnią CE WDL z 0,8770 do 0,8605. Przeciw ustawieniom 0,8 wariant 0,2 uzyskał 46,1% w 256 partiach bez wyszukiwania i 46,9% w 48 partiach MCTS192 na ostatnim ziarnie. Tę próbę wykonano przed zmianą precyzji redukcji policy.

Po zmianie precyzji obniżenie wyłącznie wagi One-BN dla value zwiększyło średnią liczbę nowych trafień na korektach ze 108,75 do 114,75, ale zwiększyło też średnią liczbę strat przy wcześniejszej zgodności ze 171 do 182,5. Wynik bez MCTS przeciw domyślnym wagom wyniósł 48,0% w 384 partiach. Próba inspirowana [uśrednianiem wag modeli](https://proceedings.mlr.press/r16/izmailov18a.html) polegała na zastąpieniu parametrów średnią z końców trzech epok po każdej porcji, bez resetu AdamW. Straty spadły do 143,25, nowe trafienia do 99, a CE WDL wzrosła z 0,8771 do 0,8862. Wynik bez MCTS wyniósł 50,3% w 384 partiach. Debiuty powtarzały się między ziarnami. Żadna z tych prób nie uzasadniła zmiany ustawień produkcyjnych.

#### Zabezpieczenia i koszt obliczeń

Na 128 pozycjach V10 wymuszono odrzucenie prawidłowego gradientu przez próg 1e-10. Przed poprawką zmieniały się średnia, wariancja i licznik BatchNorm. Po poprawce stan modelu oraz momenty AdamW pozostały identyczne, również po wcześniejszym udanym kroku. Test sprawdza mechanizm odrzucania. Nie dowodzi, że takie odrzucenia często występują w normalnym treningu.

Na 1024 pozycjach błąd bezwzględny ważonej średniej CE pomocniczej policy względem redukcji FP64 spadł z 0,00312 do 0,000000075 po pozostawieniu redukcji w FP32. Sploty nadal korzystają z BF16. W osobnym pomiarze na GPU wspólne przygotowanie masek legalnych ruchów i wag rankingu obu głowic skróciło czas obliczania ich legalnych logarytmów prawdopodobieństw i strat rankingowych z 1,463 do 1,025 ms. Mediana z sześciu naprzemiennych serii po 200 wywołań, 1024 wiersze po 64 miejsca na legalne ruchy, syntetyczne logity BF16. Straty i gradienty obu głowic były identyczne. Wynik dotyczy tylko tego fragmentu kroku.

### V10 — co daje większy budżet MCTS, a co daje solver

W każdej próbie obie strony używały tego samego checkpointu IL V10 z epoki 47 i osobnych drzew. Więcej symulacji zmienia decyzje wyszukiwania przy stałych wagach sieci. Wyniki nie mierzą postępów treningu RL.

#### Pełne partie

W każdym meczu rozegrano 32 debiuty ze zmianą kolorów (indeksy partii 48–111). Wyłączono szum i dynamiczny przydział budżetu, zachowując identyczne ustawienia tablic dla obu stron. Zweryfikowano liczbę świeżych symulacji na ruch. Wszystkie 192 partie zakończyły się rozstrzygnięciem lub remisem według reguł ewaluatora.

| Pierwszy wariant przeciw drugiemu | Wygrane / remisy / porażki | Punkty | Przedział 95% | Pary wygrane / równe / przegrane |
|---|---:|---:|---:|---:|
| 512 przeciw 192, solver po obu stronach | 36 / 18 / 10 | 70,3% | 62,5–78,1% | 19 / 11 / 2 |
| Solver włączony przeciw wyłączonemu, 192 | 26 / 21 / 17 | 57,0% | 50,8–63,3% | 8 / 22 / 2 |
| Solver włączony przeciw wyłączonemu, 512 | 28 / 18 / 18 | 57,8% | 50,0–65,6% | 12 / 17 / 3 |

Przedziały wyznaczono bootstrapem po całych parach, 20 000 losowań ze zwracaniem. Dokładny dwustronny test losowej zamiany stron w obrębie par daje odpowiednio p = 0,000084, 0,0625 oraz 0,0994. To mała próba na jednym modelu, z tymi samymi debiutami między meczami. Przewaga 512 nad 192 jest wyraźna, a dla solvera potrzebna jest niezależna weryfikacja. Przy równym budżecie solver wskazał mata w dwóch w 16 decyzjach przy 192 i 19 przy 512. Zmieniło to wcześniejszego zwycięzcę wyszukiwania odpowiednio 5 i 7 razy. Sprawdzenie mata w jednym działało po obu stronach.

Przed poprawkami mecz 512 przeciw 192 na tych samych debiutach dał 37 / 19 / 8 (72,7%). W tym meczu obie strony używały wcześniejszego kodu. Różnica pomiędzy 72,7% i 70,3% nie mierzy zmiany siły samego solvera. Porównania przy równych budżetach dotyczą włączenia całego mechanizmu. Nie rozegrano meczu starego solvera przeciw nowemu.

#### Sprawdzenie jakości ruchów

W dwóch zestawach po 320 syntetycznych końcówek z czterema lub pięcioma bierkami przynajmniej jeden legalny ruch pogarszał wynik i najwyżej trzy ruchy zachowywały najlepszy wynik. Syzygy służyło wyłącznie do punktacji po wyszukiwaniu. Trafienie oznacza zachowanie najlepszego WDL z uwzględnieniem reguły 50 posunięć. Korzenie rozpoczynały się z wyzerowanym zegarem. Zestaw A służył do analizy wariantów. Zestaw B sprawdzono po wyborze poprawek. W obu testach wyłączono szum i dynamiczny przydział symulacji.

| Wariant | A, ziarno 92103 | B, ziarno 74513 | Zysk / strata trafień na B względem poprzedniego wiersza |
|---|---:|---:|---:|
| Sama sieć | 63/320 | 62/320 | — |
| 64 symulacje | 181/320 | 171/320 | +115 / −6 |
| 192 symulacje | 224/320 | 231/320 | +66 / −6 |
| 512 symulacji | 245/320 | 264/320 | +33 / 0 |
| 1024 symulacje | 255/320 | 272/320 | +10 / −2 |

W zestawie B po wyłączeniu solvera MCTS192 uzyskało 232/320, a MCTS512 264/320. Przy 512 solver poprawił jedną decyzję i pogorszył jedną. Na zestawie A poprzedni kod z solverem uzyskał 179/320 przy 64, 224/320 przy 192 i 248/320 przy 512. Poprawa w zadaniach matowych nie oznacza poprawy na wszystkich końcówkach. W produkcji dostępne tablice mogą rozstrzygać część tych pozycji bez wyszukiwania.

#### Dowody wyników i maty

W kontrolowanym teście C++ po 100 wcześniejszych ocenach i jednym dowodzie porażki Q ruchu wynosiło nadal +0,782. Teraz po uzyskaniu dowodu wartość krawędzi odpowiada dokładnemu wynikowi przy zachowaniu rzeczywistej liczby wizyt. Harmonogram w korzeniu pomija udowodnione porażki, gdy jest alternatywa. W głębi drzewa można nadal wybrać udowodniony remis. Wcześniejszy wariant, który odrzucał też remisy po rozpoznaniu niewystarczającego materiału, osiągnął na zestawie A 241/320 przy 512 oraz 249/320 przy 1024.

Przy włączonym solverze i kontroli matów w korzeniu sprawdzane są szachy z najwyżej czterema odpowiedziami. Do czterech bierek sprawdzane są także ruchy bez szacha, z limitem ośmiu odpowiedzi. Przekroczenie limitu oznacza pominięcie kandydata. Dowód wymaga mata po **każdej** legalnej obronie. Brak pełnej historii lub możliwość reklamowania remisu w sprawdzanej linii wykluczają ten skrót.

Na 48 pozycjach z matem w dwóch ruchach, bez mata w jednym, solver po poprawce Q i przed dodaniem kontroli mata w dwóch wybrał taki ruch 16 razy przy 192 i 18 razy przy 512. Po dodaniu kontroli uzyskał 48/48 przy obu budżetach. Wersja bez solvera uzyskała 14/48 i 19/48. Dłuższy wygrywający wariant również mógł zachować zwycięstwo, ale nie zaliczał zadania. W osobnym teście 2258 pozycji obu kolorów niezależne sprawdzenie legalnych linii potwierdziło wszystkie zgłoszone maty w dwóch w 128 pozycjach. Na 640 korzeniach z losowych partii mediana czasu samego sprawdzania korzenia wzrosła z około 12 do 17 µs.

### Wcześniejsze porównania

- **Gumbel `revisiting` z Q-scale `total`** jest domyślnym wariantem. W arenie przy 192 świeżych symulacjach zdobył 67,97% punktów przeciw `standard` w 64 partiach (95% CI 58,59–77,34%). Budżet był liczony w symulacjach.
- **Większy budżet MCTS** dał temu samemu modelowi V9.9b IL 64,58% punktów przy 320 symulacjach przeciw 192, kosztem 67% więcej symulacji. Różnica odpowiadała 104,4 Elo w tej arenie (95% CI 78,2–131,7).
- **Ponowne użycie drzewa w Play/UCI** zachowuje statystyki N/Q przy zmianie korzenia na sprawdzonych kontynuacjach. Testy objęły historię pozycji i zmianę modelu.

## Inferencja i wydajność

W lokalnym V10 ze stałym budżetem i harmonogramem `revisiting` porównano CUDA Graphs z wykonaniem eager. Każdy pomiar obejmował pełne wyszukiwanie od świeżego korzenia. Podano mediany pięciu przeplatanych powtórzeń po dwóch rozgrzewkach. We wszystkich parach zgadzały się wybrane ruchy, wizyty oraz rozkłady policy. Pomiar nie obejmuje serwera centralnej inferencji.

| Budżet | Pozycje równolegle | Eager | CUDA Graphs |
| ---: | ---: | ---: | ---: |
| 192 | 8 | 266,0 ms | 188,0 ms |
| 192 | 16 | 370,7 ms | 278,0 ms |
| 512 | 8 | 534,8 ms | 400,1 ms |
| 512 | 16 | 792,6 ms | 721,6 ms |

| Zmiana | Wynik pomiaru |
| --- | --- |
| Autotuning cuDNN w centralnej inferencji | Przy zmiennych batchach wyłączenie autotuningu skróciło koszt pierwszego wywołania z 2,04–2,29 s do 9,8–27,4 ms. Po rozgrzaniu oba tryby miały około 4 ms. Wybrany ruch zgadzał się we wszystkich 105 testowanych wierszach. Autotuning jest domyślnie wyłączony w centralnej inferencji. |
| Pinned-host dla wyjść | W przeplatanym pomiarze 32 rozgrzanych wyszukiwań mediana spadła z 69,53 do 68,02 ms (~2,2%). Ruch i statystyki N/Q były identyczne. Osobny pomiar samego pomocnika był neutralny. |
| Scalone pakowanie wyjść | Po sprawdzeniu zgodności wyjść dwa przebiegi self-play po 108 partii wykazały +6,3% półruchów/s i +5,7% wierszy NN/s dla nowej ścieżki. Każdy wariant zmierzono raz. |
| Natywne pakowanie wejść | Na 64 pozycjach mediana wyszukiwania spadła z 2,811 do 2,596 s względem historycznej referencji Python/NumPy. Wyniki wyszukiwania były identyczne. |
| Przygotowanie prioru w korzeniu | Mediana trzech pomiarów pełnego wyszukiwania spadła z 1,008 do 0,989 s (~1,9%). Wybór ruchu, wizyty, targety i Q były zgodne. |
| CUDA Graphs dla lokalnego `revisiting` | Po rozgrzaniu mediana spadła z 200,26 do 73,55 ms przy zimnym drzewie i z 262,08 do 81,76 ms po przesunięciu korzenia. Zgodność ruchów i statystyk sprawdzono w 46 parach na V9/CUDA. |

Wyniki odnoszą się do opisanych aren i pomiarów. Siłę surowej sieci i modelu z MCTS oceniamy osobno. Powtarzalność różnic między seedami wymaga dodatkowych przebiegów.
