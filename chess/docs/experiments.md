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

## Trening RL V9.9b

Wszystkie wyniki poniżej pochodzą z aren MCTS-192 po 384 partie na porównanie.

| Eksperyment | Wynik |
| --- | --- |
| A3/A4 · `challenge_delta` | 55,99% punktów przeciw baseline i 56,12% przeciw IL. Oba przedziały ufności były powyżej 50%. |
| E6 · `challenge_delta` i baseline, 70 iteracji | Oba warianty pokonały IL (54,69% i 54,04%). W bezpośrednim meczu `challenge_delta` zdobył 50,65% (95% CI 46,88–54,43%). Domyślny target pozostał bez zmian. |
| E8 · zgodność wartości z wyszukiwaniem, waga 0,10 | 54,17% przeciw baseline i 58,20% przeciw IL. Wyniki przekroczyły ustalone progi końcowej areny. Niezależne potwierdzenie do wdrożenia pozostało otwarte. |
| E9 · waga 0,10, nowy seed | 58,59% przeciw IL i 51,95% przeciw poprzedniemu najlepszemu modelowi (95% CI 47,66–56,12%). Porównanie z wariantem o wadze 0,0 pozostaje otwarte. |

## Wyszukiwanie

- **Gumbel `revisiting` z Q-scale `total`** jest domyślnym wariantem. W arenie przy 192 świeżych symulacjach zdobył 67,97% punktów przeciw `standard` w 64 partiach (95% CI 58,59–77,34%). Budżet był liczony w symulacjach.
- **Większy budżet MCTS** dał temu samemu modelowi V9.9b IL 64,58% punktów przy 320 symulacjach przeciw 192, kosztem 67% więcej symulacji. Różnica odpowiadała 104,4 Elo w tej arenie (95% CI 78,2–131,7).
- **Ponowne użycie drzewa w Play/UCI** zachowuje statystyki N/Q przy zmianie korzenia na sprawdzonych kontynuacjach. Testy objęły historię pozycji i zmianę modelu.

## Inferencja i wydajność

| Zmiana | Wynik pomiaru |
| --- | --- |
| Autotuning cuDNN w centralnej inferencji | Przy zmiennych batchach wyłączenie autotuningu skróciło koszt pierwszego wywołania z 2,04–2,29 s do 9,8–27,4 ms. Po rozgrzaniu oba tryby miały około 4 ms. Wybrany ruch zgadzał się we wszystkich 105 testowanych wierszach. Autotuning jest domyślnie wyłączony w centralnej inferencji. |
| Pinned-host dla wyjść | W przeplatanym pomiarze 32 rozgrzanych wyszukiwań mediana spadła z 69,53 do 68,02 ms (~2,2%). Ruch i statystyki N/Q były identyczne. Osobny pomiar samego pomocnika był neutralny. |
| Scalone pakowanie wyjść | Po sprawdzeniu zgodności wyjść dwa przebiegi self-play po 108 partii wykazały +6,3% półruchów/s i +5,7% wierszy NN/s dla nowej ścieżki. Każdy wariant zmierzono raz. |
| Natywne pakowanie wejść | Na 64 pozycjach mediana wyszukiwania spadła z 2,811 do 2,596 s względem historycznej referencji Python/NumPy. Wyniki wyszukiwania były identyczne. |
| Przygotowanie prioru w korzeniu | Mediana trzech pomiarów pełnego wyszukiwania spadła z 1,008 do 0,989 s (~1,9%). Wybór ruchu, wizyty, targety i Q były zgodne. |
| CUDA Graphs dla lokalnego `revisiting` | Po rozgrzaniu mediana spadła z 200,26 do 73,55 ms przy zimnym drzewie i z 262,08 do 81,76 ms po przesunięciu korzenia. Zgodność ruchów i statystyk sprawdzono w 46 parach na V9/CUDA. |

Wyniki odnoszą się do opisanych aren i pomiarów. Siłę surowej sieci i modelu z MCTS oceniamy osobno. Powtarzalność różnic między seedami wymaga dodatkowych przebiegów.
