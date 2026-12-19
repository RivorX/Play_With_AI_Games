# Chess AI — CNN, Gumbel MCTS i self-play

Silnik szachowy inspirowany AlphaZero. Model uczy się najpierw z partii mistrzowskich (**Imitation Learning, IL**), a później poprawia przez **Reinforcement Learning, RL**: self-play, Gumbel MCTS, replay i kontrolowaną promocję najlepszego checkpointu.

Projekt zawiera gotowe GUI Pygame, adapter UCI, narzędzia do treningu i ewaluacji Elo oraz trzy osobne dashboardy RL: wynik/promotion, jakość danych i wydajność.

## Szybki start

Po instalacji zależności zgodnie z [głównym README](../README.md), komendy uruchamiaj z głównego katalogu repozytorium.

```powershell
# Pobranie partii PGN do chess/data/
python .\chess\scripts\download_nikonoel_pgns.py

# Trening nadzorowany z PGN
python .\chess\scripts\train_il.py

# Syzygy WDL dla końcówek 3–5 bierek używane przez self-play RL
python .\chess\scripts\download_syzygy.py --preset wdl_345

# Self-play i trening RL od checkpointu IL
python .\chess\scripts\train_rl.py
```

## Gra w GUI

```powershell
# Otwiera konfigurator Play
python .\chess\scripts\play.py
```

Konfigurator Play pozwala wybrać Human vs AI, AI vs AI lub Human vs Human, kolory i checkpointy. Dla każdej strony AI ustawia się tam użycie MCTS oraz jego budżet, więc nie trzeba zmieniać tego ręcznie flagą CLI.

W trybie AI vs AI można ustawić liczbę partii — użyj większego meczu zamiast pojedynczej gry, gdy chcesz obiektywnie porównać dwa checkpointy. W czasie gry `Spacja` pauzuje/wznawia AI vs AI, `R` rozpoczyna nową partię, a `U` cofa ruch. Partie są zapisywane jako PGN w `chess/games/`.

### Nagranie demo AI vs AI

```powershell
python .\chess\scripts\utils\record_play_demo.py
```

Skrypt uruchamia `play.py` i nagrywa całe okno. W konfiguracji wybierz **AI vs AI**, modele i **Start Game**; po wyjściu z Play zapisze GIF jako `chess/docs/play-ai-vs-ai.gif`. Domyślnie nagrywa w 6 FPS i maksymalnej szerokości 960 px; dla lepszej jakości użyj `--fps 10 --max-width 1280`.

Pozostałe wejścia:

```powershell
python .\chess\scripts\eval_elo.py       # ocena checkpointów vs Stockfish
python .\chess\scripts\list_models.py    # checkpointy i metadane
python .\chess\scripts\uci_engine.py     # adapter UCI; add --warmup to prime batch-1 before first readyok
```

Warmup, checkpoint and CUDA Graph lifetime are described in [inference warmup](docs/inference_warmup.md).

## Jak działa model

Aktualna architektura to `se_cnn_v9`: pre-activation ResNet z blokami residualnymi, opcjonalnymi elementami SE/CoordConv/LayerScale/Stochastic Depth oraz trzema głowami:

- **policy** — głowa konwolucyjna tworzy `73 × 8 × 8 = 4672` logitów ruchów; stała mapa odrzuca niewykorzystywane pola i zwraca kompaktowy codec LC0 `lc0_1858_v1` z `1858` indeksami ruchów,
- **value** — klasyfikacja WDL: wygrana/remis/przegrana,
- **moves left** — lekka głowa pomocnicza przewidująca liczbę pozostałych półruchów.

Wejście zawiera bieżącą pozycję, historię pozycji oraz metadane szachowe (m.in. roszady i en passant). Checkpoint przechowuje `model_spec`, więc loader zna architekturę, encoder i codec polityki niezależnie od nazwy runu.

## Dwa etapy uczenia

| Etap | Źródło danych | Cel |
| --- | --- | --- |
| **IL** | Partie PGN graczy o wysokim Elo | Nauczyć politykę legalnych, ludzkich ruchów i ocenę WDL. |
| **RL** | Partie self-play z Gumbel MCTS | Destylować poprawki wyszukiwania do sieci i poprawiać grę względem poprzedniego najlepszego modelu. |

### IL — Imitation Learning

`train_il.py` przygotowuje dane z PGN i trenuje model w mixed precision. Najlepszy checkpoint jest wybierany przez monitor walidacyjny. Ustawienia treningu są w `chess/config/default.yaml`.

Wybierz model parametrem `--architecture`, np. `python .\chess\scripts\train_il.py --architecture nested_cnn_v10`. Modele IL odczytują ten sam wersjonowany zbiór z targetami polityki i WDL. Każdy model koduje wejście zgodnie ze swoją specyfikacją. Domyślna epoka pobiera do 17 mln pozycji treningowych, a stała walidacja do 3 mln. Wspólny sampler uwzględnia soft policy, jakość, różnorodność i postęp wyliczany z predykcji już dostępnych podczas treningu. Po pierwszych aktualizacjach różne modele mogą wybierać różne próbki z tej samej puli. Przy każdym uruchomieniu IL, także w trybie `RESUME`, sampler zaczyna od nowa na danych wskazanych przez bieżącą konfigurację.

Najważniejsze artefakty:

- `chess/models/best_model_v10_il.pt` — najlepszy checkpoint IL dla V10,
- `chess/models/IL/` — checkpointy etapowe i stany do resume,
- `chess/logs/csv/il_training_*.csv` — pełne metryki,
- `chess/logs/il_training_*.png` — wykres generowany po treningu.

### RL — Reinforcement Learning

Po uruchomieniu `python .\chess\scripts\train_rl.py` wybierz `NEW → SELECT`, aby rozpocząć trening z wybranego checkpointa IL. Trener odczytuje z niego architekturę i dobiera profil przed uruchomieniem workerów. Do kontynuacji treningu RL służy `RESUME`. W menu wyboru wag pliki powyżej 128 MiB pokazują ścieżkę, rozmiar i datę. Trener wczytuje ich metadane dopiero po wyborze pliku.

`NEW → DEFAULT` preferuje najlepszy checkpoint IL V10, a w razie jego braku szuka V9. Parametr `--architecture` pozwala ograniczyć start do wskazanej architektury. Nowe bufory replay zapisują pola binarne planszy po jednym bicie. Przy wznowieniu starszego treningu bufor zachowuje dotychczasowy format zapisu.

W każdej iteracji jeden model gra oboma kolorami. Zwykle jest nim learner. Jeśli w dwóch kolejnych ocenach MCTS nawet górna granica wyniku (wynik + 1,28 × błąd standardowy dla par otwarć) pozostaje poniżej 50%, champion generuje partie i odświeża targety replayu przez jedną iterację. Learner nadal trenuje i gra na arenie. Potem wraca do self-play. Kolejne przełączenie wymaga dwóch nowych regresji. Samo odrzucenie promocji ani wynik bez MCTS nie przełączają modelu.

Adaptacyjny Gumbel MCTS dostarcza targetów Policy dla replayu. Zakończone partie uczą WDL, a pozycje z partii uciętych zachowują sygnał Policy i dostępne targety z searchu. Champion rehearsal korzysta z zachowanych pozycji w replayu.

V10 domyślnie mierzy rozrzut ocen WDL na stałych pozycjach self-play i dopasowuje minimalny zakres Q w Gumbel MCTS. Jest to ustawienie eksperymentalne. Aby porównać je ze stałym zakresem, ustaw `reinforcement_learning.search.gumbel_calibrate_q_range` na `false`. Przy wczytywaniu replayu sprzed wersji 9 starsze średnie Q z eksploracji są pomijane do czasu odświeżenia pozycji. Wyniki partii i targety Policy pozostają dostępne.

Learner kontynuuje uczenie niezależnie od promocji championa. Domyślnie co cztery iteracje jedna arena SPRT porównuje modele na otwarciach ze zmianą kolorów. Brak rozstrzygnięcia pozostawia championa. Wariant `legacy_funnel` zachowuje selekcję i osobną arenę confirmation. Porównania learnera z zamrożonym IL i poprzednim championem mierzą postęp na stałym budżecie MCTS. Szczegóły pomiarów i konfiguracji opisuje [audyt RL83](docs/rl83-audit.md).

Stockfish nie jest uczestnikiem treningu: służy wyłącznie do niezależnego raportowania Elo. Self-play, targety i promotion pozostają całkowicie wewnętrzne dla modelu i MCTS.

Najważniejsze artefakty:

- `chess/models/best_model_rl.pt` — aktualnie promowany model RL,
- `chess/models/RL/` — latest/best checkpointy i stan wznowienia,
- `chess/logs/csv/RL_*.csv` — główne metryki treningu,
- `chess/logs/csv/*_data_quality.csv` — replay, targety i zachowanie MCTS,
- `chess/logs/csv/*_performance.csv` — throughput, czasy i batching.

## Statystyki treningu

Poniższe obrazy są zapisanymi artefaktami konkretnych zakończonych runów, przeniesionymi z ignorowanego `chess/logs/` do wersjonowanego `chess/docs/training/`. To przykład monitoringu, a nie porównanie A/B ani ogólna deklaracja siły silnika.

### IL — v9.9b

Run obejmuje 42 epoki modelu o 3.13 mln parametrów i 8 blokach. Najlepszy punkt walidacyjny miał `val loss = 2.0950`, `policy top-1 = 65.31%` i `value MAE = 0.3084`; dashboard raportuje także MCTS Elo `2015` dla najlepszego checkpointu.

![IL training progress](docs/training/il-v9.9b.png)

### IL — v10

Trening objął 50 epok modelu o 4.31 mln parametrów i 8 blokach. W ostatniej epoce model osiągnął najniższą łączną stratę walidacyjną (`2.0738`), `policy top-1 = 65.56%` i `value MAE = 0.3080`. Do końcowego pomiaru Elo względem Stockfisha użyto checkpointu z 47. epoki, wybranego przez monitor `value_aware`. Uzyskał on szacowane `1947` Elo dla samej sieci oraz `2796`, `2818` i `2879` Elo dla MCTS przy odpowiednio 96, 192 i 384 symulacjach.

![Przebieg treningu IL v10](docs/training/IL_v10.png)

### RL — rl62

Run RL62 startował od nowego treningu, z docelowym budżetem 192 symulacji MCTS na pozycję i adaptacyjnym zakresem 64–320. Trzy wykresy rozdzielają decyzje o promotion, zdrowie danych oraz koszt generowania self-play.

#### Wynik, promotion i uczenie

Pokazuje mecze learnera z promoted best i niezmiennym anchorem IL, estymacje Elo, udział czasu etapów oraz trendy policy/value.

![RL overview](docs/training/rl62-overview.png)

#### Jakość replayu i MCTS

Pokazuje dopływ i rotację replayu, balans wyników, targety policy, absorpcję poprawek MCTS oraz to, jak często MCTS zmienia ruch sieci.

![RL data quality](docs/training/rl62-data-quality.png)

#### Wydajność

Pokazuje throughput self-play, czas etapów iteracji, skład opóźnienia central inference oraz udział oczekiwania workerów na sieć.

![RL performance](docs/training/rl62-performance.png)

### Jak czytać dashboardy RL

- **Learner vs best / IL anchor** — wynik sparingów i dolna granica ufności. Promotion jest decyzją opartą na kilku bramkach, a nie na samym lossie.
- **MCTS changed top / useful change** — jak często wyszukiwanie zmienia ruch polityki oraz ile z tych zmian ma lepszą ocenę Q.
- **Replay i policy target shape** — czy replay pozostaje świeży i zróżnicowany, a targety MCTS zachowują sensowną ostrość.
- **positions/s i completed MCTS visits/s** — przepustowość generowania danych; latency central inference pomaga odróżnić problem GPU, kolejkowania lub workerów.

## Wyniki eksperymentów

- [Wyniki potwierdzone i zachowane](docs/experiments.md)
- [Wyniki negatywne i nierozstrzygnięte](docs/experiments_unsuccessful.md)

## Konfiguracja i katalogi

```text
chess/
├── config/
│   ├── default.yaml          # IL, hardware i central inference
│   ├── search.yaml           # RL i MCTS
│   ├── data.yaml             # PGN, preprocessing, cache i sampling
│   ├── evaluation.yaml       # play, logging i Elo
│   └── models/se_cnn_v9.yaml # profil architektury
├── data/                     # PGN i cache przygotowania danych
├── docs/training/            # wersjonowane wykresy IL/RL z README
├── models/                   # best checkpointy oraz IL/ i RL/
├── scripts/                  # entry pointy CLI
├── src/
│   ├── models/               # architektura, encoder i dane
│   ├── training/             # pętle IL i RL
│   ├── mcts/                 # Gumbel MCTS i binding natywny
│   ├── selfplay/             # generowanie partii i workery
│   ├── inference/            # centralny serwer GPU
│   ├── evaluation/           # mecze i Elo
│   └── ui/                   # GUI Pygame
└── logs/                     # bieżące CSV/PNG, ignorowane przez Git
```

`load_project_config()` scala cztery pliki konfiguracji projektu. Do pojedynczego eksperymentu można podać dodatkowy YAML jako override bez kopiowania pełnej konfiguracji.

## Dane i cache

Skrypt pobierający PGN zapisuje rozpakowane partie w `chess/data/`. Archiwa tymczasowe są w `chess/data/_archives/nikonoel/`. Ustawienia wspólnego przygotowania danych są w `data.il_dataset`, a budżet puli w `data.sampling`. Ekstrakcja zapisuje półruchy przyjętych partii w shardach źródłowych. Przy tych samych źródłach i ustawieniach modele współdzielą `dataset_id`, pulę i walidację. Po dodaniu archiwum istniejące shardy są ponownie wykorzystywane.

Podczas budowy terminal pokazuje paski postępu dla ekstrakcji PGN, przygotowania puli i otwarcia loadera. Skanowanie raportuje rzeczywistą liczbę przetworzonych rekordów. Sortowania bez licznika postępu pokazują zakończenie operacji. Po przekierowaniu wyjścia do pliku każdy etap zapisuje początek i koniec. `data.il_dataset.workers: auto` dobiera procesy ekstrakcji do dostępnych CPU i liczby oczekujących zadań. Duże, regularne PGN-y są dzielone na zakresy zaczynające się na granicach partii. Do wspólnej kolejki FIFO trafia po jednej części z każdego pliku w każdej rundzie, więc kilka PGN może być przetwarzanych równolegle. Wyniki są scalane w kolejności z pliku. Gotowe shardy są używane ponownie. GPU zaczyna pracę na danych po otwarciu loadera.

`data.il_dataset.memory_budget_gib` domyślnie wynosi 8. Planer budowy dobiera do budżetu liczbę aktywnych wątków, rozmiar partycji agregacji i rozmiar bloku odtwarzającego kolejność kandydatów. `data.il_dataset.curation_workers: auto` dopuszcza dostępne CPU w granicach limitów etapów. Wartość liczbowa dodatkowo ogranicza równoległość. Te ustawienia pozostawiają `dataset_id` i liczebności zbioru bez zmian. System operacyjny osobno zarządza pamięcią podręczną plików mapowanych.

Selekcja zapisuje duże indeksy kandydatów w plikach mapowanych i scala wybrane pozycje blokami. Agregacja zapisuje Policy i WDL do plików partycji podczas wspólnego skanu obserwacji w każdym splicie. Liczniki są lokalne dla partycji, a końcowe tablice powstają w kolejności kandydatów. Budowa potrzebuje dodatkowego miejsca na SSD w katalogu datasetu. Po przerwaniu ponowna budowa z tymi samymi źródłami i ustawieniami może wykorzystać zatwierdzone etapy i partycje.

`epoch_positions` określa nominalną liczbę próbek treningowych w epoce, a `validation_positions` limit stałej walidacji. W trybie `data.sampling.pool_mode: auto` cel puli wynosi `ceil(epoch_positions * max(1, imitation_learning.epochs / target_mean_exposure))`. Przy 17 mln próbek, 50 epokach i `target_mean_exposure: 4.0` daje to 212,5 mln pozycji (12,5×). Faktyczną pulę ogranicza rozmiar dostępnego zbioru po filtracji. Średnia 4× dotyczy całej puli, a liczba ekspozycji poszczególnych pozycji zależy od samplera.

Liczbowy `data.sampling.pool_factor` pozwala wybrać stały mnożnik. Podanie `data.il_dataset.dataset_id` otwiera konkretną zapisaną pulę również wtedy, gdy kolejny bieg ma inną liczbę epok. Checkpoint IL przechowuje stan modelu i treningu. Wyboru puli i historii próbkowania z wcześniejszych checkpointów trener już nie odtwarza. `max_games_per_source` umożliwia małe próby na początku każdego PGN. Starsze override'y z kluczem `data.v10_dataset` są nadal odczytywane.

Cache kompilacji i natywnego MCTS trafia do `chess/.cache/` i jest ignorowany przez Git.
