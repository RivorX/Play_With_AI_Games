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

V9 i V10 korzystają z jednego trenera RL84. Parametry uczenia, replayu i ważenia próbek ustawia się wspólnie w `chess/config/default.yaml`, a wyszukiwanie w `chess/config/search.yaml`. Profil modelu określa m.in. kodowanie planszy i dostępne głowice. Każda architektura zachowuje własne checkpointy oraz stan replayu.

Uruchom `python chess/scripts/train_rl.py` bez argumentów. Przy pierwszym starcie trener preferuje najlepszy checkpoint IL V10 i zaczyna z pustym buforem replay. Dla V10 checkpointy trafią do `chess/models/RL/nested_cnn_v10/RL84/`. Aby trenować V9 tym samym algorytmem, uruchom `python chess/scripts/train_rl.py --architecture se_cnn_v9`. Jeśli seria ma już zapisane dane, pojawi się menu. Wybierz `RESUME`, aby kontynuować trening.

Opcja `--menu` otwiera menu również przy pierwszym starcie. Wybierz `NEW → SELECT`, aby wskazać inny checkpoint IL. Trener odczytuje z niego architekturę i dobiera profil przed uruchomieniem workerów.

Domyślny optymalizator RL to AdamW. V10 obsługuje także `reinforcement_learning.optimizer: normuon` z niezależnym ustawieniem `reinforcement_learning.normuon_axis` (`row` lub `column`). Brak ustawienia oznacza `row`, tak jak we wcześniejszych przebiegach RL. Oś używana w IL nie przechodzi automatycznie do RL. RESUME wymaga zgodności optymalizatora i osi z checkpointem. Aby porównać inną konfigurację od tych samych wag, użyj TRANSFER w oddzielnej serii. Rozpocznie ona nowy harmonogram z pustym replayem i stanem optymalizatora.

`NEW → DEFAULT` preferuje najlepszy checkpoint IL V10, a w razie jego braku szuka V9. Parametr `--architecture` pozwala ograniczyć start do wskazanej architektury. Nowe bufory replay zapisują pola binarne planszy po jednym bicie. Przy wznowieniu starszego treningu bufor zachowuje dotychczasowy format zapisu.

Przy nowym starcie z IL pierwsze trzy iteracje uczą głowice value i ich zadania pomocnicze. Policy i wspólny korpus zachowują wtedy wagi IL. W V9 zamrożone są również statystyki BatchNorm. V10 może dodatkowo trenować swoją gałąź One-BN. Pierwsza iteracja dopasowuje WDL na zakończonych partiach treningowych. Log pokazuje osobno wpływ optymalizatora na błąd Brier. Po rozgrzewce trener sprawdza model na arenie MCTS i od kolejnej iteracji uczy całą sieć. Długość rozgrzewki ustawia `reinforcement_learning.training.value_head_warmup_iterations`. Wartość 0 pozwala od początku uczyć całą sieć. RESUME kontynuuje harmonogram z checkpointu. Starsze serie bez tego pola pomijają rozgrzewkę.

Przy wczytaniu replayu sprzed wersji 12 trener odrzuca błędne priorytety trudnych pozycji i odbudowuje ich archiwum z nowych partii. Wyniki, ruchy i oceny Q zachowują dotychczasowe znaczenie. [Wyniki porównań z IL i opis prób](docs/experiments.md#czy-po-kalibracji-wdl-sieć-uczy-się-dalej) znajdują się w dzienniku eksperymentów.

W każdej iteracji jeden model gra oboma kolorami. Zwykle jest nim learner. Jeśli w dwóch kolejnych ocenach MCTS nawet górna granica wyniku (wynik + 1,28 × błąd standardowy dla par otwarć) pozostaje poniżej 50%, champion generuje partie i odświeża targety replayu przez jedną iterację. Learner nadal trenuje i gra na arenie. Potem wraca do self-play. Kolejne przełączenie wymaga dwóch nowych regresji. Samo odrzucenie promocji ani wynik bez MCTS nie przełączają modelu.

Adaptacyjny Gumbel MCTS dostarcza targetów Policy dla replayu. Zakończone partie uczą WDL, a pozycje z partii uciętych zachowują sygnał Policy i dostępne targety z searchu. Champion rehearsal korzysta z zachowanych pozycji w replayu.

Od wersji 13 replay zapisuje przy każdej pozycji wersję aktora, wersję nauczyciela MCTS oraz najlepszy legalny ruch sieci i jego prawdopodobieństwo przed eksploracją. Wersja oznacza numer ostatniej zakończonej iteracji danego modelu w tej serii. Odświeżenie targetu zmienia tylko wersję nauczyciela. Cztery pola zajmują łącznie 12 bajtów na miejsce w buforze.

Opcja `reinforcement_learning.replay.version_weight` reguluje udział nowszych celów w stracie policy. Przy wartości 0 każda próbka zachowuje wagę wynikającą z wyszukiwania. Przy wartości 0,5 mnożniki dla celu aktualnego oraz starszego o 1, 2, 3 i co najmniej 4 aktualizacje wynoszą kolejno 1,00, 0,85, 0,75, 0,68 i 0,625. Trener normalizuje wagi tych próbek do pierwotnej sumy w batchu. Nadal wykorzystuje wcześniejsze partie i zachowuje ich wagi WDL. Pomija próbki bez wersji nauczyciela, dowody solvera oraz osobny bufor championa. Podczas rozgrzewki value i awaryjnego self-play championem wyłącza ważenie po wersji.

Wiersz `replay` w podsumowaniu iteracji zestawia udział pobrań z udziałem w sumie wag policy po korektach. Nauczyciel oznacza wersję sieci użytej w ostatnim wyszukiwaniu dla danej pozycji. W `train_exposures_json.versions` trener zapisuje te dane z podziałem na aktora, nauczyciela i bufor oraz średnią ważoną KL między targetem a siecią przed krokiem optymalizatora. KL dotyczy treningu, więc do sprawdzania generalizacji służą osobne partie odłożone przed treningiem. Nowe pliki replayu zawierają też identyfikator serii, który trener porównuje z checkpointem przy wznawianiu.

W sekcji `reinforcement_learning.losses` ustawienie `policy_retention_weight` zwiększa wagę pozycji, gdy sieć traci pewność co do ruchu potwierdzonego przez MCTS, a target nadal przypisuje mu większe prawdopodobieństwo. Wzmocnienie rośnie liniowo między spadkiem o 0,5 a 6,5 punktu procentowego. Przy domyślnej wadze 0,75 mnożnik rośnie od 1 do 1,75. Oddzielny parametr `policy_stale_discount` obniża wagę słabych zmian ruchu ze starszej wersji przy zmianie prawdopodobieństwa od 2 do 20 punktów procentowych. Obie wagi konfiguracyjne mieszczą się w zakresie 0–1. Pomiar dotyczy zmiany prawdopodobieństwa jednego ruchu w bieżącym forwardzie treningowym. Pomija pozycje lustrzane, dowody solvera, targety innej wersji nauczyciela oraz próbki bez danych aktora. Nie wymaga drugiego forwardu.

Dwa opcjonalne mechanizmy pozwalają sprawdzić, czy ograniczenie zapominania pomaga konkretnej architekturze. Oba są domyślnie wyłączone.

- `reinforcement_learning.losses.adaptive_policy_protection` reguluje dodatkową ochronę przy bliskim wyniku dwóch legalnych ruchów. Przy 0 działa dotychczasowa reguła. Przy 1 trener bierze większą z dwóch wartości wzmocnienia. Nowa reguła osiąga pełną siłę przy spadku prawdopodobieństwa potwierdzonego ruchu o 2 p.p. i braku przewagi nad rywalem. Wygasa przy przewadze 10 p.p. Wartości pośrednie interpolują między dotychczasową regułą i silniejszą ochroną. Maksymalne wzmocnienie nadal ustala `policy_retention_weight`.
- `reinforcement_learning.training.dynamic_backbone_lr: true` włącza w AdamW mnożnik 0,75–1,00 dla części wspólnej. Głowice zachowują LR z harmonogramu. Decyzja dotyczy następnej iteracji i wymaga co najmniej 20 partii walidacyjnych, 256 wcześniejszych trafień zgodnych z MCTS i 64 korekt. Gdy straty netto na potwierdzonych ruchach przewyższają zysk na korektach o więcej niż jeden błąd standardowy top‑1, a ogólne top‑1 lub KL potwierdza regresję, mnożnik spada. Przy niepogorszonym top‑1 i KL wraca o 0,125 w stronę 1. Brak danych pozostawia dotychczasową wartość. RESUME odtwarza mnożnik ze stanu AdamW. Starszy checkpoint zaczyna od 1.

W głównym CSV oraz `*_progress.csv` można porównać `adaptive_policy_protection`, `backbone_lr_factor` i `next_backbone_lr_factor` z wynikami policy. Po włączeniu regulatora odłożone partie self-play służą do walidacji. Osobna arena pozostaje niezależną oceną siły gry.

Kolumny `corrections_rank2_to_top1_pct` i `corrections_rank3plus_to_top1_pct` w `*_progress.csv` pokazują przejęcia korekt z drugiego miejsca oraz z trzeciego lub dalszego. Każda grupa ma osobny licznik pozycji. W `train_exposures_json` pod `holdout_policy_transfer.corrections.by_initial_rank` są też liczby awansów i spadków oraz średnia zmiana prawdopodobieństwa ruchu docelowego.

W sekcji `reinforcement_learning.losses` parametr `correction_rank_weight` ustala wagę dodatkowej straty rankingowej w zakresie 0–1. Domyślna wartość wynosi 0,75. Zero pomija obliczenia rankingu obu głowic policy i zachowuje uczenie z całego rozkładu MCTS. `correction_rank_curve` wybiera ogranicznik dodatniej części błędu marginesu. Domyślne `tanh` szybko wygasza gradient przy dużej różnicy logitów. Eksperymentalne `atan` zachowuje wówczas większy gradient. `correction_confidence_weight` reguluje dodatkowe ważenie według różnicy prawdopodobieństw dwóch najlepszych ruchów w rozkładzie docelowym i zgodności ocen Q.

W `*_progress.csv` porównuj `trained_correction_kl_reduction` z `heldout_correction_kl_reduction`. Wartość dodatnia oznacza zbliżenie policy do celu. `rechecked_same_move_pct` pokazuje, ile z `rechecked_corrections` zachowało pierwszy ruch przy ponownym wyszukiwaniu przed filtrem akceptacji. Wynik może zależeć od zmiany wag aktora i budżetu. `train_draws_per_replay_position` dzieli liczbę zastosowanych próbek, w tym z bufora championa, przez rozmiar głównego replay. `train_draws_per_new_position` używa w mianowniku tylko nowych pozycji.

W pliku `*_data_quality.csv` pole `train_exposures_json` zawiera statystyki wag w `policy_drift` i bilans uzyskanych oraz utraconych trafień w `holdout_policy_transfer`. Trener sprawdza ten bilans na odłożonych partiach w każdej iteracji. Ostrzeżenie o spadku top-1 pojawia się przy co najmniej 20 partiach, gdy spadek przekracza dwa błędy standardowe obliczone z grupowaniem według partii. To sygnał diagnostyczny. O promocji nadal decyduje arena.

Podczas liniowej rozgrzewki LR z zamrożonym trunkiem opcja `reinforcement_learning.training.value_warmup_min_lr_ratio` ustala minimalną część bazowego LR. Przy domyślnej rozgrzewce value po IL kolejne trzy iteracje używają ⅔, ⅔ i 1 bazowego LR. Wartość 0 przywraca zwykłą rozgrzewkę liniową. Wspólny trening policy i value zachowuje swój harmonogram. Wznowienie kontynuuje bieżącą iterację harmonogramu.

Opcja `reinforcement_learning.training.tail_weight_averaging` ogranicza wpływ pojedynczych batchy na parametry sieci. Przy ponad 48 krokach trener włącza do średniej każdy krok od 75% aktualizacji do jej końca. Przy 144 krokach są to kroki od 108 do 144 włącznie. W krótkich aktualizacjach od 12 do 48 kroków trener uśrednia pięć równomiernie rozłożonych punktów z ostatniej jednej trzeciej aktualizacji. W pamięci utrzymuje jedną bieżącą średnią. Końcowy model trafia do audytu, areny, checkpointu i kolejnej iteracji. AdamW zachowuje momenty, a BatchNorm statystyki z treningu.

Kolumna `averaged_snapshots` podaje liczbę stanów wag wykorzystanych do obliczenia średniej. Dla 144 kroków będzie to 37, a dla 138 kroków 35. W starszych przebiegach trener wykorzystywał cztery stany. Wartość 0 oznacza zachowanie wag z ostatniego wykonanego kroku. Dzieje się tak przy wyłączonej opcji, rozgrzewce value, zerowej wadze policy lub value, mniej niż 12 zaplanowanych krokach albo pominięciu kroku przez zabezpieczenia. Parametry bez gradientu w którymkolwiek pomiarze zachowują ostatnią wartość.

Po każdej ukończonej iteracji trener zapisuje replay, a następnie aktualizuje `latest.pt`. Przy przenoszeniu treningu zachowaj także plik `latest.replay.iter-*.pt` wskazany przez pole `replay_state_file` checkpointu. Przy wznowieniu starszej serii trener ostrzeże, jeśli zapis replayu pochodzi z wcześniejszej iteracji.

Gumbel MCTS domyślnie mierzy rozrzut ocen WDL na stałych pozycjach self-play zakodowanych dla wybranego modelu i dopasowuje minimalny zakres Q. Jest to ustawienie eksperymentalne. Aby porównać je ze stałym zakresem, ustaw `reinforcement_learning.search.gumbel_calibrate_q_range` na `false`. Przy wczytywaniu replayu sprzed wersji 9 starsze średnie Q z eksploracji są pomijane do czasu odświeżenia pozycji. Wyniki partii i targety Policy pozostają dostępne.

Learner kontynuuje uczenie niezależnie od promocji championa. Domyślnie co cztery iteracje jedna arena SPRT porównuje modele na otwarciach ze zmianą kolorów. Brak rozstrzygnięcia pozostawia championa. Wariant `legacy_funnel` zachowuje selekcję i osobną arenę confirmation. Porównania learnera z zamrożonym IL i poprzednim championem mierzą postęp na stałym budżecie MCTS. Szczegóły pomiarów i konfiguracji opisuje [audyt RL83](docs/rl83-audit.md).

Sekcja „Siła gry i awanse modelu” jest widoczna od pierwszej iteracji. Przed pierwszym meczem pokazuje status areny. W razie braku otwarć do promocji wynik pozostaje pusty. Gdy w podstawowej puli zostaje mniej niż dwie dostępne pozycje, arena `paired_sprt` przygotowuje kolejną pulę z lokalnych plików `chess/data/lichess_elite_*.pgn`. Każda dodatkowa pula zawiera 1536 pozycji z 24 rodzin otwarć. Przygotowanie może wydłużyć pierwszy start. Zachowaj pliki `chess/logs/promotion_paired_*.json` i rejestr rezerwacji `promotion_holdout_allocations.sqlite3`, żeby kolejne przebiegi korzystały ze wspólnej historii.

Stockfish nie jest uczestnikiem treningu: służy wyłącznie do niezależnego raportowania Elo. Self-play, targety i promotion pozostają całkowicie wewnętrzne dla modelu i MCTS.

Najważniejsze artefakty:

- `chess/models/best_model_rl.pt` — aktualnie promowany model RL,
- `chess/models/RL/` — latest/best checkpointy i stan wznowienia,
- `chess/logs/csv/RL_*.csv` — główne metryki treningu,
- `chess/logs/csv/*_data_quality.csv` — replay, targety i zachowanie MCTS,
- `chess/logs/csv/*_performance.csv` — throughput, czasy i batching,
- `chess/logs/csv/*_progress.csv` — skrót z jednym wierszem na zakończoną iterację, bez zagnieżdżonego JSON.

### Jak czytać bieżący trening RL

Zacznij od `*_progress.csv`. Każdy wiersz opisuje jedną iterację. W głównym CSV od wersji 82 znajdziesz także szczegóły pomiarów, w tym liczebności grup, wyniki przed aktualizacją i po niej oraz przebieg testu promocji. Przy odczycie starszych logów część liczb można odzyskać z `train_exposures_json`. Brak pomiaru pozostawia puste pole.

| Pytanie | Co sprawdzić w `*_progress.csv` |
|---|---|
| Czy model gra lepiej? | Zestaw `arena_pct` z `arena_se_pp`, liczbą partii i różnych otwarć oraz budżetem wyszukiwania. `best_iteration_before` identyfikuje rywala, a `best_iteration` uwzględnia decyzję o promocji. Porównuj Elo przy tym samym budżecie i sprawdzaj przedziały 95%. |
| Co się uczyło? | `training_phase`, `policy_update_steps` i `value_update_steps` opisują aktywne cele w wykonanych krokach. Wspólny krok liczy się raz dla każdego celu. `grad_skipped_steps` dotyczy niestabilnych gradientów, a `grad_no_active_objective_steps` braku aktywnego celu. |
| Czy policy przyswaja korekty? | Porównaj `trained_correction_gain_pp` z `heldout_correction_gain_pp`. Sprawdź też `prior_agreement_net`, żeby wykryć utratę wcześniejszych trafień. `holdout_top3_gain_pp` i `holdout_mrr_gain` wykryją zmianę rankingu ruchu MCTS nawet przy stałym top‑1. MRR to średnia z odwrotności miejsca ruchu. |
| Ile nowych ruchów sieć przyswaja, a ile zapomina? | `corrections_learned_pct` to odsetek wcześniej nietrafionych korekt MCTS, które sieć po aktualizacji wskazała jako pierwsze. `prior_agreement_forgotten_pct` to odsetek utraconych trafień wśród wcześniej trafionych ruchów zgodnych z wyborem aktora i MCTS. Grupy mają różne rozmiary, więc do bilansu służą liczby `corrections_net` i `prior_agreement_net`. |
| Skąd pochodzi poprawa WDL? | `holdout_calibration_brier_reduction` mierzy efekt kalibracji po IL, a `holdout_optimizer_brier_reduction` zmianę po treningu. Dodatnia liczba oznacza poprawę. Porównaj ją z `holdout_optimizer_brier_se`. Błędy standardowe zmian Brier, KL i top‑1 uwzględniają grupowanie pozycji według partii. |
| Które próbki trafiają do treningu? | `selfplay_actor` i `actor_version` wskazują źródło bieżących partii. Porównaj `policy_drift_pp` z `older_policy_drift_pp`. `fresh_corrections_drawn_pct` mierzy odsetek unikalnych świeżych korekt w wykonanych krokach. Skuteczność uczenia tych ruchów oceniaj osobno na odłożonych partiach. |

`mcts_eval_scheduled` opisuje plan na bieżącą iterację. `mcts_eval_in_iterations` podaje odstęp do następnego zaplanowanego testu. Wynik rozegranej areny i decyzja o promocji są w osobnych polach `arena_status` oraz `promotion_status`.

### Kiedy learner zostaje nowym best

W protokole `paired_sprt` każdy kandydat gra własny mecz przeciwko aktualnemu best. Jedną obserwacją jest średnia z dwóch partii z tego samego otwarcia po zamianie kolorów. Wyniki innych iteracji, testu bez MCTS i meczu ze stałym modelem IL służą do diagnostyki. Każda wersja wag rozpoczyna osobny test.

Domyślnie arena bada hipotezy o wyniku do 50% i od 55%. Co 32 partie sprawdza dwa wskaźniki E. Osiągnięcie przez `arena_promote_e` progu 20 przemawia za awansem, a przez `arena_reject_e` progu 10 za odrzuceniem. Progi wynikają z odwrotności `arena_alpha` i `arena_beta`. Gdy po 256 partiach żadna granica nie została przekroczona, wynik pozostaje nierozstrzygnięty. Przy wyczerpaniu dostępnej puli otwarć obowiązują też warunki matematycznej niemożliwości hipotezy. Szczegóły decyzji zawiera `arena_reason`.

W metodzie `finite_population_horizon_bets_v2` siła kolejnego zakładu na awans zależy od dotychczasowych wyników par, ich rozrzutu, wielkości puli i ustalonego przed meczem limitu. Dzięki temu test lepiej wykorzystuje końcówkę budżetu przy niewielkiej przewadze. Wynik powyżej 50% sam w sobie nie wystarcza do awansu. Poziom ryzyka 5% dotyczy jednego meczu przy losowaniu otwarć bez zwracania. W całej serii testującej wielu kandydatów ryzyko choć jednego błędnego awansu może być większe.

Przy centralnej inferencji pracownicy dostają po dwie serie w jednym uruchomieniu. Arena sprawdza wyniki w kolejności wylosowanych otwarć, niezależnie od kolejności zakończenia partii. Do wyniku wchodzi tylko pierwsza część meczu potrzebna do rozstrzygnięcia. `arena_dispatched_games` obejmuje także partie rozegrane z wyprzedzeniem, a `eval_games` obejmuje wyłącznie partie ocenione. Liczbę uruchomień podaje `arena_dispatches`. Pole `pair_quarters` w `promotion_arena_json` zapisuje kolejne wyniki par w ćwiartkach punktu, co pozwala odtworzyć test według wersji zapisanej w `test_method`.

Główny wykres `chess/logs/RL_*.png` powstaje od pierwszej zakończonej iteracji. Pokazuje wyniki areny, self-play i dopływ próbek, optymalizację oraz generalizację. Straty są pokazane jako zmiana procentowa względem pierwszego pomiaru każdej serii. Legenda podaje ostatnie wartości bez przeliczenia. Zestaw je z trafnością na treningu, tempem uczenia i normą gradientów.

Jeśli policy stoi w miejscu, sprawdź liczbę kroków z aktywnym celem policy. Podczas rozgrzewki value może ona wynosić zero. Przy ocenie WDL porównaj łączny spadek błędu Brier z efektem samego treningu. Pierwsza iteracja może obejmować także jednorazową kalibrację po IL. Wykresy korzystają z zapisanych pomiarów, więc starsze przebiegi mogą mieć mniej paneli.

Na arenie 50% punktów oznacza równowagę, a kreski pokazują jeden błąd standardowy (SE) tam, gdzie go zapisano. Sprawdź również liczbę partii, budżet MCTS i numer modelu best. Rywal może się zmienić po promocji. Każdy budżet MCTS ma osobny trend Elo od drugiego pomiaru. Linia trendu obejmuje do pięciu pomiarów, a pionowe odcinki pokazują dostępne przedziały 95%.

Na odłożonych partiach porównujemy tę samą sieć przed aktualizacją i po niej. Dodatni spadek KL oznacza lepszą zgodność z rozkładem MCTS, a dodatni spadek błędu Brier oznacza lepszą prognozę WDL. Bilans top‑1 w CSV to liczba zyskanych trafień pomniejszona o utracone. Wykres przelicza ten wynik na punkty procentowe w obrębie każdej grupy. Korekty i wcześniejsza zgodność obejmują tylko pozycje z odpowiednimi danymi z wyszukiwania. Kolejne iteracje mają różne próbki, więc tych zmian nie należy sumować jako przyrostu siły gry.

W `chess/logs/details/` wykres `*_data_quality.png` pokazuje selekcję replayu, budżet MCTS, wagi próbek, wykorzystanie świeżych korekt, pamięć korekt i reanalizę. Grupy budżetów mogą różnić się trudnością pozycji. Porównując skuteczność korekt, sprawdzaj liczebność grup w ostatniej iteracji. Na wykresie kalibracji WDL dodatni wynik oznacza, że sieć przypisuje danemu wynikowi partii zbyt wysokie prawdopodobieństwo.

Wykres `*_performance.png` rozdziela czas gry, treningu i ewaluacji. Pokazuje też kolejkę, transfery, pracę na drzewie i rozkład pracy między procesami. Wypełnienie batcha opisuje rozmiar paczki względem limitu. Sumy czasu wszystkich pracowników mogą przekroczyć czas rzeczywisty iteracji. W skróconym CSV pola bez pomiaru pozostają puste, a iteracja 0 służy wyłącznie jako punkt odniesienia dla Elo.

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
