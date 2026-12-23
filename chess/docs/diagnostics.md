# Diagnostyka checkpointów V9 i V10

Z katalogu głównego projektu, po aktywowaniu środowiska, uruchom menu albo podaj dowolną liczbę checkpointów.

```bash
python chess/scripts/diagnose_model.py
python chess/scripts/diagnose_model.py chess/models/best_model_v9_il.pt chess/models/best_model_v10_il.pt
python chess/scripts/diagnose_model.py chess/models/best_model_v10_il.pt --source chess/data/lichess_elite_2025-11.pgn --profile standard --tests activations features
```

Skrypt odczytuje architekturę i kodowanie z checkpointu. Nie zapisuje wag ani stanu optymalizatora. Raport HTML działa offline. Obok niego w `chess/logs/diagnostics/<czas>/` powstają plik JSON i tabele CSV. Opcja `--output` wskazuje nowy lub pusty katalog.

| Profil | Aktywacje i cechy | Ablacja łącznie z kalibracją | Gradienty |
|---|---:|---:|---:|
| quick (domyślny) | 4096 | 128 | 64 |
| standard | 32768 | 512 | 256 |
| research | 100000 | 2048 | 1024 |

Limity można nadpisać przez `--positions`, `--ablation-positions` i `--gradient-positions`. Dwa ostatnie pomiary korzystają z początku głównej próbki. Rozmiar batcha ustawia `--batch-size` (64). W profilu research same wejścia V10 zajmują około 2 GiB RAM. Przy dużych próbach lub replay zostaw zapas na metadane, załadowany plik i model.

## Dane i porównywalność

- `--source auto` wybiera ostatni alfabetycznie plik `chess/data/lichess_elite_*.pgn`. Z kolejnych partii z wynikiem wybiera maksymalnie cztery pozycje na partię, używając `--seed` (42). To nie gwarantuje rozłączności z treningiem. Do niezależnej oceny wskaż własny odłożony PGN. Krótszy plik daje mniejszą próbkę.
- `--source random` generuje legalne pozycje bez etykiet. Pozwala sprawdzić aktywacje, podobieństwo i wpływ interwencji na predykcje. Nie wyznacza nadzorowanych gradientów ani rankingu Taylora.
- Dla V10 można podać ścieżkę do projektu `*.replay.*.pt` w formacie packed v1 z historią, FEN i dokładnymi powtórzeniami. Skrypt wczytuje plik do RAM. Jako ruch referencyjny przyjmuje maksimum zapisanego rozkładu. Pomija etykiety WDL. Soft Policy wymaga rozkładu z co najmniej dwoma dodatnimi legalnymi ruchami, Search Q wymaga zapisanego celu. Są to sondy diagnostyczne, także gdy dany loss jest wyłączony w treningu.
- Skrót próbki obejmuje FEN, ruch i wynik. Fazy są przybliżone na podstawie liczby bierek. Otwarcie ma co najmniej 28 bierek, końcówka mniej niż 14. Etykiety WDL są z perspektywy strony na ruchu.

## Interpretacja tabel

- **activations** liczy rozłączne kategorie po ReLU i SiLU. Zerowe kanały mają same zera, stałe mają jedną niezerową wartość, a ciche mają średnią wartość bezwzględną do 1% średniej warstwy (`--quiet-ratio 0.01`). Kanały z NaN/Inf są osobną kategorią. Numeracja kanałów i wywołań zaczyna się od zera. Nazwy block.1 do block.8 w pozostałych tabelach numerują bloki od jednego.
- **predictions** mierzy trafność ruchu z partii, entropię i błąd logarytmiczny po ograniczeniu do legalnych ruchów oraz jakość WDL. Trafność ruchów nie mierzy Elo.
- **layers** podaje rangę efektywną z entropii znormalizowanych wartości singularnych wycentrowanych cech. PCA korzysta z wariancji. Przestrzennie obserwacją jest pole, w wierszach global średnia z planszy. Percentyle RMS dotyczą pozycji. W V10 kolumna envelope_exceeded_eval_proxy mierzy przekroczenia granicy treningowej w trybie eval bez uruchamiania ogranicznika. Rzadkie skrajne aktywacje mogą zdominować kowariancję. Sprawdź również tabelę anomalies.
- **cka** i **cka_residual** porównują pełne wyjścia oraz zmiany wnoszone przez bloki. Liniowe CKA korzysta z czterech rotujących pól na pozycję, tych samych we wszystkich blokach. Macierze w HTML pokazują średnią dla przefiltrowanych wierszy. **gates** mierzy bramki SE w V9 i skalę oraz przesunięcie V10.
- **residual_scale** zastępuje wyjście bloku przez x + α·(y − x). Przy α = 0 zostaje skrót. **module** wyłącza poszczególne mechanizmy, a **channel** zeruje wybrane kanały na wyjściu bloku. Domyślnie pomiar obejmuje środkowy i ostatni blok, 5% i 20% kanałów. `--extended` obejmuje wszystkie bloki, siedem poziomów od 1% do 30%, trzy maski losowe i więcej wartości α. To kosztowna opcja. Tabela ablation_split opisuje podział na kalibrację i ocenę. Przy jednej partii lub braku identyfikatorów podział odbywa się po pozycjach. KL jest liczone od oryginału do wariantu. Maskowanie nie mierzy przyspieszenia po fizycznym zmniejszeniu modelu.
- **gradients** i **conflicts** podają normy i cosinusy gradientów nieważonych funkcji diagnostycznych dla każdego batcha. Warto filtrować po konkretnym bloku. Model pracuje w eval, One-BN w V10 używa statystyk badanej porcji bez zmiany buforów. **bn_divergence** porównuje obie gałęzie. `--update-lr 0.000025` oblicza względną normę hipotetycznego kroku zwykłego SGD dla sumy tych funkcji. Nie odtwarza AdamW, clippingu, harmonogramu ani rzeczywistych wag treningowych.

## Wrażliwość na wejście

```bash
python chess/scripts/diagnose_model.py chess/models/best_model_v9_il.pt chess/models/best_model_v10_il.pt --tests inputs --positions 4096 --input-positions 512
```

Test `inputs` działa również domyślnie. Z głównej próbki wybiera do 128, 512 lub 2048 pozycji zależnie od profilu. Opcja `--input-positions` zmienia ten limit. Losowanie z ziarnem rezerwuje miejsca dla różnych długości historii, więc częstość krótkich historii w tym teście nie odzwierciedla częstości w zbiorze. `history=0` oznacza brak poprzednich pozycji w tensorze. Długość rozpoznajemy po obecności bierek w poprzednich ramkach.

- **input_planes** zeruje osobno każdą płaszczyznę. Numeracja od zera, history.-1 to ostatni półruch. Kolumny policy_grad_l2 i wdl_grad_l2 podają średnią normę gradientu błędu CE po 64 polach oryginalnej płaszczyzny na pozycjach z etykietą. Nie wymagają aktualizacji wag.
- **input_groups** zeruje całe grupy cech. W V10 wyzerowanie wszystkich płaszczyzn historii różni się od standardowego uzupełniania braków, które zapisuje −1 w polu powtórzeń.
- **input_history** pokazuje oryginalne predykcje (baseline), usunięcie historii zgodnie z kontraktem enkodera oraz RMS kolejnych bloków. V10 ma też zmianę −1 na 0 tylko w pustych ramkach wśród pierwszych k ramek od najstarszej i osobno symulację nieznanej liczby powtórzeń aktualnej pozycji.

Poza baseline średnie zmian dotyczą tylko wejść faktycznie zmienionych przez daną maskę. Sprawdź liczebność changed i liczbę wyników nonfinite. Pusta metryka przy changed=0 oznacza brak obserwacji. Policy KL jest liczone od oryginału przy stałej masce legalnych ruchów, top1_change to odsetek zmian najlepszego ruchu, abs_q_change to średnia bezwzględna zmiana P(W) − P(L). Zerowanie może tworzyć niemożliwe pozycje i niespójne cechy pochodne. Wynik nie dowodzi zbędności płaszczyzny ani poprawności alternatywnego kodowania.
