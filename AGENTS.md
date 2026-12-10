# Zasady implementacji

- Funkcjonalność zaimplementowana w C++ ma działać wyłącznie przez C++. Nie dodawaj ani nie utrzymuj fallbacków do Pythona dla tych samych operacji.
- Gdy wymagany moduł C++ jest niedostępny lub nie działa, zgłoś czytelny błąd zamiast po cichu uruchamiać implementację w Pythonie.
- Nie dodawaj martwych fallbacków, nieużywanych implementacji zapasowych ani kodu awaryjnego „na przyszłość”.
- Przy zmianach w istniejącym kodzie usuwaj fallbacki do Pythona w zmienianym zakresie. Python może nadal pełnić rolę warstwy sterującej, ale nie zastępować implementacji C++.

# Weryfikacja zmian

- Dla małych, prostych zmian nie dodawaj ani nie uruchamiaj testów. Wystarczy przegląd zmienionego kodu lub diffu.
- Testy stosuj przy większych zmianach lub istotnym ryzyku błędu; dobieraj ich zakres proporcjonalnie do zmiany.
- Przed porównaniem jakości lub wydajności z baseline upewnij się, że porównywane implementacje są poprawnie i optymalnie zaprogramowane dla danego zadania, aby wynik nie wynikał z zaniedbań implementacyjnych.
- Po zakończeniu weryfikacji usuwaj utworzone przez siebie pliki testów i tymczasowe artefakty testowe. Nie usuwaj istniejących testów projektu.
- Przy sprawdzaniu parsera PGN używaj istniejących danych lub twórz tymczasowe pliki w systemowym katalogu tymczasowym poza repozytorium i sprzątaj je także po błędzie.
