# Plan: nowe metody numeryczne, adaptacyjny krok i panel w GUI

Status: **wykonany** (2026-12-17).

Odstępstwa od planu:
* Rosenbrock: zamiast **ROS3P** jest **ROS2** (Verwer i in. 1999). Wbudowany estymator błędu ROS3P
  wynosi zero dla każdego problemu liniowego (np. czystej dyfuzji), więc przy presetach Turinga dawał
  błąd 2e-3 przy rtol = 1e-4. ROS2 jest L-stabilna, ma działający estymator i pozwala używać tego
  samego LU przez wiele kroków.
* Wykres `dt(t)` jest w osobnej zakładce *Time step*, nie w *Time series*.

## Ustalenia

| Temat | Decyzja |
|---|---|
| Zakres | wspólny moduł `schemes.py` + nowy notatnik `FHN_methods.ipynb` (pozostałe modele można podpiąć później) |
| Metody | Euler, IMEX, Crank-Nicolson, RK4, ETDRK4 (stały krok); TR-BDF2, BDF2, Rosenbrock ROS2 (adaptacyjne) |
| TR-BDF2 | w pełni niejawny (dyfuzja + reakcja), Newton z rzadkim jakobianem |
| Przyciski 1–5 | ustawiają `dt_max`: 1e-3, 1e-1, 1e1, 1e3, 1e5 (lista w notatniku, łatwa do zmiany) |
| Duże kroki | dozwolone; metoda może się wysypać, okno przywraca ostatni dobry stan i pokazuje komunikat |
| Tolerancja | dokładniejsza niż typowa: `rtol = 1e-4`, `atol = 1e-6`, edytowalna w panelu |
| Notatnik | nowy plik `FHN_methods.ipynb`; `FHN_RK4.ipynb` zostaje bez zmian |
| Język | kod, komentarze i GUI po angielsku |
| FHN `u^3` | w kodzie zostaje `u - u^3 - v` (c = 1); opisy w notatniku poprawione do tej postaci |
| Biblioteki | metody pisane ręcznie; z SciPy tylko `scipy.sparse`, `splu`/`factorized`, `scipy.fft`; `solve_ivp` wyłącznie jako rozwiązanie odniesienia w testach; bez nowych zależności |

## 1. `schemes.py` (obok `matrices.py`)

* Fabryka `make_scheme(method, reaction, L, diffusion, ...)` zwraca parę `build(p)` / `step(U, p, M)`
  zgodną z obecnym interfejsem.
  * `diffusion(p)` zwraca listę współczynników dyfuzji dla składników (modele nazywają je różnie:
    `Du, Dv` albo jedno `D` w `three_species.py`), więc działa dla 2 i 3 składników.
  * ETDRK4 dostaje dodatkowo `bc`, `N`, `dim`, `h`.
* Jakobian: reakcja jest punktowa, więc n dodatkowych wywołań `reaction` (różnice skończone)
  daje bloki n×n we wszystkich punktach siatki. Pełny rzadki jakobian:
  `J = blockdiag(D_k L) + [sprzężenia reakcji]`.
* Metody ze stałym krokiem (`dt = dt_max` z przycisku):
  * jawny Euler, IMEX (dyfuzja niejawnie), Crank-Nicolson + jawna reakcja, RK4 (bez automatycznych podkroków),
  * ETDRK4 (Cox-Matthews): `exp(dt D L)` diagonalizowane przez DCT-II (Neumann), FFT (periodyczne),
    DST-II (Dirichlet), funkcje φ całką konturową Kassama-Trefethena.
* Metody adaptacyjne:
  * **TR-BDF2** (γ = 2 − √2): etap trapezowy + etap BDF2, oba z tą samą macierzą iteracji
    `I − (γ/2) dt J` (jedno LU na krok); uproszczony Newton; estymator błędu Hosea-Shampine.
  * **Rosenbrock ROS2** (rząd 2, L-stabilna; estymator z rozwiązania 1. rzędu): liniowo-niejawna, bez Newtona.
  * **BDF2 ze zmiennym krokiem**: współczynniki zależne od ilorazu kroków, Newton; pierwszy krok
    po resecie liczony TR-BDF2; błąd z różnicy predyktor (ekstrapolacja) – korektor.
  * Kontroler kroku: współczynnik bezpieczeństwa 0.9, zmiana kroku ograniczona do 0.2–5×,
    `dt ≤ dt_max`; brak zbieżności Newtona = odrzucenie kroku i zmniejszenie `dt`.
* Każda metoda rozpisana krok po kroku ze wzorami w komentarzach (czytelna dla studentów).

## 2. Zmiany w `rdgui` (wstecznie kompatybilne – stare pliki modeli działają bez zmian)

* `simulator.py`: `step` może zwrócić `(U, info)`, gdzie `info` zawiera faktyczne `dt`,
  liczbę odrzuconych kroków i iteracji Newtona; czas `t` = suma faktycznych kroków.
  Jeśli `step` zwraca samą tablicę – jak dotąd (`t += p["dt"]`).
* Pamięć metod (poprzedni stan dla BDF2, ostatni `dt` metod adaptacyjnych) czyszczona po
  Reset, Load state, kliknięciu myszą, zmianie parametru i zmianie metody.
* Nowy panel **Method** w `SimulationWindow` (więc `FHNWindow` z notatnika dostaje go automatycznie):
  * lista metod – zmiana w trakcie symulacji, bez restartu stanu,
  * przyciski **1 2 3 4 5** → `dt_max`,
  * pola `rtol` / `atol`,
  * podgląd: metoda, aktualny `dt`, odrzucone kroki, iteracje Newtona.
* Zakładka *Time series*: dodatkowy wykres `dt(t)` (widać pracę adaptacji).
* `run(...)` / `run_fhn(...)`: opcjonalne argumenty `methods=...`, `speed_levels=...`; bez nich
  okno wygląda i działa jak dotąd.

## 3. Notatnik `FHN_methods.ipynb` (kopia `FHN_RK4.ipynb`)

* Sekcja 4: import `schemes.py`, wybór metody startowej (`SCHEME = "tr-bdf2"`), lista `SPEED_LEVELS`.
* Markdown ze wzorami nowych metod (TR-BDF2, BDF2, ROS2, ETDRK4) i opisem adaptacji kroku.
* Opisy modelu poprawione do `u_t = Du Δu + u − u^3 − v` (zgodnie z kodem i `CUBIC = 1`).
* Reszta (portret fazowy, przedziały stabilności) bez zmian.

## 4. Testy `tests/test_schemes.py`

* Rząd zbieżności każdej metody (1, 2, 3 lub 4) na małym problemie 1D, w porównaniu z `solve_ivp`
  (Radau, bardzo mała tolerancja).
* Adaptacja: krok rośnie, gdy rozwiązanie się uspokaja; trzyma się `dt_max`.
* Każdy preset FHN: kilka kroków każdą metodą bez otwierania okna.
* Stare modele (`*.py`) importują się i robią krok bez zmian.
