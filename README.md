# Computer Vision – Laboratoria (WidzK2026)

Repozytorium zawiera rozwiązania zadań laboratoryjnych z przedmiotu **Computer Vision (Widzenie Komputerowe)** zrealizowane w Pythonie z wykorzystaniem biblioteki OpenCV oraz PyTorch (YOLO).

## Struktura projektu

* `main.py` – główny program uruchamiający podgląd z kamery na żywo. Klawisz **`[c]`** przełącza między wszystkimi zaimplementowanymi algorytmami.
* `camera_stream.py` – wielowątkowe pobieranie klatek z kamery (wzorzec producent–konsument z buforem cyklicznym).
* `vision_utils.py` – funkcje pomocnicze do rysowania ramek, okręgów, panelu HUD oraz wyświetlania obrazów.
* `detectors_classical.py` – klasyczne metody detekcji (Lab 1–4): naiwna pętla, `SimpleBlobDetector`, transformata Hougha oraz wykrywanie grzbietów (macierz Hessego).
* `detector_yolo.py` – wykrywanie czerwonej kulki z użyciem sieci neuronowej YOLO11n (Lab 5).
* `detector_ar.py` – pełny potok Augmented Reality (AR kroki 1–4):
  * **Krok 1:** wykrywanie kwadratów i ich hierarchii zagnieżdżeń (`RETR_TREE`).
  * **Krok 2:** prostowanie perspektywy (`getPerspectiveTransform` + `warpPerspective`).
  * **Krok 3:** estymacja pozy 2D → 3D (`solvePnP`) i rzutowanie sześcianu 3D oraz osi XYZ (`projectPoints`).
  * **Krok 4:** rozpoznawanie orientacji taga (czarna kropka w rogu) oraz stabilizacja obrazu przez **Optical Flow** (Lucas-Kanade).

## Uruchomienie

```bash
pip install -r requirements.txt
python main.py
```

### Sterowanie w oknie podglądu

* `[c]` – zmiana aktywnego algorytmu
* `[f]` – przełączenie interpolacji w AR Krok 2 (`INTER_LANCZOS4` ↔ `INTER_LINEAR`)
* `[b]` – przełączenie trybu bufora kamery (bufor cykliczny ↔ bez bufora)
* `[q]` – wyjście z programu