# ar_krok_1: wykrywanie kwadratow (obramowan tagow AR) wraz z hierarchia zagniezdzen (kwadrat w kwadracie)
# ar_krok_2: prostowanie perspektywy wykrytych kwadratow (getPerspectiveTransform + warpPerspective)

from pathlib import Path
import sys

import cv2 as cv
import numpy as np

from vision_utils import readImage, showImageResult


# =====================================================================
# AR KROK 1: PRZETWARZANIE WSTEPNE, KONTURY, HIERARCHIA I KWADRATY
# =====================================================================

def preprocessForContours(
    image: np.ndarray,
    blur_kernel_size: int = 5,
    threshold_block_size: int = 11,
    threshold_constant: int = 4,
) -> np.ndarray:
    """
    Przygotowuje surowa klatke BGR do funkcji cv.findContours zgodnie z poleceniem AR krok 1:
    1) konwersja do skali szarosci,
    2) rozmycie filtrem Gaussa (usuwa drobny szum matrycy kamery),
    3) binaryzacja adaptacyjna metoda Gaussa (odporna na nierowne oswietlenie).
    """
    # 1) redukujemy 3 kanaly BGR do 1 kanalu jasnosci (kolor nie jest potrzebny dla czarno-bialych ramek)
    gray_image = cv.cvtColor(image, cv.COLOR_BGR2GRAY)

    # upewniamy sie, ze rozmiar jadra Gaussa jest nieparzysty i wynosi co najmniej 3 (wymog OpenCV)
    valid_blur_size = max(3, blur_kernel_size | 1)

    # 2) rozmycie Gaussa wygladza szum, dzieki czemu findContours nie tworzy tysiecy falszywych mikrokonturow
    blurred_image = cv.GaussianBlur(gray_image, (valid_blur_size, valid_blur_size), 0)

    # upewniamy sie, ze rozmiar okna progowania adaptacyjnego jest nieparzysty i >= 3
    valid_block_size = max(3, threshold_block_size | 1)

    # 3) progowanie adaptacyjne z wagami Gaussa (ADAPTIVE_THRESH_GAUSSIAN_C):
    # THRESH_BINARY_INV zamienia ciemne ramki w biale (255) na czarnym tle (0), bo findContours szuka bialych obiektow
    binary_image = cv.adaptiveThreshold(
        blurred_image,
        255,
        cv.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv.THRESH_BINARY_INV,
        valid_block_size,
        threshold_constant,
    )

    return binary_image


def computeMaxAbsCosine(quad_points: np.ndarray) -> float:
    """
    Oblicza maksymalny modul cosinusa katow wewnetrznych czworokata.
    Dla kata prostego (90 stopni) |cos(90)| = 0.0; dla bardzo ostrego lub rozwartego kata wartosc zbliza sie do 1.0.
    """
    # splaszczamy tablice z ksztaltu (4, 1, 2) do wygodnej macierzy (4, 2) typu float32
    points = quad_points.reshape(4, 2).astype(np.float32)
    max_abs_cos = 0.0

    for corner_index in range(4):
        # pobieramy poprzedni, biezacy i nastepny wierzcholek wielokata (modulo zamyka petle po 4 rogach)
        prev_point = points[(corner_index - 1) % 4]
        curr_point = points[corner_index]
        next_point = points[(corner_index + 1) % 4]

        # budujemy dwa wektory wychodzace z biezacego naroznika wzdloz sasiadujacych bokow
        vector_1 = prev_point - curr_point
        vector_2 = next_point - curr_point

        # obliczamy dlugosci obu wektorow (norma euklidesowa)
        norm_1 = float(np.linalg.norm(vector_1))
        norm_2 = float(np.linalg.norm(vector_2))
        if norm_1 < 1e-6 or norm_2 < 1e-6:
            return 1.0

        # ze wzoru na iloczyn skalarny: cos(theta) = (v1 . v2) / (|v1| * |v2|)
        cos_angle = float(np.dot(vector_1, vector_2) / (norm_1 * norm_2))
        max_abs_cos = max(max_abs_cos, abs(cos_angle))

    return max_abs_cos


def isValidSquareCandidate(
    contour: np.ndarray,
    frame_area: float,
    min_area: float = 400.0,
    max_area_ratio: float = 0.85,
    approx_epsilon_ratio: float = 0.03,
    min_side_length: float = 15.0,
    min_side_ratio: float = 0.45,
    max_abs_cosine: float = 0.70,
) -> tuple[bool, np.ndarray | None, float]:
    """
    Sprawdza, czy pojedynczy kontur moze byc kwadratowa ramka znacznika AR (rowniez widziana pod katem).
    Zwraca krotke: (czy_poprawny, 4_wierzcholki_lub_None, pole_powierzchni).
    """
    # obliczamy pole konturu wzorem Greena (w pikselach kwadratowych)
    area = float(cv.contourArea(contour))

    # odrzucamy drobny szum oraz kontur obejmujacy cala krawedz ekranu
    if area < min_area or area > frame_area * max_area_ratio:
        return False, None, area

    # obliczamy obwod zamknietego konturu (True oznacza figure zamknieta)
    perimeter = float(cv.arcLength(contour, True))
    if perimeter < 1e-6:
        return False, None, area

    # algorytm Douglasa-Peuckera upraszcza poszarpany kontur z setek pikseli do prostego wielokata
    # epsilon = approx_epsilon_ratio * perimeter okresla maksymalne dopuszczalne odchylenie od oryginalnej krzywej
    approximated_polygon = cv.approxPolyDP(contour, approx_epsilon_ratio * perimeter, True)

    # szukamy wylacznie czworokatow (kwadrat w rzucie perspektywicznym nadal ma dokladnie 4 wierzcholki)
    if len(approximated_polygon) != 4:
        return False, None, area

    # odrzucamy figury wklesle (np. ksztalt grotu strzaly lub litery L) - kwadrat w perspektywie jest zawsze wypukly
    if not cv.isContourConvex(approximated_polygon):
        return False, None, area

    # wyciagamy 4 narozniki jako tablice (4, 2) i mierzymy dlugosci wszystkich 4 bokow
    corners = approximated_polygon.reshape(4, 2).astype(np.float32)
    side_lengths = [
        float(np.linalg.norm(corners[(index + 1) % 4] - corners[index]))
        for index in range(4)
    ]

    shortest_side = min(side_lengths)
    longest_side = max(side_lengths)

    # odrzucamy mikroskopijne boki oraz bardzo waskie, wydluzone paski (np. kable, listwy)
    # prog 0.45 przepuszcza kwadraty mocno pochylone w perspektywie (trapezy) oraz odreczne kwadraty z Painta
    if shortest_side < min_side_length or (shortest_side / longest_side) < min_side_ratio:
        return False, None, area

    # sprawdzamy katy w naroznikach: |cos| <= 0.70 odpowiada katom w zakresie ok. 45..135 stopni
    if computeMaxAbsCosine(approximated_polygon) > max_abs_cosine:
        return False, None, area

    return True, approximated_polygon, area


def findNearestKeptAncestor(
    contour_index: int,
    hierarchy_array: np.ndarray,
    contour_to_square_index: dict[int, int],
) -> int | None:
    """
    Wedruje w gore drzewa hierarchii RETR_TREE (przez pole Parent = indeks 3),
    az znajdzie najblizszego przodka bedacego zaakceptowanym kwadratem.
    Dzieki temu obslugujemy zarowno zagniezdzenie bezposrednie, jak i przez pominieta wewnetrzna scianke ramki.
    """
    # hierarchy_array[i] = [Next, Previous, First_Child, Parent]; wartosc -1 oznacza brak rodzica
    parent_contour_index = int(hierarchy_array[contour_index][3])

    while parent_contour_index != -1:
        if parent_contour_index in contour_to_square_index:
            return contour_to_square_index[parent_contour_index]
        # wspinamy sie o poziom wyzej w drzewie (np. z wewnetrznej scianki kwadratu #3 na jego zewnetrzna scianke)
        parent_contour_index = int(hierarchy_array[parent_contour_index][3])

    return None


def detectSquareCandidatesStep1(
    image: np.ndarray,
    min_area: float = 400.0,
    approx_epsilon_ratio: float = 0.03,
) -> list[dict]:
    """
    Rdzen AR Kroku 1: znajduje wszystkie kwadraty na obrazie oraz rozpoznaje relacje
    zagniezdzenia (kwadrat wewnatrz kwadratu, np. 3 -> 4 z rysunku profesora).

    Zwraca liste slownikow; kazdy slownik opisuje jeden wykryty kwadrat:
      - square_id: czytelny numer (1, 2, 3, ...)
      - contour_index: oryginalny indeks konturu z cv.findContours
      - corners: tablica 4 wierzcholkow (4, 1, 2)
      - area: pole powierzchni w pikselach^2
      - center: wspolrzedne srodka (cx, cy)
      - parent_square_id: numer kwadratu obejmujacego lub None (dla kwadratow zewnetrznych)
      - nesting_depth: glebokosc zagniezdzenia (0 = zewnetrzny, 1 = wewnatrz innego kwadratu, itd.)
    """
    frame_height, frame_width = image.shape[:2]
    frame_area = float(frame_height * frame_width)

    # kroki 1-3: skala szarosci -> rozmycie Gaussa -> progowanie adaptacyjne Gaussa
    binary_image = preprocessForContours(image)

    # krok 4: szukamy WSZYSTKICH konturow wraz z pelnym drzewem hierarchii (cv.RETR_TREE)!
    # UWAGA: uzycie cv.RETR_EXTERNAL pomineloby kwadrat wewnatrz kwadratu (przypadek 3 - 4 od profesora)
    # CHAIN_APPROX_SIMPLE kompresuje proste odcinki do ich punktow krancowych, oszczedzajac pamiec i czas
    contours, hierarchy = cv.findContours(binary_image, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)

    if hierarchy is None or len(contours) == 0:
        return []

    # OpenCV zwraca hierarchie o ksztalcie (1, N, 4), wiec zdejmujemy zewnetrzny wymiar do (N, 4)
    hierarchy_array = hierarchy[0]

    # etap A: zbieramy wszystkie surowe kontury spelniajace geometryczne kryteria kwadratu
    raw_candidates: list[dict] = []
    for contour_index, contour in enumerate(contours):
        is_valid, approx_quad, area = isValidSquareCandidate(
            contour,
            frame_area=frame_area,
            min_area=min_area,
            approx_epsilon_ratio=approx_epsilon_ratio,
        )
        if not is_valid or approx_quad is None:
            continue

        # wyznaczamy srodek geometryczny (centroid) oraz przekatna kwadratu do deduplikacji podwojnych scianek
        points = approx_quad.reshape(4, 2).astype(np.float32)
        center_x = float(np.mean(points[:, 0]))
        center_y = float(np.mean(points[:, 1]))
        diagonal = float(np.linalg.norm(points[2] - points[0]))

        raw_candidates.append(
            {
                "contour_index": contour_index,
                "corners": approx_quad,
                "area": area,
                "center": (center_x, center_y),
                "diagonal": diagonal,
            }
        )

    # sortujemy kandydatow malejaco po polu: dzieki temu kwadrat zewnetrzny (#3) zawsze zostanie przetworzony przed wewnetrznym (#4)
    raw_candidates.sort(key=lambda item: item["area"], reverse=True)

    # etap B: filtrujemy podwojne krawedzie tej samej ramki (zewnetrzna vs wewnetrzna scianka kreski)
    # oraz budujemy jawna relacje rodzic -> dziecko miedzy prawdziwymi kwadratami
    detected_squares: list[dict] = []
    contour_to_square_index: dict[int, int] = {}

    for candidate in raw_candidates:
        contour_index = candidate["contour_index"]
        ancestor_square_index = findNearestKeptAncestor(contour_index, hierarchy_array, contour_to_square_index)

        if ancestor_square_index is not None:
            ancestor_square = detected_squares[ancestor_square_index]

            # sprawdzamy, czy ten kontur to tylko wewnetrzna scianka tej samej grubej czarnej ramki
            # (koncentryczny potomek o niemal identycznym srodku i bardzo zblizonym polu powierzchni)
            area_ratio = candidate["area"] / max(1.0, ancestor_square["area"])
            center_distance = float(
                np.hypot(
                    candidate["center"][0] - ancestor_square["center"][0],
                    candidate["center"][1] - ancestor_square["center"][1],
                )
            )

            # jesli potomek ma >= 72% pola przodka i ten sam srodek (odchylenie <= 6% przekatnej), to wewnetrzna krawedz tej samej ramki -> pomijamy go
            # UWAGA: prawdziwy kwadrat #4 w srodku #3 nadal znajdzie przodka #3, bo findNearestKeptAncestor wspina sie w gore drzewa przez pominieta scianke!
            if area_ratio >= 0.72 and center_distance <= 0.06 * ancestor_square["diagonal"]:
                continue

            parent_square_id = ancestor_square["square_id"]
            nesting_depth = ancestor_square["nesting_depth"] + 1
        else:
            parent_square_id = None
            nesting_depth = 0

        # przypisujemy czytelny numer (1, 2, 3, 4...) i rejestrujemy kontur w mapie przodkow
        square_id = len(detected_squares) + 1
        contour_to_square_index[contour_index] = len(detected_squares)

        detected_squares.append(
            {
                "square_id": square_id,
                "contour_index": contour_index,
                "corners": candidate["corners"],
                "area": candidate["area"],
                "center": candidate["center"],
                "diagonal": candidate["diagonal"],
                "parent_square_id": parent_square_id,
                "nesting_depth": nesting_depth,
            }
        )

    return detected_squares


def drawDetectedSquares(image: np.ndarray, detected_squares: list[dict]) -> np.ndarray:
    """
    Rysuje na obrazie wykryte kwadraty:
    - kwadraty zewnetrzne (poziom 0): zielony obrys + etykieta '#ID',
    - kwadraty zagniezdzone (kwadrat w kwadracie): pomaranczowo-fioletowy obrys,
      wyrazny znaczek w srodku (krzyzyk + kolko) oraz etykieta '#ID [IN #PARENT]'.
    """
    for square in detected_squares:
        corners = square["corners"]
        square_id = square["square_id"]
        parent_id = square["parent_square_id"]
        center_x = int(round(square["center"][0]))
        center_y = int(round(square["center"][1]))

        if parent_id is None:
            # kwadrat zewnetrzny (bez rodzica) - kolor zielony (BGR)
            outline_color = (0, 255, 0)
            label_text = f"#{square_id}"
        else:
            # kwadrat wewnatrz innego kwadratu (przypadek 3 - 4 od profesora) - wyrazny kolor magenta
            outline_color = (255, 0, 255)
            label_text = f"#{square_id} [IN #{parent_id}]"

            # rysujemy specjalny znaczek w srodku zagniezdzonego kwadratu (kolko + krzyzyk) jako potwierdzenie rozpoznania
            marker_radius = max(6, int(round(square["diagonal"] * 0.12)))
            cv.circle(image, (center_x, center_y), marker_radius, (0, 165, 255), 2, cv.LINE_AA)
            cv.line(image, (center_x - marker_radius, center_y), (center_x + marker_radius, center_y), (0, 165, 255), 2)
            cv.line(image, (center_x, center_y - marker_radius), (center_x, center_y + marker_radius), (0, 165, 255), 2)

        # rysujemy 4 boki wykrytego czworokata (True = zamknieta lamana)
        cv.polylines(image, [corners], True, outline_color, 3, cv.LINE_AA)

        # wyznaczamy bezpieczna pozycje etykiety nad gorna krawedzia kwadratu
        flat_points = corners.reshape(4, 2)
        text_x = max(10, int(np.min(flat_points[:, 0])))
        text_y = max(30, int(np.min(flat_points[:, 1])) - 8)

        # czarna obwodka pod napisem gwarantuje czytelnosc na bialej kartce i na ciemnym tle
        cv.putText(image, label_text, (text_x, text_y), cv.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4, cv.LINE_AA)
        cv.putText(image, label_text, (text_x, text_y), cv.FONT_HERSHEY_SIMPLEX, 0.65, outline_color, 2, cv.LINE_AA)

    return image


def detectArSquaresStep1(source: str | Path | np.ndarray) -> np.ndarray | None:
    """
    Callback dla AR Kroku 1 zgodny z kontraktem main.py (przyjmuje plik lub klatke z kamery, zwraca obraz z rysunkami).
    """
    image = readImage(source)
    if image is None:
        return None

    # wykrywamy kwadraty wraz z drzewem zagniezdzen
    detected_squares = detectSquareCandidatesStep1(image)

    # nanosimy obrysy, etykiety hierarchii oraz znaczki na kwadratach zagniezdzonych
    drawDetectedSquares(image, detected_squares)

    return image


# =====================================================================
# AR KROK 2: SORTOWANIE NAROZNIKOW, HOMOGRAFIA I PROSTOWANIE TAGOW
# =====================================================================

def orderQuadCorners(raw_corners: np.ndarray) -> np.ndarray:
    """
    Uporzadkowuje 4 dowolne narozniki czworokata w stalej kolejnosci zgodnej ze wskazowkami zegara:
      [0] Lewy-Gorny (TL), [1] Prawy-Gorny (TR), [2] Prawy-Dolny (BR), [3] Lewy-Dolny (BL).

    Dlaczego uzywamy kata biegunowego atan2 zamiast prostej sumy/roznicy?
    Bo przy kwadracie obroconym o 45 stopni (romb) metoda sumy/roznicy potrafi zdublowac punkty,
    natomiast sortowanie katowe wokol srodka zawsze daje poprawny obwod bez skrzyzowanej "kokardki".
    """
    # przeksztalcamy wejscie (np. (4, 1, 2)) na tablice 4 punktow (4, 2) typu float32 wymaganego przez getPerspectiveTransform
    points = raw_corners.reshape(4, 2).astype(np.float32)

    # obliczamy srodek ciezkosci (centroid) czworokata
    centroid = np.mean(points, axis=0)

    # liczymy kat kazdego naroznika wzgledem srodka (w ukladzie obrazu os Y rosnie w dol, wiec rosnacy atan2 idzie zgodnie z zegarem)
    angles = np.arctan2(points[:, 1] - centroid[1], points[:, 0] - centroid[0])
    clockwise_points = points[np.argsort(angles)]

    # obracamy cyklicznie tablice tak, aby punkt o najmniejszej sumie (x + y), czyli Lewy-Gorny (TL), wyladowal na indeksie 0
    top_left_index = int(np.argmin(clockwise_points[:, 0] + clockwise_points[:, 1]))
    ordered_points = np.roll(clockwise_points, -top_left_index, axis=0)

    return ordered_points.astype(np.float32)


def warpSquareToTag(
    image: np.ndarray,
    raw_corners: np.ndarray,
    tag_size: int = 200,
    use_lanczos_and_fill: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Rdzen AR Kroku 2: wyznacza macierz homografii 3x3 (cv.getPerspectiveTransform) i prostuje
    przekrzywiony czworokat do plaskiego kwadratu o znanych wymiarach tag_size x tag_size (cv.warpPerspective).

    Zwraca krotke: (wyprostowany_tag, uporzadkowane_narozniki_src, macierz_homografii_3x3).
    """
    # 1) porzadkujemy 4 narozniki z obrazu kamery: [TL, TR, BR, BL]
    src_corners = orderQuadCorners(raw_corners)

    # 2) definiujemy 4 docelowe narozniki idealnego, plaskiego kwadratu o znanych wymiarach (tag_size x tag_size)
    max_coord = float(tag_size - 1)
    dst_corners = np.array(
        [
            [0.0, 0.0],              # [0] Lewy-Gorny (TL)
            [max_coord, 0.0],        # [1] Prawy-Gorny (TR)
            [max_coord, max_coord],  # [2] Prawy-Dolny (BR)
            [0.0, max_coord],        # [3] Lewy-Dolny (BL)
        ],
        dtype=np.float32,
    )

    # 3) wyliczamy macierz przekształcenia perspektywicznego (homografie 3x3) mapujaca src_corners -> dst_corners
    perspective_matrix = cv.getPerspectiveTransform(src_corners, dst_corners)

    # 4) dobieramy flagi zgodnie z poleceniem AR krok 2:
    # - domyslnie: cv.INTER_LINEAR (szybka interpolacja dwuliniowa z 4 sasiadow)
    # - wariant z polecenia: cv.INTER_LANCZOS4 (ostra interpolacja z 64 sasiadow 8x8) | cv.WARP_FILL_OUTLIERS (bezpieczne wypelnienie pikseli spoza kadru)
    if use_lanczos_and_fill:
        warp_flags = cv.INTER_LANCZOS4 | cv.WARP_FILL_OUTLIERS
    else:
        warp_flags = cv.INTER_LINEAR

    # 5) wykonujemy wlasciwe prostowanie perspektywy z calego obrazu do wycinka o wymiarze taga
    warped_tag = cv.warpPerspective(
        image,
        perspective_matrix,
        (tag_size, tag_size),
        flags=warp_flags,
    )

    return warped_tag, src_corners, perspective_matrix


def warpAllDetectedTags(
    source: str | Path | np.ndarray,
    tag_size: int = 200,
    use_lanczos_and_fill: bool = True,
) -> tuple[np.ndarray | None, list[dict]]:
    """
    Funkcja pomocnicza (np. do testow na plikach): uruchamia Krok 1, a nastepnie prostuje kazdy znaleziony kwadrat
    do osobnego obrazu tag_size x tag_size. Zwraca (obraz_wejsciowy, lista_wynikow_z_polami_warped_tag).
    """
    image = readImage(source)
    if image is None:
        return None, []

    detected_squares = detectSquareCandidatesStep1(image)
    warped_results: list[dict] = []

    for square in detected_squares:
        warped_tag, ordered_corners, homography_matrix = warpSquareToTag(
            image,
            square["corners"],
            tag_size=tag_size,
            use_lanczos_and_fill=use_lanczos_and_fill,
        )
        warped_results.append(
            {
                **square,
                "ordered_corners": ordered_corners,
                "homography_matrix": homography_matrix,
                "warped_tag": warped_tag,
            }
        )

    return image, warped_results


def drawOrderedCornerMarkers(image: np.ndarray, ordered_corners: np.ndarray) -> None:
    """
    Rysuje kolorowe kropki z numerami 0..3 w naroznikach kwadratu (TL, TR, BR, BL),
    aby na zywo zweryfikowac poprawnosc kolejnosci punktow przekazywanych do getPerspectiveTransform.
    """
    corner_colors = [
        (0, 0, 255),     # 0: TL - czerwony
        (0, 255, 0),     # 1: TR - zielony
        (255, 0, 0),     # 2: BR - niebieski
        (0, 255, 255),   # 3: BL - zolty
    ]

    for corner_index, (coord_x, coord_y) in enumerate(ordered_corners):
        point_int = (int(round(coord_x)), int(round(coord_y)))
        color = corner_colors[corner_index]
        cv.circle(image, point_int, 5, color, -1, cv.LINE_AA)
        cv.putText(
            image,
            str(corner_index),
            (point_int[0] + 6, point_int[1] - 4),
            cv.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 0, 0),
            3,
            cv.LINE_AA,
        )
        cv.putText(
            image,
            str(corner_index),
            (point_int[0] + 6, point_int[1] - 4),
            cv.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv.LINE_AA,
        )


def drawWarpedPreviewStrip(
    canvas: np.ndarray,
    warped_results: list[dict],
    use_lanczos_and_fill: bool,
    preview_size: int = 150,
    max_previews: int = 3,
) -> np.ndarray:
    """
    Naklada po prawej stronie klatki panel podgladu (Picture-in-Picture) z wyprostowanymi tagami.
    Dzieki temu AR Krok 2 dziala plynnie w jednym oknie main.py bez otwierania wielu migajacych okienek.
    """
    frame_height, frame_width = canvas.shape[:2]
    margin = 12
    header_height = 24

    # zabezpieczenie na wypadek bardzo malego obrazu testowego
    effective_preview_size = min(preview_size, max(60, frame_width // 4))
    panel_x = frame_width - effective_preview_size - margin
    if panel_x < 10:
        return canvas

    # wyswietlamy maksymalnie max_previews najwazniejszych tagow (priorytet dla zagniezdzonych, np. tagu #4 w #3)
    prioritized_results = sorted(
        warped_results,
        key=lambda item: (item["nesting_depth"] > 0, item["area"]),
        reverse=True,
    )[:max_previews]

    mode_badge = "LANCZOS4+FILL" if use_lanczos_and_fill else "INTER_LINEAR"

    for slot_index, item in enumerate(prioritized_results):
        top_y = margin + slot_index * (effective_preview_size + header_height + margin)
        bottom_y = top_y + header_height + effective_preview_size

        # przestajemy rysowac, jesli kolejny podglad nie zmiesci sie juz na wysokosci ekranu
        if bottom_y + margin > frame_height:
            break

        # pasek naglowka nad wyprostowanym tagiem
        border_color = (255, 0, 255) if item["parent_square_id"] is not None else (0, 255, 0)
        cv.rectangle(canvas, (panel_x - 2, top_y), (panel_x + effective_preview_size + 2, top_y + header_height), (25, 25, 25), -1)

        parent_suffix = f" (in #{item['parent_square_id']})" if item["parent_square_id"] is not None else ""
        header_text = f"Tag #{item['square_id']}{parent_suffix}"
        cv.putText(
            canvas,
            header_text,
            (panel_x + 4, top_y + 17),
            cv.FONT_HERSHEY_SIMPLEX,
            0.46,
            border_color,
            1,
            cv.LINE_AA,
        )

        # zmniejszamy wyprostowany tag do rozmiaru okienka podgladu i wklejamy w klatke
        thumbnail = cv.resize(item["warped_tag"], (effective_preview_size, effective_preview_size), interpolation=cv.INTER_AREA)
        img_top_y = top_y + header_height
        canvas[img_top_y : img_top_y + effective_preview_size, panel_x : panel_x + effective_preview_size] = thumbnail

        # kolorowa ramka wokol miniatury (zielona = zewnetrzny, magenta = zagniezdzony)
        cv.rectangle(
            canvas,
            (panel_x - 2, top_y),
            (panel_x + effective_preview_size + 2, img_top_y + effective_preview_size + 1),
            border_color,
            2,
        )

        # na dole pierwszego podgladu dopisujemy aktualny tryb interpolacji (przelaczany klawiszem [f] w main.py)
        if slot_index == 0:
            cv.putText(
                canvas,
                mode_badge,
                (panel_x + 4, img_top_y + effective_preview_size - 6),
                cv.FONT_HERSHEY_SIMPLEX,
                0.42,
                (0, 255, 255),
                1,
                cv.LINE_AA,
            )

    return canvas


def extractArTagsStep2(
    source: str | Path | np.ndarray,
    tag_size: int = 200,
    use_lanczos_and_fill: bool = True,
) -> np.ndarray | None:
    """
    Callback dla AR Kroku 2 zgodny z kontraktem main.py:
    wykrywa kwadraty (Krok 1), prostuje je przez getPerspectiveTransform + warpPerspective (Krok 2),
    oznacza kolejnosc naroznikow 0..3 i wyswietla wyprostowane tagi w panelu bocznym.
    """
    # UWAGA: prostowanie wykonujemy na czystej, nieporysowanej kopii obrazu, zeby nie wklejac kolorowych ramek do wyprostowanego taga!
    clean_image, warped_results = warpAllDetectedTags(
        source,
        tag_size=tag_size,
        use_lanczos_and_fill=use_lanczos_and_fill,
    )
    if clean_image is None:
        return None

    # rysujemy na osobnej kopii wizualizacyjnej obrysy z Kroku 1, numerowane narozniki 0..3 oraz podglad wyprostowanych tagow
    visual_frame = clean_image.copy()
    drawDetectedSquares(visual_frame, warped_results)

    for item in warped_results:
        drawOrderedCornerMarkers(visual_frame, item["ordered_corners"])

    drawWarpedPreviewStrip(visual_frame, warped_results, use_lanczos_and_fill=use_lanczos_and_fill)

    return visual_frame


# =====================================================================
# WBUDOWANY GENERATOR SCENY TESTOWEJ (DO SZYBKIEGO TESTU OFFLINE)
# =====================================================================

def createSyntheticArTestScene() -> np.ndarray:
    """
    Tworzy syntetyczny obraz testowy laczacy oba zadania:
    - po lewej: schemat profesora (kwadraty 1, 2, 3 oraz zagniezdzony kwadrat 4 wewnatrz 3),
    - po prawej: prawdziwy, przechylony perspektywicznie znacznik AR z asymetrycznym wzorem w srodku.
    """
    scene = np.full((620, 1020, 3), 245, dtype=np.uint8)

    # --- Czesc 1: schemat zagniezdzen profesora (1, 2, 3 - 4) ---
    cv.rectangle(scene, (50, 50), (170, 170), (20, 20, 20), 4)        # niezalezny kwadrat #1
    cv.rectangle(scene, (240, 60), (350, 170), (20, 20, 20), 4)       # niezalezny kwadrat #2
    cv.rectangle(scene, (60, 240), (420, 560), (20, 20, 20), 5)       # duzy zewnetrzny kwadrat #3
    cv.rectangle(scene, (120, 300), (210, 390), (20, 20, 20), 4)      # kwadrat #4 WEWNATRZ #3!

    # --- Czesc 2: przechylony perspektywicznie tag AR (do przetestowania Kroku 2) ---
    flat_tag = np.full((240, 240, 3), 255, dtype=np.uint8)
    cv.rectangle(flat_tag, (0, 0), (239, 239), (15, 15, 15), 24)      # gruba czarna ramka taga

    # asymetryczny wzor 3x3 w srodku + litera 'A', zeby po wyprostowaniu od razu widziec jakosc i orientacje
    pattern_cells = [(0, 0), (1, 0), (2, 1), (0, 2), (2, 2)]
    cell_size = 56
    offset = 36
    for col, row in pattern_cells:
        x1 = offset + col * cell_size
        y1 = offset + row * cell_size
        cv.rectangle(flat_tag, (x1 + 4, y1 + 4), (x1 + cell_size - 4, y1 + cell_size - 4), (20, 20, 20), -1)
    cv.putText(flat_tag, "AR", (86, 145), cv.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 210), 4, cv.LINE_AA)

    # rzutujemy plaski tag w krzywy trapez na prawej polowie sceny (symulacja patrzenia kamera pod katem)
    src_pts = np.array([[0, 0], [239, 0], [239, 239], [0, 239]], dtype=np.float32)
    tilted_pts = np.array([[560, 110], [835, 155], [790, 445], [515, 385]], dtype=np.float32)
    tilt_matrix = cv.getPerspectiveTransform(src_pts, tilted_pts)
    warped_onto_scene = cv.warpPerspective(flat_tag, tilt_matrix, (scene.shape[1], scene.shape[0]))

    # wklejamy tylko obszar trapezu w scene (z uzyciem maski)
    tag_mask = np.zeros((scene.shape[0], scene.shape[1]), dtype=np.uint8)
    cv.fillConvexPoly(tag_mask, tilted_pts.astype(np.int32), 255)
    scene[tag_mask == 255] = warped_onto_scene[tag_mask == 255]

    return scene


if __name__ == "__main__":
    # uruchomienie bezposrednie:
    #   python detector_ar.py                  -> test na wbudowanej scenie syntetycznej
    #   python detector_ar.py moje_foto.jpg    -> test na Twoim wlasnym zdjeciu
    if len(sys.argv) > 1:
        test_source: str | np.ndarray = sys.argv[1]
        print(f"[TEST] Wczytuje obraz z pliku: {test_source}")
    else:
        test_source = createSyntheticArTestScene()
        print("[TEST] Wygenerowano syntetyczna scene testowa (schemat profesora 3-4 + przechylony tag AR).")

    # Test Kroku 1: wykrywanie kwadratow i zagniezdzen
    step1_result = detectArSquaresStep1(test_source)
    showImageResult("AR Krok 1 - Kwadraty i hierarchia (nacisnij dowolny klawisz)", step1_result)

    # Test Kroku 2 (tryb domyslny INTER_LINEAR vs LANCZOS4 + WARP_FILL_OUTLIERS)
    step2_default = extractArTagsStep2(test_source, tag_size=200, use_lanczos_and_fill=False)
    showImageResult("AR Krok 2 - Domyslny INTER_LINEAR (nacisnij dowolny klawisz)", step2_default)

    step2_lanczos = extractArTagsStep2(test_source, tag_size=200, use_lanczos_and_fill=True)
    showImageResult("AR Krok 2 - INTER_LANCZOS4 | WARP_FILL_OUTLIERS (nacisnij dowolny klawisz)", step2_lanczos)

    # Wypisanie drzewa relacji w konsoli jako dowod rozpoznania kwadratu w kwadracie
    _, warped_items = warpAllDetectedTags(test_source, tag_size=200, use_lanczos_and_fill=True)
    print(f"Wykryto lacznie {len(warped_items)} kwadratow:")
    for item in warped_items:
        relation = f"WEWNATRZ kwadratu #{item['parent_square_id']}" if item["parent_square_id"] is not None else "zewnetrzny (root)"
        print(f"  Kwadrat #{item['square_id']}: pole={item['area']:.0f} px^2 | status: {relation}")

main
import time
from pathlib import Path

import cv2 as cv

from camera_stream import CameraGrabber
from detector_ar import detectArSquaresStep1, extractArTagsStep2
from detector_yolo import detectRedBallYolo
from detectors_classical import (
    convertToGrayscale,
    detectCirclesHough,
    detectRedBallBlob,
    detectRedBallNaive,
    detectRidgesAndHough,
    detectRidgesOnly,
)
from vision_utils import drawHudOverlay, showImageResult


def runCamera(window_title: str = "Real-Time Computer Vision Sandbox", start_callback_index: int = 0) -> None:
    # uruchamiamy osobny watek zbierajacy klatki z kamery (wzorzec Producent-Konsument z Lab 3)
    grabber = CameraGrabber(camera_source=0, buffer_capacity=30, use_buffer=True).start()

    # slownik z parametrami Lab 4 pozwala stroic Hougha i macierz Hessego z klawiatury w locie
    hough_settings = {
        "hough_param_1": 100,
        "hough_param_2": 38,
        "ridge_sigma": 2.0,
    }

    # slownik z parametrami AR Kroku 2 pozwala przelaczac flagi warpPerspective na zywo klawiszem [f]
    ar_settings = {
        "tag_size": 200,
        "use_lanczos_and_fill": True,  # True -> INTER_LANCZOS4 | WARP_FILL_OUTLIERS, False -> domyslny INTER_LINEAR
    }

    # lista wszystkich zaimplementowanych modulow; kazdy callback przyjmuje klatke i zwraca przetworzony obraz
    callbacks = [
        ("AR Krok 1: Kwadraty + Hierarchia (RETR_TREE)", detectArSquaresStep1),
        (
            "AR Krok 2: Prostowanie Taga (warpPerspective)",
            lambda frame: extractArTagsStep2(
                frame,
                tag_size=ar_settings["tag_size"],
                use_lanczos_and_fill=ar_settings["use_lanczos_and_fill"],
            ),
        ),
        ("Lab 5: YOLO11n", detectRedBallYolo),
        (
            "Lab 4A: Hough (Kulka vs Obrecz)",
            lambda frame: detectCirclesHough(
                frame,
                hough_param_1=hough_settings["hough_param_1"],
                hough_param_2=hough_settings["hough_param_2"],
                ridge_sigma=hough_settings["ridge_sigma"],
            ),
        ),
        (
            "Lab 4B: Detekcja Grzbietow (Hessian)",
            lambda frame: detectRidgesOnly(frame, ridge_sigma=hough_settings["ridge_sigma"]),
        ),
        (
            "Lab 4C: Fuzja Grzbiety + Hough",
            lambda frame: detectRidgesAndHough(
                frame,
                hough_param_1=hough_settings["hough_param_1"],
                hough_param_2=hough_settings["hough_param_2"],
                ridge_sigma=hough_settings["ridge_sigma"],
            ),
        ),
        ("Lab 1: Naiwna petla", detectRedBallNaive),
        ("Lab 2: SimpleBlobDetector", detectRedBallBlob),
        ("Lab 3: Skala szarosci", convertToGrayscale),
        ("Brak (surowy obraz)", lambda frame: frame.copy()),
    ]

    # indeks aktualnie aktywnego algorytmu (domyslnie 0 -> AR Krok 1)
    callback_index = start_callback_index % len(callbacks)
    artificial_delay_seconds = 0.0

    # zmienne do obliczania metryk wydajnosci (FPS wyswietlania oraz gubionych klatek)
    displayed_frames = 0
    display_fps = 0.0
    dropped_fps = 0.0
    total_dropped = 0
    metrics_start_time = time.perf_counter()

    print("Sterowanie:")
    print("  [c]   - Zmiana algorytmu (AR 1 -> AR 2 -> Lab 5 -> Lab 4 -> Lab 1 -> Lab 2 -> Lab 3 -> Brak)")
    print("  [f]   - AR Krok 2: przelacz flagi warpPerspective (LANCZOS4+FILL <-> INTER_LINEAR)")
    print("  [b]   - Bufor cykliczny (30 ramek) <-> Bez bufora")
    print("  [w/s] - Prog akumulatora Hougha param2 (+5 / -5)")
    print("  [e/d] - Skala grzbietow Sigma (+0.5 / -0.5)")
    print("  [+/-] - Sztuczne opoznienie (+10 ms / -10 ms)")
    print("  [q]   - Wyjscie")

    while True:
        # pobieramy kolejna klatke z bufora (lub najnowsza klatke w trybie bez bufora)
        frame_item = grabber.getFrame()
        if frame_item is None:
            time.sleep(0.001)
            continue

        frame, capture_timestamp = frame_item

        # uruchamiamy aktualnie wybrany algorytm wizji komputerowej
        callback_name, callback_function = callbacks[callback_index]
        processed_frame = callback_function(frame)

        # opcjonalne sztuczne spowolnienie do testowania zachowania bufora cyklicznego z Lab 3
        if artificial_delay_seconds > 0:
            time.sleep(artificial_delay_seconds)

        # wyliczamy realne opoznienie (latency) od momentu zrobienia zdjecia przez kamere do teraz
        current_time = time.perf_counter()
        latency_ms = (current_time - capture_timestamp) * 1000.0
        frame_height, frame_width = processed_frame.shape[:2]

        # co 0.5 sekundy odswiezamy srednie FPS oraz liczbe zgubionych ramek
        displayed_frames += 1
        elapsed_time = current_time - metrics_start_time
        if elapsed_time >= 0.5:
            display_fps = displayed_frames / elapsed_time
            drops, buffer_fill, buffer_capacity = grabber.getDropStats()
            dropped_fps = drops / elapsed_time
            total_dropped += drops
            displayed_frames = 0
            metrics_start_time = current_time
        else:
            buffer_fill = grabber.ring_buffer.count if grabber.use_buffer else 0
            buffer_capacity = grabber.ring_buffer.capacity

        # budujemy linie tekstu do polprzezroczystego panelu diagnostycznego HUD
        buffer_mode_text = f"Bufor cykliczny ({buffer_fill}/{buffer_capacity})" if grabber.use_buffer else "Bez bufora"
        ar_flag_text = "INTER_LANCZOS4 | WARP_FILL_OUTLIERS" if ar_settings["use_lanczos_and_fill"] else "INTER_LINEAR (domyslny)"

        info_lines = [
            f"Tryb [b]: {buffer_mode_text}",
            f"Callback [c]: {callback_name} | Opoznienie sztuczne [+/-]: {int(artificial_delay_seconds * 1000)} ms",
            f"Rozdzielczosc: {frame_width}x{frame_height} px | Opoznienie (Latency): {latency_ms:.1f} ms",
            f"Kamera FPS: {grabber.capture_fps:.1f} | Wyswietlane FPS: {display_fps:.1f}",
            f"Gubione FPS: {dropped_fps:.1f}/s (Lacznie zgubiono: {total_dropped})",
            f"AR Krok 2 [f]: {ar_flag_text} | Hough [w/s]={hough_settings['hough_param_2']} | Sigma [e/d]={hough_settings['ridge_sigma']:.1f}",
        ]

        # nakladamy panel HUD i wyswietlamy klatke w oknie OpenCV
        drawHudOverlay(processed_frame, info_lines, latency_ms)
        cv.imshow(window_title, processed_frame)

        # obsluga sterowania z klawiatury
        pressed_key = cv.waitKey(1) & 0xFF
        if pressed_key == ord("q"):
            break
        elif pressed_key == ord("b"):
            grabber.use_buffer = not grabber.use_buffer
        elif pressed_key == ord("c"):
            callback_index = (callback_index + 1) % len(callbacks)
        elif pressed_key == ord("f"):
            ar_settings["use_lanczos_and_fill"] = not ar_settings["use_lanczos_and_fill"]
        elif pressed_key in (ord("+"), ord("=")):
            artificial_delay_seconds = min(0.5, artificial_delay_seconds + 0.01)
        elif pressed_key == ord("-"):
            artificial_delay_seconds = max(0.0, artificial_delay_seconds - 0.01)
        elif pressed_key == ord("w"):
            hough_settings["hough_param_2"] = min(120, hough_settings["hough_param_2"] + 5)
        elif pressed_key == ord("s"):
            hough_settings["hough_param_2"] = max(15, hough_settings["hough_param_2"] - 5)
        elif pressed_key == ord("e"):
            hough_settings["ridge_sigma"] = min(6.0, hough_settings["ridge_sigma"] + 0.5)
        elif pressed_key == ord("d"):
            hough_settings["ridge_sigma"] = max(1.0, hough_settings["ridge_sigma"] - 0.5)

    # bezpieczne zatrzymanie watku kamery i zamkniecie okien
    grabber.stop()
    cv.destroyAllWindows()


if __name__ == "__main__":
    # --- Test na pojedynczym pliku (odkomentuj, zeby przetestowac bez kamery) ---
    # test_image_path = Path("test01.jpg")
    # showImageResult("AR Krok 1 - Kwadraty", detectArSquaresStep1(test_image_path))
    # showImageResult("AR Krok 2 - Prostowanie (LANCZOS4)", extractArTagsStep2(test_image_path, use_lanczos_and_fill=True))
    # showImageResult("YOLO11n", detectRedBallYolo(test_image_path))

    runCamera()

