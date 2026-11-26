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