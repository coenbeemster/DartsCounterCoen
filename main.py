import json
import math
import os
import sys
import time

import cv2
import numpy as np
from PyQt6.QtCore import QEvent, Qt, QTimer, QUrl, pyqtSignal
from PyQt6.QtGui import QImage, QKeyEvent, QPixmap
from PyQt6.QtWebEngineCore import QWebEnginePage, QWebEngineProfile
from PyQt6.QtWebEngineWidgets import QWebEngineView
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

# ================= CONSTANTEN =================
DARTCOUNTER_URL = "https://app.dartcounter.net/"
KALIBRATIE_BESTAND = "kalibratie.json"
PROFIEL_MAP = "dartcounter_profiel"

BORD_GROOTTE = 600
R_BORD = 250
CX, CY = BORD_GROOTTE // 2, BORD_GROOTTE // 2

BEWEGING_PIXELS = 450
STABILISEER_TIJD = 0.8
MIN_PIJL_OPP = 120
MAX_PIJL_OPP = 25000
LEEG_BORD_MAX_PX = 300

SECTORS = [20, 1, 18, 4, 13, 6, 10, 15, 2, 17, 3, 19, 7, 16, 8, 11, 14, 9, 12, 5]
KALIBRATIE_HOEKEN = [-81, 9, 99, 189]
KALIBRATIE_LABELS = [
    "1/4: Klik buitenste dubbeldraad tussen 20 en 1 (boven-rechts)",
    "2/4: Klik buitenste dubbeldraad tussen 6 en 10 (rechts-onder)",
    "3/4: Klik buitenste dubbeldraad tussen 3 en 19 (onder-links)",
    "4/4: Klik buitenste dubbeldraad tussen 11 en 14 (links-boven)",
]

CIJFER_TOETSEN = {
    "0": Qt.Key.Key_0,
    "1": Qt.Key.Key_1,
    "2": Qt.Key.Key_2,
    "3": Qt.Key.Key_3,
    "4": Qt.Key.Key_4,
    "5": Qt.Key.Key_5,
    "6": Qt.Key.Key_6,
    "7": Qt.Key.Key_7,
    "8": Qt.Key.Key_8,
    "9": Qt.Key.Key_9,
}


# ================= DARTBORD WISKUNDE =================
def bereken_doelpunten():
    punten = []
    for hoek in KALIBRATIE_HOEKEN:
        rad = math.radians(hoek)
        punten.append([CX + R_BORD * math.cos(rad), CY + R_BORD * math.sin(rad)])
    return np.array(punten, dtype=np.float32)


def bereken_score(x, y):
    dx = x - CX
    dy = y - CY
    afstand_mm = math.hypot(dx, dy) * (170.0 / R_BORD)

    if afstand_mm <= 6.35:
        return "BULL", 50
    if afstand_mm <= 15.9:
        return "25", 25
    if afstand_mm > 170.0:
        return "MISS", 0

    hoek = math.degrees(math.atan2(dy, dx))
    sector_idx = int(((hoek + 99) % 360) // 18)
    basis = SECTORS[sector_idx]

    if 99.0 <= afstand_mm <= 107.0:
        return f"T{basis}", basis * 3
    if 162.0 <= afstand_mm <= 170.0:
        return f"D{basis}", basis * 2
    return str(basis), basis


def teken_bord_overlay(img):
    for r_mm in [6.35, 15.9, 99.0, 107.0, 162.0, 170.0]:
        r_px = int(r_mm * (R_BORD / 170.0))
        cv2.circle(img, (CX, CY), r_px, (0, 255, 255), 1)

    r_binnen = int(15.9 * (R_BORD / 170.0))
    for i in range(20):
        rad = math.radians(-99 + i * 18)
        x1 = int(CX + r_binnen * math.cos(rad))
        y1 = int(CY + r_binnen * math.sin(rad))
        x2 = int(CX + R_BORD * math.cos(rad))
        y2 = int(CY + R_BORD * math.sin(rad))
        cv2.line(img, (x1, y1), (x2, y2), (0, 255, 255), 1)


def vind_pijlpunt(ref_grijs, huidig_grijs, bord_masker, drempel, positie, y_offset):
    diff = cv2.absdiff(ref_grijs, huidig_grijs)
    diff = cv2.bitwise_and(diff, diff, mask=bord_masker)
    _, thresh = cv2.threshold(diff, drempel, 255, cv2.THRESH_BINARY)

    kernel = np.ones((3, 3), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)

    contouren, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contouren:
        return None

    grootste = max(contouren, key=cv2.contourArea)
    opp = cv2.contourArea(grootste)
    if not (MIN_PIJL_OPP <= opp <= MAX_PIJL_OPP):
        return None

    pts = grootste.reshape(-1, 2)
    if positie == "boven":
        min_y = np.min(pts[:, 1])
        rand = pts[pts[:, 1] <= min_y + 5]
        px, py = int(np.mean(rand[:, 0])), int(np.mean(rand[:, 1]))
    elif positie == "onder":
        max_y = np.max(pts[:, 1])
        rand = pts[pts[:, 1] >= max_y - 5]
        px, py = int(np.mean(rand[:, 0])), int(np.mean(rand[:, 1]))
    elif positie == "links":
        min_x = np.min(pts[:, 0])
        rand = pts[pts[:, 0] <= min_x + 5]
        px, py = int(np.mean(rand[:, 0])), int(np.mean(rand[:, 1]))
    elif positie == "rechts":
        max_x = np.max(pts[:, 0])
        rand = pts[pts[:, 0] >= max_x - 5]
        px, py = int(np.mean(rand[:, 0])), int(np.mean(rand[:, 1]))
    else:
        M = cv2.moments(grootste)
        if M["m00"] == 0:
            return None
        px, py = int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])

    return px, py + y_offset


# ================= KLIKBAAR VIDEOVENSTER =================
class KlikbaarVideoLabel(QLabel):
    frame_geklikt = pyqtSignal(int, int)

    def __init__(self):
        super().__init__(
            "Geen camera verbonden.\nKies een bron en klik op 'Verbinden'."
        )
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(460, 460)
        self.setStyleSheet(
            "background-color: #161616; color: #bbbbbb; border: 1px solid #333;"
        )
        self._frame_w = 0
        self._frame_h = 0
        self._pix_w = 0
        self._pix_h = 0

    def toon_frame(self, bgr_frame):
        self._frame_h, self._frame_w = bgr_frame.shape[:2]
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        qimg = QImage(
            rgb.data,
            self._frame_w,
            self._frame_h,
            3 * self._frame_w,
            QImage.Format.Format_RGB888,
        ).copy()
        pix = QPixmap.fromImage(qimg).scaled(
            self.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self._pix_w = pix.width()
        self._pix_h = pix.height()
        self.setPixmap(pix)

    def mousePressEvent(self, event):
        if (
            event.button() == Qt.MouseButton.LeftButton
            and self._pix_w > 0
            and self._pix_h > 0
        ):
            offset_x = (self.width() - self._pix_w) / 2.0
            offset_y = (self.height() - self._pix_h) / 2.0
            mx = event.position().x()
            my = event.position().y()

            if (
                offset_x <= mx <= offset_x + self._pix_w
                and offset_y <= my <= offset_y + self._pix_h
            ):
                orig_x = int((mx - offset_x) * (self._frame_w / self._pix_w))
                orig_y = int((my - offset_y) * (self._frame_h / self._pix_h))
                self.frame_geklikt.emit(orig_x, orig_y)
        super().mousePressEvent(event)


# ================= HOOFDVENSTER =================
class DartCounterApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("DIY Auto-DartTeller + DartCounter")
        self.resize(1400, 860)

        # Camera- en detectiestatus
        self.cap = None
        self.H = None
        self.kalibreer_modus = False
        self.kalibreer_punten = []

        self.bord_masker = np.zeros((BORD_GROOTTE, BORD_GROOTTE), dtype=np.uint8)
        cv2.circle(self.bord_masker, (CX, CY), R_BORD + 20, 255, -1)

        self.leeg_bord_grijs = None
        self.referentie_grijs = None
        self.vorige_grijs = None

        self.beurt_scores = []  # [(label, waarde), ...]
        self.beurt_xy = []  # [(x, y), ...]
        self.in_beweging = False
        self.laatste_beweging = 0.0
        self.wacht_op_uithalen = False

        self._bouw_ui()
        self._laad_opgeslagen_kalibratie()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._verwerk_frame)

    def _bouw_ui(self):
        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.setCentralWidget(splitter)

        # -------- LINKERPANEEL: CAMERA, KALIBRATIE & SCORES --------
        links = QWidget()
        links.setMinimumWidth(500)
        links_layout = QVBoxLayout(links)
        links_layout.setSpacing(8)

        # 1. Camera-instellingen
        cam_groep = QGroupBox("1. Camera verbinden (iPhone / Webcam)")
        cam_layout = QHBoxLayout(cam_groep)

        self.bron_combo = QComboBox()
        self.bron_combo.setEditable(True)
        self.bron_combo.addItems(["1", "0", "2", "http://192.168.1.50:4747/video"])
        self.bron_combo.setToolTip(
            "Kies 0/1/2 voor USB (Camo/Iriun) of typ een DroidCam IP-URL"
        )

        self.positie_combo = QComboBox()
        self.positie_combo.addItems(["boven", "onder", "links", "rechts", "midden"])
        self.positie_combo.setToolTip("Waar hangt je camera ten opzichte van het bord?")

        self.btn_verbind = QPushButton("Verbinden")
        self.btn_verbind.clicked.connect(self.toggle_camera)

        cam_layout.addWidget(QLabel("Bron:"))
        cam_layout.addWidget(self.bron_combo, stretch=2)
        cam_layout.addWidget(QLabel("Positie:"))
        cam_layout.addWidget(self.positie_combo)
        cam_layout.addWidget(self.btn_verbind)
        links_layout.addWidget(cam_groep)

        # 2. Live videobeeld
        self.video_label = KlikbaarVideoLabel()
        self.video_label.frame_geklikt.connect(self._verwerk_kalibratie_klik)
        links_layout.addWidget(self.video_label, stretch=1)

        # Statusbalk onder video
        self.status_label = QLabel("Status: Niet verbonden")
        self.status_label.setStyleSheet(
            "font-weight: bold; padding: 4px; background: #222; color: #ffeb3b;"
        )
        links_layout.addWidget(self.status_label)

        # 3. Kalibratie & afstelling
        kal_groep = QGroupBox("2. Kalibratie & fijnafstelling")
        kal_v = QVBoxLayout(kal_groep)

        kal_knoppen = QHBoxLayout()
        self.btn_kalibreer = QPushButton("Kalibreer (4 punten)")
        self.btn_kalibreer.clicked.connect(self.toggle_kalibratie)

        self.btn_reset_bord = QPushButton("Leeg bord / Reset beurt")
        self.btn_reset_bord.clicked.connect(self.reset_beurt)

        kal_knoppen.addWidget(self.btn_kalibreer)
        kal_knoppen.addWidget(self.btn_reset_bord)
        kal_v.addLayout(kal_knoppen)

        fijn_row = QHBoxLayout()
        self.spin_drempel = QSpinBox()
        self.spin_drempel.setRange(10, 80)
        self.spin_drempel.setValue(28)
        self.spin_drempel.setToolTip("Hoger = minder gevoelig voor schaduw/ruis")

        self.spin_y_offset = QSpinBox()
        self.spin_y_offset.setRange(-30, 30)
        self.spin_y_offset.setValue(0)
        self.spin_y_offset.setToolTip(
            "Verschuif de herkende pijlpunt omhoog (-) of omlaag (+) in pixels"
        )

        fijn_row.addWidget(QLabel("Drempel:"))
        fijn_row.addWidget(self.spin_drempel)
        fijn_row.addWidget(QLabel("Y-correctie (px):"))
        fijn_row.addWidget(self.spin_y_offset)
        kal_v.addLayout(fijn_row)
        links_layout.addWidget(kal_groep)

        # 4. Score & DartCounter-koppeling
        score_groep = QGroupBox("3. Huidige beurt & versturen naar DartCounter")
        score_v = QVBoxLayout(score_groep)

        self.score_label = QLabel("Pijlen:  -   |   -   |   -      Totaal: 0")
        self.score_label.setStyleSheet(
            "font-size: 16px; font-weight: bold; padding: 4px;"
        )
        score_v.addWidget(self.score_label)

        actie_row = QHBoxLayout()
        self.chk_auto = QCheckBox("Auto-verstuur na 3 pijlen")
        self.chk_auto.setChecked(False)

        self.btn_undo = QPushButton("Undo pijl")
        self.btn_undo.clicked.connect(self.undo_pijl)

        self.btn_verstuur = QPushButton("Verstuur nu")
        self.btn_verstuur.clicked.connect(self.verstuur_huidige_beurt)

        actie_row.addWidget(self.chk_auto)
        actie_row.addWidget(self.btn_undo)
        actie_row.addWidget(self.btn_verstuur)
        score_v.addLayout(actie_row)
        links_layout.addWidget(score_groep)

        # -------- RECHTERPANEEL: INGEBOUWDE DARTCOUNTER BROWSER --------
        rechts = QWidget()
        rechts_layout = QVBoxLayout(rechts)
        rechts_layout.setContentsMargins(0, 0, 0, 0)
        rechts_layout.setSpacing(4)

        nav_bar = QHBoxLayout()
        btn_terug = QPushButton("← Terug")
        btn_herlaad = QPushButton("↻ Herladen")
        btn_home = QPushButton("DartCounter Home")
        info_lbl = QLabel(
            "Log eenmalig in (bij voorkeur met e-mail & wachtwoord) — je sessie blijft bewaard."
        )
        info_lbl.setStyleSheet("color: #666; font-size: 11px;")

        nav_bar.addWidget(btn_terug)
        nav_bar.addWidget(btn_herlaad)
        nav_bar.addWidget(btn_home)
        nav_bar.addWidget(info_lbl, stretch=1)
        rechts_layout.addLayout(nav_bar)

        # Persistente browser-sessie zodat je ingelogd blijft in DartCounter
        profiel_pad = os.path.abspath(PROFIEL_MAP)
        os.makedirs(profiel_pad, exist_ok=True)
        self.web_profiel = QWebEngineProfile("DartCounterProfiel", self)
        self.web_profiel.setPersistentStoragePath(profiel_pad)
        self.web_profiel.setCachePath(os.path.join(profiel_pad, "cache"))
        self.web_profiel.setPersistentCookiesPolicy(
            QWebEngineProfile.PersistentCookiesPolicy.ForcePersistentCookies
        )

        self.web_view = QWebEngineView()
        self.web_pagina = QWebEnginePage(self.web_profiel, self.web_view)
        self.web_view.setPage(self.web_pagina)
        self.web_view.setUrl(QUrl(DARTCOUNTER_URL))

        btn_terug.clicked.connect(self.web_view.back)
        btn_herlaad.clicked.connect(self.web_view.reload)
        btn_home.clicked.connect(lambda: self.web_view.setUrl(QUrl(DARTCOUNTER_URL)))

        rechts_layout.addWidget(self.web_view, stretch=1)

        splitter.addWidget(links)
        splitter.addWidget(rechts)
        splitter.setSizes([520, 880])

    # ================= CAMERA BEHEER =================
    def toggle_camera(self):
        if self.cap is not None:
            self.verbreek_camera()
            return

        bron_tekst = self.bron_combo.currentText().strip()
        bron = int(bron_tekst) if bron_tekst.isdigit() else bron_tekst

        self.cap = cv2.VideoCapture(bron)
        if not self.cap.isOpened():
            self.cap = None
            QMessageBox.warning(
                self,
                "Camera niet gevonden",
                f"Kan '{bron_tekst}' niet openen.\n"
                "Tip: Controleer of Camo/Iriun/DroidCam actief is en probeer bron 0, 1 of 2.",
            )
            return

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

        self.btn_verbind.setText("Verbreek")
        self.leeg_bord_grijs = None
        self.referentie_grijs = None
        self.vorige_grijs = None
        self.beurt_scores.clear()
        self.beurt_xy.clear()
        self.wacht_op_uithalen = False
        self._update_score_label()

        if self.H is None:
            self.start_kalibratie()
        else:
            self.status_label.setText(
                "Status: Verbonden (opgeslagen kalibratie geladen)"
            )

        self.timer.start(33)  # ~30 FPS

    def verbreek_camera(self):
        self.timer.stop()
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.kalibreer_modus = False
        self.btn_verbind.setText("Verbinden")
        self.btn_kalibreer.setText("Kalibreer (4 punten)")
        self.status_label.setText("Status: Niet verbonden")
        self.video_label.setPixmap(QPixmap())
        self.video_label.setText("Camera verbroken.")

    # ================= KALIBRATIE =================
    def _laad_opgeslagen_kalibratie(self):
        if os.path.exists(KALIBRATIE_BESTAND):
            try:
                with open(KALIBRATIE_BESTAND, "r") as f:
                    pts = np.array(json.load(f), dtype=np.float32)
                if pts.shape == (4, 2):
                    self.H, _ = cv2.findHomography(pts, bereken_doelpunten())
            except Exception:
                self.H = None

    def toggle_kalibratie(self):
        if self.cap is None:
            QMessageBox.information(
                self, "Geen camera", "Verbind eerst een camera voordat je kalibreert."
            )
            return
        if self.kalibreer_modus:
            self.kalibreer_modus = False
            self.kalibreer_punten.clear()
            self.btn_kalibreer.setText("Kalibreer (4 punten)")
            self.status_label.setText("Status: Kalibratie geannuleerd")
        else:
            self.start_kalibratie()

    def start_kalibratie(self):
        self.kalibreer_modus = True
        self.kalibreer_punten.clear()
        self.btn_kalibreer.setText("Annuleer kalibratie")
        self.status_label.setText(KALIBRATIE_LABELS[0])

    def _verwerk_kalibratie_klik(self, x, y):
        if not self.kalibreer_modus:
            return
        self.kalibreer_punten.append([x, y])
        n = len(self.kalibreer_punten)
        if n < 4:
            self.status_label.setText(KALIBRATIE_LABELS[n])
        else:
            bron_pts = np.array(self.kalibreer_punten, dtype=np.float32)
            self.H, _ = cv2.findHomography(bron_pts, bereken_doelpunten())
            with open(KALIBRATIE_BESTAND, "w") as f:
                json.dump(self.kalibreer_punten, f)

            self.kalibreer_modus = False
            self.btn_kalibreer.setText("Kalibreer (4 punten)")
            self.leeg_bord_grijs = None
            self.referentie_grijs = None
            self.vorige_grijs = None
            self.beurt_scores.clear()
            self.beurt_xy.clear()
            self.wacht_op_uithalen = False
            self._update_score_label()
            self.status_label.setText(
                "Status: Gekalibreerd en opgeslagen! Klaar om te gooien."
            )

    # ================= LIVE DETECTIE =================
    def _verwerk_frame(self):
        if self.cap is None:
            return
        ok, frame = self.cap.read()
        if not ok:
            return

        # Kalibratiemodus: toon ruw beeld met aangeklikte punten
        if self.kalibreer_modus or self.H is None:
            weergave = frame.copy()
            for idx, (px, py) in enumerate(self.kalibreer_punten):
                cv2.circle(weergave, (px, py), 8, (0, 255, 0), -1)
                cv2.putText(
                    weergave,
                    str(idx + 1),
                    (px + 10, py - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 255, 0),
                    2,
                )
            self.video_label.toon_frame(weergave)
            return

        # Gekalibreerde weergave + detectie
        recht = cv2.warpPerspective(frame, self.H, (BORD_GROOTTE, BORD_GROOTTE))
        grijs = cv2.GaussianBlur(cv2.cvtColor(recht, cv2.COLOR_BGR2GRAY), (5, 5), 0)

        if self.leeg_bord_grijs is None:
            self.leeg_bord_grijs = grijs.copy()
            self.referentie_grijs = grijs.copy()
            self.vorige_grijs = grijs.copy()

        # 1. Bewegingsdetectie
        stap_diff = cv2.bitwise_and(
            cv2.absdiff(self.vorige_grijs, grijs), self.bord_masker
        )
        beweging_px = cv2.countNonZero((stap_diff > 20).astype(np.uint8))
        self.vorige_grijs = grijs.copy()

        nu = time.time()
        if beweging_px > BEWEGING_PIXELS:
            self.in_beweging = True
            self.laatste_beweging = nu
            self.status_label.setText("Status: Beweging gedetecteerd...")
        elif self.in_beweging and (nu - self.laatste_beweging) >= STABILISEER_TIJD:
            self.in_beweging = False
            drempel = self.spin_drempel.value()

            # Check of alle pijlen uit het bord zijn gehaald
            diff_leeg = cv2.bitwise_and(
                cv2.absdiff(self.leeg_bord_grijs, grijs), self.bord_masker
            )
            verschil_leeg = cv2.countNonZero((diff_leeg > drempel).astype(np.uint8))

            if len(self.beurt_scores) > 0 and verschil_leeg < LEEG_BORD_MAX_PX:
                self.beurt_scores.clear()
                self.beurt_xy.clear()
                self.wacht_op_uithalen = False
                self.leeg_bord_grijs = grijs.copy()
                self.referentie_grijs = grijs.copy()
                self._update_score_label()
                self.status_label.setText("Status: Bord leeg — nieuwe beurt gestart")
            elif not self.wacht_op_uithalen and len(self.beurt_scores) < 3:
                punt = vind_pijlpunt(
                    self.referentie_grijs,
                    grijs,
                    self.bord_masker,
                    drempel,
                    self.positie_combo.currentText(),
                    self.spin_y_offset.value(),
                )
                if punt is not None:
                    tx, ty = punt
                    label, waarde = bereken_score(tx, ty)
                    self.beurt_scores.append((label, waarde))
                    self.beurt_xy.append((tx, ty))
                    self.referentie_grijs = grijs.copy()
                    self._update_score_label()

                    if len(self.beurt_scores) == 3:
                        totaal = sum(p for _, p in self.beurt_scores)
                        self.wacht_op_uithalen = True
                        self.status_label.setText(
                            f"Status: Beurt klaar ({totaal} pt) — haal pijlen eruit"
                        )
                        if self.chk_auto.isChecked():
                            self.stuur_naar_dartcounter(totaal)
                    else:
                        self.status_label.setText(
                            f"Status: Pijl {len(self.beurt_scores)} gedetecteerd ({label})"
                        )
                else:
                    self.status_label.setText(
                        "Status: Klaar (geen nieuwe pijl gevonden)"
                    )

        # 2. Teken overlay en pijlen
        teken_bord_overlay(recht)
        for idx, ((tx, ty), (label, _)) in enumerate(
            zip(self.beurt_xy, self.beurt_scores)
        ):
            cv2.circle(recht, (tx, ty), 6, (0, 255, 0), -1)
            cv2.putText(
                recht,
                f"{idx + 1}:{label}",
                (tx + 8, ty - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

        self.video_label.toon_frame(recht)

    # ================= BEURT & DARTCOUNTER ACTIES =================
    def _update_score_label(self):
        labels = [l for l, _ in self.beurt_scores]
        while len(labels) < 3:
            labels.append("-")
        totaal = sum(p for _, p in self.beurt_scores)
        self.score_label.setText(
            f"Pijlen:  {labels[0]}   |   {labels[1]}   |   {labels[2]}      Totaal: {totaal}"
        )

    def reset_beurt(self):
        self.beurt_scores.clear()
        self.beurt_xy.clear()
        self.wacht_op_uithalen = False
        self.leeg_bord_grijs = None
        self.referentie_grijs = None
        self._update_score_label()
        self.status_label.setText("Status: Leeg bord opgeslagen — nieuwe beurt gestart")

    def undo_pijl(self):
        if not self.beurt_scores:
            return
        self.beurt_scores.pop()
        self.beurt_xy.pop()
        self.wacht_op_uithalen = False
        if self.vorige_grijs is not None:
            self.referentie_grijs = self.vorige_grijs.copy()
        self._update_score_label()
        self.status_label.setText("Status: Laatste pijl ongedaan gemaakt")

    def verstuur_huidige_beurt(self):
        if not self.beurt_scores:
            return
        totaal = sum(p for _, p in self.beurt_scores)
        self.stuur_naar_dartcounter(totaal)
        self.wacht_op_uithalen = True

    def stuur_naar_dartcounter(self, totaal: int):
        """Stuurt de score direct als toetsinvoer + Enter naar de ingebouwde DartCounter-browser."""
        self.web_view.setFocus()
        target = self.web_view.focusProxy() or self.web_view
        karakters = list(str(totaal)) + ["ENTER"]

        def stuur_volgende(idx=0):
            if idx >= len(karakters):
                return
            ch = karakters[idx]
            if ch == "ENTER":
                key = Qt.Key.Key_Return
                text = "\r"
            else:
                key = CIJFER_TOETSEN[ch]
                text = ch

            press = QKeyEvent(
                QEvent.Type.KeyPress, key, Qt.KeyboardModifier.NoModifier, text
            )
            release = QKeyEvent(
                QEvent.Type.KeyRelease, key, Qt.KeyboardModifier.NoModifier, text
            )
            QApplication.sendEvent(target, press)
            QApplication.sendEvent(target, release)
            QTimer.singleShot(70, lambda: stuur_volgende(idx + 1))

        QTimer.singleShot(120, lambda: stuur_volgende(0))
        self.status_label.setText(f"Status: Score {totaal} verstuurd naar DartCounter!")

    def closeEvent(self, event):
        self.verbreek_camera()
        super().closeEvent(event)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    venster = DartCounterApp()
    venster.show()
    sys.exit(app.exec())
