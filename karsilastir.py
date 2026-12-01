"""
KARŞILAŞTIRMA / DEMO: OpenCV MOG2 ile kendi implementasyonumuzu yan yana çalıştırır.

Ekranda 2x2 pencere:
    sol üst  : orijinal kare (kutularla)
    sağ üst  : OpenCV MOG2 maskesi
    sol alt  : bizim MOG2 maskesi
    sağ alt  : iki maskenin farkı (turuncu = sadece birinde ön plan olan pikseller)

Her karede IoU (iki maskenin örtüşmesi) ve iki yöntemin hızı (FPS) yazılır.
Video bitince ortalamalar terminale yazdırılır.

Çalıştırma:
    python karsilastir.py              -> klasördeki vtest.avi ile
    python karsilastir.py video.mp4    -> başka bir video ile
    ESC: çık   |   SPACE: duraklat / devam
"""
import os
import sys
import time

import cv2
import numpy as np

from mymog2 import MyMOG2

KLASOR = os.path.dirname(os.path.abspath(__file__))
kaynak = sys.argv[1] if len(sys.argv) > 1 else os.path.join(KLASOR, "vtest.avi")
if kaynak.isdigit():
    kaynak = int(kaynak)

# Bizim implementasyon Python'da çalıştığı için kareyi küçültüyoruz (384x288).
# İki yöntem de AYNI küçültülmüş kareyi alıyor, karşılaştırma adil.
BOYUT = (384, 288)

cap = cv2.VideoCapture(kaynak)
if not cap.isOpened():
    sys.exit(f"Video açılamadı: {kaynak}")

opencv_model = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=16, detectShadows=True)
bizim_model = MyMOG2(history=500, var_threshold=16, detect_shadows=True)
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

sure_cv = sure_bizim = 0.0
iou_list = []
kare_no = 0


def iou(a, b):
    """İki maskenin ön plan (255) piksellerinin örtüşmesi: kesişim / birleşim."""
    A, B = a == 255, b == 255
    birlesim = np.logical_or(A, B).sum()
    return 1.0 if birlesim == 0 else np.logical_and(A, B).sum() / birlesim


def etiket(img, yazi):
    cv2.rectangle(img, (0, 0), (img.shape[1], 26), (30, 25, 18), -1)
    cv2.putText(img, yazi, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 240, 235), 1, cv2.LINE_AA)
    return img


while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.resize(frame, BOYUT)
    kare_no += 1

    # İki yöntemi de aynı kare ile çalıştır ve sürelerini ölç
    t = time.perf_counter(); m_cv = opencv_model.apply(frame); sure_cv += time.perf_counter() - t
    t = time.perf_counter(); m_biz = bizim_model.apply(frame); sure_bizim += time.perf_counter() - t

    deger = iou(m_cv, m_biz)
    if kare_no > 50:          # ilk karelerde modeller farklı "ısınıyor", ortalamaya katma
        iou_list.append(deger)

    # Kutular (OpenCV maskesinden, temizleyerek)
    _, temiz = cv2.threshold(m_cv, 200, 255, cv2.THRESH_BINARY)
    temiz = cv2.morphologyEx(temiz, cv2.MORPH_OPEN, kernel)
    sonuc = frame.copy()
    for c in cv2.findContours(temiz, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        if cv2.contourArea(c) > 100:
            x, y, w, h = cv2.boundingRect(c)
            cv2.rectangle(sonuc, (x, y), (x + w, y + h), (0, 255, 0), 2)

    # Fark görüntüsü: ikisinde de ön plan -> açık gri, sadece birinde -> turuncu
    fark = np.zeros_like(frame)
    fark[(m_cv == 255) & (m_biz == 255)] = (200, 200, 200)
    fark[(m_cv == 255) ^ (m_biz == 255)] = (58, 131, 232)

    fps_cv = kare_no / max(sure_cv, 1e-9)
    fps_biz = kare_no / max(sure_bizim, 1e-9)
    ust = np.hstack([etiket(sonuc, f"Orijinal  kare {kare_no}"),
                     etiket(cv2.cvtColor(m_cv, cv2.COLOR_GRAY2BGR), f"OpenCV MOG2  {fps_cv:.0f} FPS")])
    alt = np.hstack([etiket(cv2.cvtColor(m_biz, cv2.COLOR_GRAY2BGR), f"Bizim MOG2 İmplementasyonumuz {fps_biz:.0f} FPS"),
                     etiket(fark, f"Fark  IoU = {deger:.3f}")])
    cv2.imshow("OpenCV vs Bizim MOG2", np.vstack([ust, alt]))

    tus = cv2.waitKey(1) & 0xFF
    if tus == 27:             # ESC
        break
    if tus == 32:             # SPACE: duraklat
        cv2.waitKey(0)

cap.release()
cv2.destroyAllWindows()

print(f"Islenen kare        : {kare_no}")
print(f"OpenCV MOG2 hizi    : {kare_no / max(sure_cv, 1e-9):.1f} FPS")
print(f"Bizim MOG2 hizi     : {kare_no / max(sure_bizim, 1e-9):.1f} FPS")
if iou_list:
    print(f"Ortalama IoU (kare 50 sonrasi): {np.mean(iou_list):.4f}")
