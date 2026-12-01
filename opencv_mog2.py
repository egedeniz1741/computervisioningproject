"""
ÇIKTI 1: OpenCV'nin hazır MOG2 yöntemiyle arka plan çıkarma.

Ne yapar?
    Videodaki her kareyi OpenCV'nin MOG2 arka plan modeline verir,
    hareketli nesnelerin maskesini çıkarır, maskeyi temizler ve
    bulunan nesnelerin etrafına kutu çizer.

Çalıştırma:
    python opencv_mog2.py              -> klasördeki vtest.avi ile
    python opencv_mog2.py video.mp4    -> başka bir video ile
    python opencv_mog2.py 0            -> bilgisayarın kamerası ile
    Çıkmak için ESC'ye basın.
"""
import os
import sys

import cv2

# 1) Video kaynağını seç --------------------------------------------------------
KLASOR = os.path.dirname(os.path.abspath(__file__))
kaynak = sys.argv[1] if len(sys.argv) > 1 else os.path.join(KLASOR, "vtest.avi")
if kaynak.isdigit():          # "0" yazıldıysa webcam
    kaynak = int(kaynak)

cap = cv2.VideoCapture(kaynak)
if not cap.isOpened():
    sys.exit(f"Video açılamadı: {kaynak}")

# 2) MOG2 arka plan modelini oluştur -------------------------------------------
#    history=500      : model son ~500 kareyi "hatırlar" (öğrenme hızı ≈ 1/500)
#    varThreshold=16  : bir piksel, ortalamadan yaklaşık 4 standart sapmadan
#                       uzaksa arka plana "uymuyor" sayılır
#    detectShadows    : gölgeleri ayrıca 127 (gri) değeriyle işaretler
mog2 = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=16, detectShadows=True)

# Morfolojik işlemler için küçük, yuvarlak bir çekirdek (3x3 elips)
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

while True:
    # 3) Sıradaki kareyi oku ---------------------------------------------------
    ok, frame = cap.read()
    if not ok:                # video bitti
        break

    # 4) Maskeyi çıkar -----------------------------------------------------------
    #    apply() tek satırda iki iş yapar: modeli bu kareyle günceller ve
    #    maskeyi döndürür. Maskedeki değerler:
    #       255 = ön plan (hareketli nesne), 127 = gölge, 0 = arka plan
    ham_maske = mog2.apply(frame)

    # 5) Maskeyi temizle ---------------------------------------------------------
    #    a) Eşikleme: 200'ün altındaki her şey 0 olur -> gölgeler (127) atılır
    _, maske = cv2.threshold(ham_maske, 200, 255, cv2.THRESH_BINARY)
    #    b) Açma (önce aşındır, sonra genişlet): tek tük beyaz gürültü noktalarını siler
    maske = cv2.morphologyEx(maske, cv2.MORPH_OPEN, kernel)
    #    c) Kapama (önce genişlet, sonra aşındır): nesnenin içindeki küçük delikleri doldurur
    maske = cv2.morphologyEx(maske, cv2.MORPH_CLOSE, kernel)

    # 6) Nesneleri bul ve kutu çiz -----------------------------------------------
    #    Her beyaz bölgenin dış sınırını (konturunu) bul
    konturlar, _ = cv2.findContours(maske, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    sonuc = frame.copy()
    for c in konturlar:
        if cv2.contourArea(c) < 400:      # çok küçük bölgeler gürültüdür, atla
            continue
        x, y, w, h = cv2.boundingRect(c)  # bölgeyi saran dikdörtgen
        cv2.rectangle(sonuc, (x, y), (x + w, y + h), (0, 255, 0), 2)

    # 7) Göster ------------------------------------------------------------------
    cv2.imshow("Sonuc (kutular)", sonuc)
    cv2.imshow("Ham maske (gri = golge)", ham_maske)
    cv2.imshow("Temiz maske", maske)
    cv2.imshow("Modelin ogrendigi arka plan", mog2.getBackgroundImage())

    if cv2.waitKey(30) & 0xFF == 27:      # ESC ile çık
        break

cap.release()
cv2.destroyAllWindows()
