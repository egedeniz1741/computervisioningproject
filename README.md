# Background Subtraction Projesi

Bilgisayarlı Görmenin Temelleri dersi projesi: OpenCV MOG2 ve kendi MOG2 implementasyonumuz.

## Dosyalar

| Dosya | Ne işe yarar? |
|---|---|
| `opencv_mog2.py` | **Çıktı 1.** OpenCV'nin hazır MOG2 yöntemiyle maske çıkarır, temizler, nesnelere kutu çizer. |
| `mymog2.py` | **Çıktı 2.** MOG2 yönteminin Python + NumPy ile yazılmış hali (`MyMOG2` sınıfı). Tek başına çalıştırılmaz, diğer dosyalar içe aktarır. |
| `karsilastir.py` | **Demo.** İki yöntemi aynı videoda yan yana çalıştırır; IoU ve hızı ekrana ve terminale yazar. |
| `vtest.avi` | OpenCV'nin örnek videosu (768×576, 10 FPS, 795 kare). Kaynağı için aşağıdaki nota bakın. |

## Kurulum (bir kere)

Terminalde (VS Code terminali ya da PowerShell):

```
pip install opencv-python numpy
```

## Çalıştırma

Terminalde bu klasöre gelin, sonra:

```
python opencv_mog2.py            # Çıktı 1: OpenCV ile, 4 pencere açılır
python opencv_mog2.py 0          # aynısı, bilgisayar kamerasıyla
python karsilastir.py            # Demo: OpenCV ve bizim yöntem yan yana
```

Tuşlar: **ESC** çıkış, **SPACE** (sadece karsilastir.py) duraklat / devam.

`karsilastir.py` video bitince terminale şunları yazar: işlenen kare sayısı, iki yöntemin FPS'i ve ortalama IoU. Bizim ortamda sonuçlar: OpenCV ~510 FPS, bizimki ~11 FPS, ortalama IoU 0,999. Sizin bilgisayarınızda hızlar farklı çıkabilir.

## Pencerelerde ne görüyoruz?

**opencv_mog2.py**
- *Sonuc (kutular)*: bulunan nesneler yeşil kutu içinde
- *Ham maske*: beyaz = ön plan, gri = gölge, siyah = arka plan
- *Temiz maske*: gölge ve gürültü atılmış hali
- *Modelin ogrendigi arka plan*: MOG2'nin "boş sahne" tahmini

**karsilastir.py**
- Sol üst: orijinal kare · Sağ üst: OpenCV maskesi
- Sol alt: bizim maske · Sağ alt: fark (turuncu = sadece birinde ön plan olan pikseller)

## Kaynak ve telif notu

`vtest.avi`, OpenCV'nin örnek verisidir: [github.com/opencv/opencv](https://github.com/opencv/opencv) (`samples/data/vtest.avi`). Telif hakları sahiplerine aittir; bu depoda yalnızca eğitim amacıyla, ders projesinde kullanılmıştır.
