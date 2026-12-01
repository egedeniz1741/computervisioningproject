"""
ÇIKTI 2: MOG2 yönteminin kendi implementasyonumuz (Python + NumPy).

Dayandığı makaleler:
    Z. Zivkovic, "Improved adaptive Gaussian mixture model for background
    subtraction", ICPR 2004.
    Z. Zivkovic, F. van der Heijden, "Efficient adaptive density estimation
    per image pixel for the task of background subtraction", PRL 2006.

Fikir:
    Her pikselin zaman içinde aldığı renkler, en fazla K tane Gauss dağılımıyla
    modellenir. Her Gauss'un üç değeri vardır:
        w   (ağırlık)  : bu renk ne sıklıkla görülüyor?
        mu  (ortalama) : tipik renk (B, G, R)
        var (varyans)  : renk ne kadar dalgalanıyor?
    Sık görülen Gauss'lar arka plandır. Yeni gelen renk bunlardan birine
    yeterince yakınsa piksel arka plan, değilse ön plandır.

Hız için piksel piksel döngü KULLANMIYORUZ. Bütün pikseller NumPy dizileriyle
aynı anda işleniyor. Dizilerin boyutları:
    w   : (H, W, K)       her piksel için K ağırlık
    mu  : (H, W, K, C)    her piksel için K ortalama renk (C = 3 kanal)
    var : (H, W, K)       her piksel için K varyans

Parametreler, karşılaştırma adil olsun diye OpenCV'nin varsayılanlarıyla aynı.

Kullanım (OpenCV'deki gibi):
    model = MyMOG2()
    maske = model.apply(kare)     # 0 arka plan, 127 gölge, 255 ön plan
"""
import numpy as np


class MyMOG2:
    def __init__(self, history=500, var_threshold=16.0, detect_shadows=True,
                 n_mixtures=5, background_ratio=0.9, var_threshold_gen=9.0,
                 var_init=15.0, var_min=4.0, var_max=75.0, ct=0.05, tau=0.5):
        self.history = history          # modelin hafızası; öğrenme hızı ≈ 1/history
        self.Tb = var_threshold         # arka plan kararı eşiği (16 -> ~4 sigma)
        self.Tg = var_threshold_gen     # bir Gauss'a "uyma" eşiği (9 -> 3 sigma)
        self.K = n_mixtures             # piksel başına en fazla Gauss sayısı
        self.TB = background_ratio      # ağırlık toplamı bu orana kadar olanlar arka plan
        self.var_init = var_init        # yeni açılan Gauss'un başlangıç varyansı
        self.var_min, self.var_max = var_min, var_max   # varyans sınırları
        self.ct = ct                    # budama terimi: kullanılmayan Gauss zamanla silinir
        self.tau = tau                  # gölge eşiği: parlaklık en az %50 kalmalı
        self.detect_shadows = detect_shadows
        self.nframes = 0
        self.w = None                   # ilk karede oluşturulacak

    def _init(self, shape):
        """İlk karede, kare boyutuna göre boş model dizilerini oluşturur."""
        H, W, C = shape
        self.w = np.zeros((H, W, self.K), np.float32)
        self.mu = np.zeros((H, W, self.K, C), np.float32)
        self.var = np.full((H, W, self.K), self.var_init, np.float32)

    def apply(self, frame, learning_rate=-1):
        """Modeli yeni kareyle günceller ve maskeyi döndürür."""
        x = frame.astype(np.float32)
        if x.ndim == 2:                 # gri tonlamalı kare gelirse tek kanala çevir
            x = x[..., None]
        if self.w is None:
            self._init(x.shape)
        self.nframes += 1

        # Öğrenme hızı (alpha). -1 verilirse OpenCV gibi otomatik:
        # ilk karelerde büyük (hızlı öğrenme), sonra 1/history'ye iner.
        if learning_rate >= 0 and self.nframes > 1:
            a = learning_rate
        else:
            a = 1.0 / min(2 * self.nframes, self.history)

        K = self.K
        valid = self.w > 0                                  # hangi Gauss'lar dolu?
        diff = x[:, :, None, :] - self.mu                   # yeni renk - her Gauss'un ortalaması
        d2 = np.sum(diff * diff, axis=-1)                   # uzaklığın karesi (H, W, K)

        # ADIM 1 - Unutma: bütün ağırlıklar biraz azalır.
        # (-a*ct terimi, uzun süre uymayan Gauss'un sıfıra inip silinmesini sağlar)
        w = (1 - a) * self.w - a * self.ct
        w[~valid] = 0

        # ADIM 2 - Eşleşme: ağırlık sırasına göre, yeni renge 3 sigma içinde
        # olan ILK Gauss'u bul.
        fits = valid & (d2 < self.Tg * self.var)
        any_fit = fits.any(-1)                              # pikselde uyan Gauss var mı?
        first = np.argmax(fits, -1)                         # ilk uyan Gauss'un sırası
        idx = np.arange(K)[None, None, :]
        upto = idx <= np.where(any_fit, first, K - 1)[..., None]

        # ADIM 3 - Karar: ağırlıkları toplamı %90'a ulaşana kadarki Gauss'lar
        # arka plandır. Yeni renk bunlardan birine yakınsa piksel arka plan.
        wpos = np.clip(w, 0, None)
        cum_before = np.cumsum(wpos, -1) - wpos             # o Gauss'tan önceki ağırlık toplamı
        bg_hit = valid & upto & (cum_before < self.TB) & (d2 < self.Tb * self.var)
        background = bg_hit.any(-1)

        # ADIM 4 - Güncelleme: sadece uyan Gauss yeni renge doğru kayar.
        m = fits & (idx == first[..., None]) & any_fit[..., None]
        w = w + a * m                                       # uyan Gauss'un ağırlığı artar
        k = np.where(m, a / np.maximum(w, 1e-6), 0)         # bu Gauss'un güncelleme oranı
        self.mu += k[..., None] * diff                      # ortalama yeni renge kayar
        newvar = self.var + k * (d2 - self.var)             # varyans güncellenir
        self.var = np.where(m, np.clip(newvar, self.var_min, self.var_max), self.var)

        # ADIM 5 - Budama: ağırlığı çok küçülen Gauss silinir.
        # Böylece her piksel ihtiyacı kadar Gauss kullanır (MOG2'nin farkı).
        w[w < a * self.ct] = 0

        # ADIM 6 - Uyan Gauss yoksa yeni bir Gauss aç:
        # boş yer varsa oraya, yoksa en zayıf Gauss'un yerine.
        nofit = ~any_fit
        if nofit.any():
            weakest = np.argmin(w, -1)
            slot = np.where((w <= 0).any(-1), np.argmax(w <= 0, -1), weakest)
            sel = nofit[..., None] & (idx == slot[..., None])
            w = np.where(sel, a, w)
            self.mu = np.where(sel[..., None], x[:, :, None, :], self.mu)
            self.var = np.where(sel, self.var_init, self.var)

        # ADIM 7 - Ağırlıkları toplamı 1 olacak şekilde normalize et ve
        # Gauss'ları ağırlığa göre büyükten küçüğe sırala.
        s = w.sum(-1, keepdims=True)
        w = w / np.maximum(s, 1e-6)
        order = np.argsort(-w, -1)
        self.w = np.take_along_axis(w, order, -1)
        self.var = np.take_along_axis(self.var, order, -1)
        self.mu = np.take_along_axis(self.mu, order[..., None], -2)

        mask = np.where(background, 0, 255).astype(np.uint8)

        # ADIM 8 - Gölge kontrolü (sadece ön plan pikselleri için):
        # Renk tonu arka planla aynı yönde ama parlaklık %50-100 arasına
        # düşmüşse bu bir gölgedir -> maskede 127.
        if self.detect_shadows:
            fg = ~background
            cumw = np.cumsum(self.w, -1) - self.w
            bgmodes = (self.w > 0) & (cumw < self.TB)       # arka plan Gauss'ları
            num = np.sum(x[:, :, None, :] * self.mu, -1)
            den = np.sum(self.mu * self.mu, -1) + 1e-6
            ratio = num / den                               # parlaklık oranı
            d2a = np.sum((ratio[..., None] * self.mu - x[:, :, None, :]) ** 2, -1)
            sh = bgmodes & (ratio >= self.tau) & (ratio <= 1) & (d2a < self.Tb * self.var * ratio * ratio)
            mask[fg & sh.any(-1)] = 127
        return mask

    def background_image(self):
        """Modelin öğrendiği arka planı görüntü olarak döndürür."""
        w = self.w[..., None]
        return (np.sum(w * self.mu, -2) / np.maximum(np.sum(w, -2), 1e-6)).clip(0, 255).astype(np.uint8)
