# Kendi Eşleştirme Fonksiyonlarımız (`my_ssd` & `my_ncc`) ve Eğimli Işık Analizi

## 1. Görsel Çıktılar

### `my_ssd` & `my_ncc` vs. OpenCV (`TM_SQDIFF` & `TM_CCOEFF_NORMED`)
![Skor Haritaları](output_images/1_my_fonksiyonlar_vs_opencv.jpg)

### `fikstur_B.png` Üzerinde `my_ssd` ve `my_ncc` Karşılaştırması
![Fikstür B Karşılaştırma](output_images/2_fikstur_B_my_ssd_vs_my_ncc.jpg)

---

## 2. Piksel Farkı ve Çalışma Süresi Karşılaştırması (`fikstur_A.png`)

| Fonksiyon | Çalışma Süresi (ms) | Hız Farkı | Max Ham Fark | Ort. Normalize Fark | En İyi Konum |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`my_ssd` (Manuel)** | `1351.04 ms` | — | — | — | `(66, 396)` |
| **`cv::TM_SQDIFF` (OpenCV)** | `16.33 ms` | **~82.7× daha hızlı** | `1.00e+02` | `9.75e-07` | `(66, 396)` |
| **`my_ncc` (Manuel)** | `3436.57 ms` | — | — | — | `(66, 396)` |
| **`cv::TM_CCOEFF_NORMED` (OpenCV)** | `11.89 ms` | **~289.0× daha hızlı** | `5.65e-05` | `1.96e-06` | `(66, 396)` |

### Karşılaştırma Değerlendirmesi
* **Konum ve Piksel Doğruluğu:** Her iki yöntem çifti de en iyi eşleşmeyi birebir aynı **`(66, 396)`** koordinatında bulmuştur. Normalize edilmiş skor haritaları arasındaki ortalama farklar (`9.75e-07` ve `1.96e-06`) yalnızca 32-bit kayan nokta (`CV_32F`) yuvarlama hassasiyetinden kaynaklanır. (`TM_SQDIFF` ham farkındaki `1.00e+02` değeri, milyonlar mertebesindeki karesel fark toplamlarının `float32` hassasiyet sınırındaki yuvarlama adımıdır.)
* **Çalışma Süresi Farkı:** Manuel fonksiyonlarımız her kayan pencere konumunda yeniden matris dilimleme ve döngü kurarken, OpenCV'nin yerleşik `cv::matchTemplate` fonksiyonu **Hızlı Fourier Dönüşümü (DFT)**, **integral görüntüler (*integral images*)** ve donanım düzeyinde **SIMD vektör komutları** kullandığı için onlarca kat daha hızlı çalışır.

---

## 3. Eğimli Işıkta (`fikstur_B.png`) Dayanıklılık Analizi

`fikstur_B_dogru_cevap.json` referansına göre sahnede **17** adet doğru yönlü parça bulunurken, `0.80` eşiği ve `cv::dnn::NMSBoxes` sonrasında elde edilen sonuçlar şöyledir:

* **`my_ssd` (`1389.60 ms`):** Yalnızca **14** parça tespit edebilmiş, eğimli aydınlatmadan etkilenen **3 sağlam parçayı kaçırmıştır** (*False Negative*).
* **`my_ncc` (`3329.42 ms`):** **18** parça tespit ederek (`17` tam hizalı sağlam parça + `6°` hafif eğik `(0,3)` cebi) yerleşik `cv::TM_CCOEFF_NORMED` ile aynı sonucu vermiştir.

### `my_ncc` Neden Daha Dayanıklıdır?
Eğimli ışık (*uneven illumination*), görüntü üzerindeki piksel değerlerini konuma bağlı olarak **toplamsal parlaklık kayması ($+\beta$)** ve **çarpımsal kontrast değişimi ($\alpha$)** ile değiştirir ($I'(x, y) = \alpha \cdot I(x, y) + \beta$):

1. **Sıfır Ortalama (*Zero-Mean* — Toplamsal Işığa Dayanıklılık):** `my_ncc`, hem şablondan kendi ortalamasını ($T - \bar{T}$) hem de aranan her pencereden o pencerenin yerel ortalamasını ($I - \bar{I}$) çıkarır. Pencereye eklenen eğimli ışık parlaklığı ($+\beta$), pencere ortalamasına da eklendiği için fark alındığında ($\alpha I + \beta - (\alpha \bar{I} + \beta) = \alpha(I - \bar{I})$) **sadeleşir**.
2. **L2 Norm Bölmesi (Kontrast Değişimine Dayanıklılık):** Paydadaki $\sqrt{\sum (T - \bar{T})^2 \sum (I - \bar{I})^2}$ terimi çarpımsal ışık katsayısını ($\alpha$) sadeleştirir ($\frac{\alpha}{\alpha} = 1$). Böylece `my_ncc`, aydınlatma gradyanından bağımsız olarak yalnızca **yapısal dokuyu** ölçer.
3. **`my_ssd` Neden Bozulur?** Doğrudan ham piksel değerlerinin farkının karesini ($\sum (T - [\alpha I + \beta])^2$) topladığı için parlaklık değişimlerini ($\beta$) doğrudan karesel hata olarak cezalandırır; aydınlık veya gölgede kalan sağlam parçaların benzerlik skorunu `0.80` eşiğinin altına düşürür.

---

## 4. Gerçek Terminal Çıktısı

```text
==========================================================================================
1. my_ssd & my_ncc vs OPENCV (TM_SQDIFF & TM_CCOEFF_NORMED) KARSILASTIRMASI
==========================================================================================
Fonksiyon                  | Sure (ms)      | Max Ham Fark     | Ort. Norm Fark   | En Iyi Konum
------------------------------------------------------------------------------------------
my_ssd                     | 1351.04     ms | -                | -                | (66, 396)
cv::TM_SQDIFF              | 16.33       ms | 1.00e+02         | 9.75e-07         | (66, 396)
------------------------------------------------------------------------------------------
my_ncc                     | 3436.57     ms | -                | -                | (66, 396)
cv::TM_CCOEFF_NORMED       | 11.89       ms | 5.65e-05         | 1.96e-06         | (66, 396)
==========================================================================================

==========================================================================================
2. FIKSTUR_B UZERINDE my_ssd VE my_ncc DENEYI (EGIMLI ISIK DAYANIKLILIGI)
==========================================================================================
my_ssd Sure : 1389.60 ms | NMSBoxes Tespit Sayisi (Esik=0.80): 14
my_ncc Sure : 3329.42 ms | NMSBoxes Tespit Sayisi (Esik=0.80): 18
==========================================================================================