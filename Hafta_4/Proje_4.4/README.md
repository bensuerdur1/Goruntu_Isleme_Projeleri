# Sobel ve Prewitt Kenar Bulma Operatörlerinin Karşılaştırmalı Analizi

## 1. Amaç ve Yöntem (Objective & Methodology)
Bu çalışmada gri tonlamalı (Grayscale) `images5.jpg` test görüntüsü üzerinde önce **3 × 3 Gauss yumuşatma** (Gaussian Smoothing, `σ = 1.0`) uygulanmış, ardından hazır kütüphane fonksiyonları kullanılmadan sıfırdan gerçeklenen **3 × 3 Prewitt** ve **Sobel** konvolüsyon çekirdekleri (Convolution Kernels) çalıştırılarak sonuçlar karşılaştırılmıştır.

| Operatör | Dikey Kenar Çekirdeği (Gx) | Yatay Kenar Çekirdeği (Gy) |
| :--- | :--- | :--- |
| **Prewitt** | `[-1, 0, 1]`<br>`[-1, 0, 1]`<br>`[-1, 0, 1]` | `[-1, -1, -1]`<br>`[ 0,  0,  0]`<br>`[ 1,  1,  1]` |
| **Sobel** | `[-1, 0, 1]`<br>`[-2, 0, 2]`<br>`[-1, 0, 1]` | `[-1, -2, -1]`<br>`[ 0,  0,  0]`<br>`[ 1,  2,  1]` |

Birleşik gradyan büyüklüğü her iki yöntemde de **`G = √(Gx² + Gy²)`** formülüyle hesaplanmıştır.

---

## 2. Deneysel Çıktıların Görsel Karşılaştırması

| Operatör | Dikey Kenarlar (Gx) | Yatay Kenarlar (Gy) | Birleşik Gradyan (G) |
| :--- | :---: | :---: | :---: |
| **Prewitt** | ![Prewitt Gx](../Proje_4.1/output_images/hafta4_gorev1_prewitt.jpg) | ![Prewitt Gy](../Proje_4.2/output_images/hafta4_gorev2_prewitt.jpg) | *Görev 4.1 ve 4.2 ayrı eksenlerde hesaplanmıştır* |
| **Sobel** | ![Sobel Gx](../Proje_4.3/output_images/hafta4_gorev3_sobel_x.jpg) | ![Sobel Gy](../Proje_4.3/output_images/hafta4_gorev3_sobel_y.jpg) | ![Sobel Magnitude](../Proje_4.3/output_images/hafta4_gorev3_sobel_magnitude.jpg) |

---

## 3. Sonuçların Karşılaştırmalı Analizi

| Kriter | Prewitt Operatörü | Sobel Operatörü | Deneysel Gözlem (`images5.jpg`) |
| :--- | :--- | :--- | :--- |
| **Ağırlık Dağılımı** | Eşit ağırlıklı (`1, 1, 1`) | Merkez ağırlıklı (`1, 2, 1`) | Sobel merkez piksele `2` ağırlığı verdiği için daha güçlü gradyan tepkisi üretir. |
| **Kenar Parlaklığı (Edge Response)** | Daha ince ve düşük kontrastlı | Daha parlak ve belirgin | Ağaç gövdesi, dallar ve zemin sınırları Sobel çıktılarında çok daha nettir. |
| **Gürültü Hassasiyeti (Noise Sensitivity)** | Orta (Gürültüye daha açık) | Yüksek dayanıklılık | Sobel'in `1-2-1` yapısı dahili yumuşatma (smoothing) sağlayarak çimen dokusundaki gürültüyü daha iyi bastırmıştır. |
| **Çapraz Kenarlar (Isotropy)** | Düşük yönelimsel doğruluk | Yüksek izotropik davranış | Eğimli ve çapraz uzanan ağaç dalları Sobel haritasında daha kesintisiz yakalanmıştır. |
| **Hesaplama Maliyeti** | Çok düşük (Sadece toplama/çıkarma) | Düşük (`2` ile çarpma / bit kaydırma) | Pratikte her iki filtre de benzer sürede çalışır. |

---

## 4. Sonuç (Conclusion)
Elde edilen deneysel çıktılar doğrultusunda; düşük işlem maliyeti gerektiren ve gürültüsü az olan sahnelerde **Prewitt** operatörü yeterli kenar tespiti sağlarken, doğal görüntülerde gürültüyü bastırarak hem dikey/yatay hem de eğimli kenarları yüksek kontrastla belirginleştirmek için **Sobel** operatörü daha başarılı sonuç vermektedir.