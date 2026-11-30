# 7×7 Laplacian of Gaussian (LoG) ve Diğer Kenar Bulma Filtrelerinin Karşılaştırmalı Analizi

## 1. Amaç ve Yöntem (Objective & Methodology)
Bu çalışmada gri tonlamalı (Grayscale) `images5.jpg` test görüntüsü üzerinde **7 × 7 boyutunda Laplacian of Gaussian (LoG)** çekirdeği (`σ = 1.0`) manuel konvolüsyon ile uygulanmış; elde edilen kenar haritası hem **Gauss ön yumuşatması uygulanmamış (ham)** hem de **3 × 3 Gauss filtresinden geçirilmiş** **Prewitt**, **Sobel** ve **3 × 3 Laplacian** operatörlerinin sonuçlarıyla kıyaslanmıştır.

* **7 × 7 LoG Operatörü:** Gauss yumuşatma ile ikinci derece türev (Laplacian) işlemlerini konvolüsyonun birleşme özelliği sayesinde tek bir çekirdekte birleştirir:
  `LoG(x, y) = -(1 / (π · σ⁴)) · (1 - (x² + y²) / (2 · σ²)) · exp(-(x² + y²) / (2 · σ²))`
* **Ön İşleme Etkisi:** Türev tabanlı operatörlerin yüksek frekanslı gürültüye (noise) karşı davranışını ölçmek amacıyla her operatör hem ham görüntü üzerinde hem de `3 × 3` Gauss yumuşatma sonrasında test edilmiştir.

---

## 2. Deneysel Çıktıların Görsel Karşılaştırması

### A. 7 × 7 LoG Sonucu (Tek Adımda Yumuşatma + 2. Derece Türev)
| 7 × 7 LoG (`σ = 1.0`) | Temel Gözlem |
| :---: | :--- |
| ![7x7 LoG](output_images/hafta4_gorev6_log_7x7.jpg) | Geniş `7 × 7` pencere sayesinde arka plan gürültüsü büyük ölçüde bastırılmış; ağaç gövdesi, dallar ve yaprak sınırları kesintisiz ve pürüzsüz çift-hat (zero-crossing) yapısıyla çıkarılmıştır. |

### B. Gauss Filtresinden Geçirilmemiş ve Geçirilmiş Diğer Operatörler

| Operatör | Gauss Öncesi (Ham Görüntü) | Gauss Sonrası (`3 × 3`, `σ = 1.0`) | Ön İşlemenin Etkisi |
| :--- | :---: | :---: | :--- |
| **3 × 3 Prewitt** | ![Prewitt Raw](output_images/hafta4_gorev6_prewitt_raw.jpg) | ![Prewitt Gauss](output_images/hafta4_gorev6_prewitt_gauss.jpg) | Ham çıktıda çimen ve gökyüzündeki ince gürültüler belirgindir; Gauss sonrası gürültü azalırken kenarlar hafifçe yumuşamıştır. |
| **3 × 3 Sobel** | ![Sobel Raw](output_images/hafta4_gorev6_sobel_raw.jpg) | ![Sobel Gauss](output_images/hafta4_gorev6_sobel_gauss.jpg) | Merkez ağırlıklı (`1-2-1`) yapısı sayesinde ham görüntüde bile Prewitt'e göre daha temizdir; Gauss sonrası en net ana nesne sınırlarını verir. |
| **3 × 3 Laplacian** | ![Laplacian Raw](output_images/hafta4_gorev6_laplacian_raw.jpg) | ![Laplacian Gauss](output_images/hafta4_gorev6_laplacian_gauss.jpg) | Ham görüntüde 2. derece türev nedeniyle yoğun tuz-biber benzeri gürültü oluşmuştur; Gauss sonrasında gürültü bastırılarak anlamlı kenarlar ortaya çıkmıştır. |

---

## 3. Teknik ve Deneysel Kıyaslama Tablosu

| Değerlendirme Kriteri | 7 × 7 LoG | 3 × 3 Laplacian (Gauss'suz / Gauss'lu) | 3 × 3 Sobel (Gauss'suz / Gauss'lu) | 3 × 3 Prewitt (Gauss'suz / Gauss'lu) |
| :--- | :--- | :--- | :--- | :--- |
| **İşlem Adımı Sayısı** | **1 adım** (Tek `7 × 7` çekirdek) | 1 adım / 2 adım | 2 adım (`Gx, Gy`) / 3 adım | 2 adım (`Gx, Gy`) / 3 adım |
| **Gürültü Bastırma Gücü** | **Çok Yüksek** (Geniş `7 × 7` Gauss zarfı) | Çok Düşük / Orta | Orta / Yüksek | Düşük / Orta-Yüksek |
| **Kenar İnceliği ve Konumu** | Pürüzsüz, sürekli, sıfır-geçişli kenarlar | Aşırı gürültülü / İnce kenarlar | Kalın, parlak ve yüksek kontrastlı | İnce ve daha düşük kontrastlı |
| **Hesaplama Maliyeti** | Piksel başına `49` çarpma (Tek geçiş) | `9` çarpma / `18` çarpma | `18` çarpma / `27` çarpma | `18` çarpma / `27` çarpma |
| **En Uygun Kullanım Alanı** | Gürültülü doğal görüntülerde çok ölçekli kenar ve leke (*blob*) tespiti | Yalnızca gürültüsüz sentetik görüntüler veya ön filtreli keskinleştirme | Genel amaçlı, yüksek kontrastlı nesne sınırı tespiti | Düşük maliyetli, hızlı yatay/dikey kenar tarama |

---

## 4. Sonuç (Conclusion)
Deneysel sonuçlar, ikinci derece türev tabanlı operatörlerin (**Laplacian**) Gauss ön yumuşatması olmadan doğal görüntülerde yüksek frekanslı gürültüyü aşırı büyüttüğünü ve kullanılamaz hale getirdiğini açıkça göstermektedir. **7 × 7 LoG** çekirdeği ise geniş pencere boyutu sayesinde yumuşatma ve türev alma işlemlerini tek geçişte birleştirerek hem `3 × 3` ham Laplacian'daki gürültüyü ortadan kaldırmış hem de `3 × 3` Gauss + Laplacian ikilisine kıyasla daha pürüzsüz ve kesintisiz kenar hatları üretmiştir. Ana nesne hatlarının parlak ve kalın şekilde vurgulanması gerektiğinde **Gauss + Sobel** öne çıkarken, ince ve çok yönlü kenar lokalizasyonu gerektiğinde **7 × 7 LoG** en kararlı sonucu vermektedir.