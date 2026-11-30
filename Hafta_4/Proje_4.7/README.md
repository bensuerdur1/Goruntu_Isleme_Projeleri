# OpenCV Canny ve Diğer Kenar Tespit Algoritmalarının Çalışma Zamanı ve Doğruluk Kıyaslaması

## 1. Amaç ve Yöntem (Objective & Methodology)
Bu çalışmada gri tonlamalı `images5.jpg` test görüntüsü üzerinde **OpenCV Canny** algoritması (`GaussianBlur` + `cv::Canny(50, 150)`) çalıştırılmış; elde edilen kenar haritası önceki görevlerde manuel olarak gerçeklenen **3 × 3 Prewitt**, **3 × 3 Sobel** ve **7 × 7 Laplacian of Gaussian (LoG)** operatörleri ile **çalışma zamanı (execution time)** ve **doğruluk (accuracy)** açısından kıyaslanmıştır.

---

## 2. Deneysel Çıktıların Görsel Karşılaştırması

| Algoritma | Deneysel Çıktı (`images5.jpg`) | Kenar Yapısı ve Görsel Doğruluk Analizi |
| :--- | :---: | :--- |
| **OpenCV Canny (`50, 150`)** | ![OpenCV Canny](output_images/hafta4_gorev7_canny.jpg) | **Non-Maximum Suppression (NMS)** sayesinde tüm kenarlar **1 piksel kalınlığında** keskin çizgiler halindedir. **Histerezis eşikleme** ile gürültü elenmiş, ağaç dalları ve zemin sınırları kesintisiz ikili (binary) harita olarak çıkarılmıştır. |
| **3 × 3 Prewitt (Gauss'lu)** | ![Prewitt](output_images/hafta4_gorev7_prewitt.jpg) | Kenar bölgeleri kalın gradyan şeritleri halindedir; düşük kontrastlı ince dallarda kopukluklar ve arka planda gri tonlu gürültü kalıntıları görülür. |
| **3 × 3 Sobel (Gauss'lu)** | ![Sobel](output_images/hafta4_gorev7_sobel.jpg) | Ana nesne sınırlarını güçlü kontrastla vurgular ancak kenarlar birden fazla piksel genişliğinde (kalın) kalır ve doğrudan ikili (binary) kenar haritası üretmez. |
| **7 × 7 LoG** | ![7x7 LoG](output_images/hafta4_gorev7_log_7x7.jpg) | İkinci derece türev yapısı nedeniyle keskin geçişlerde **çift kenar (double-edge)** oluşturur ve dokulu alanlarda (çimen, yaprak araları) yoğun ince tepkiler verir. |

---

## 3. Çalışma Zamanı (Runtime) ve Doğruluk (Accuracy) Kıyaslaması

| Karşılaştırma Kriteri | OpenCV Canny (`cv::Canny`) | Manuel 3 × 3 Prewitt | Manuel 3 × 3 Sobel | Manuel 7 × 7 LoG |
| :--- | :--- | :--- | :--- | :--- |
| **Çalışma Zamanı Hızı** | **Çok Hızlı (~1 – 3 ms)**<br>Donanım hızlandırmalı (SIMD/NEON) ve çok iş parçacıklı (*multi-threaded*) C++ optimizasyonu | **Orta (~30 – 60 ms)**<br>3 ayrı `3 × 3` manuel konvolüsyon döngüsü | **Orta (~30 – 60 ms)**<br>3 ayrı `3 × 3` manuel konvolüsyon döngüsü | **Yavaş (~120 – 200 ms)**<br>Piksel başına `49` çarpma içeren `7 × 7` manuel döngü |
| **Kenar İnceliği ve Lokalizasyon** | **Çok Yüksek (1 piksel)**<br>NMS ile tam kenar merkezini işaretler | **Düşük (3–5 piksel)**<br>Kalın ve bulanık kenar bantları | **Orta (3–5 piksel)**<br>Kalın ama yüksek kontrastlı kenar bantları | **Orta-Yüksek**<br>Sıfır geçişi (*zero-crossing*) etrafında çift hat |
| **Gürültüye Karşı Doğruluk** | **Çok Yüksek**<br>Gauss + çift eşikli histerezis ile yanlış kenarları (*false positives*) bastırır | **Orta**<br>Tek eşik uygulandığında gürültü kenar olarak kalır | **İyi**<br>Merkez ağırlığı (`1-2-1`) gürültüyü hafifletir | **Yüksek**<br>Geniş `7 × 7` pencere gürültüyü iyi süzer |
| **Kontur Sürekliliği** | **Yüksek**<br>Zayıf kenarları güçlü kenarlara bağlayarak kopmaları önler | **Düşük**<br>Düşük gradyanlı bölgelerde kesintiler oluşur | **Orta-Yüksek**<br>Ana hatlar süreklidir, ince dallar zayıflar | **Orta**<br>Kapalı konturlar oluşturur ancak detay karmaşası yüksektir |
| **Çıktı Formatı** | Doğrudan kullanıma hazır **ikili (binary: 0 / 255)** kenar haritası | Sürekli gri tonlamalı gradyan büyüklüğü (ek eşikleme gerektirir) | Sürekli gri tonlamalı gradyan büyüklüğü (ek eşikleme gerektirir) | Sürekli 2. türev yanıtı (sıfır geçişi/eşikleme gerektirir) |

---

## 4. Sonuç (Conclusion)
Deneysel ve teorik karşılaştırmalar sonucunda **OpenCV Canny** algoritmasının hem **çalışma zamanı** hem de **kenar doğruluğu** açısından diğer yöntemlere belirgin üstünlük sağladığı görülmüştür. Kütüphane düzeyindeki vektörel optimizasyonlar sayesinde manuel konvolüsyon döngülerinden **onlarca kat daha hızlı** çalışırken; **Non-Maximum Suppression (NMS)** ve **Histerezis Eşikleme** adımları sayesinde kalın gradyan şeritleri yerine 1 piksel inceliğinde, gürültüsüz ve kopukluksuz kenar haritaları üretmektedir.