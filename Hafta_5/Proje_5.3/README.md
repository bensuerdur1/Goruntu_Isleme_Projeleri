# Renkli (BGR) Görüntünün Gri Tonlamalı (Grayscale) Görüntüye Dönüştürülmesi ve Hata Analizi

## 1. Amaç ve Yöntem (Objective & Methodology)
Bu çalışmada 3 kanallı renkli `images5.jpg` (`1000 × 667`) görüntüsü hem OpenCV'nin hazır `cv::cvtColor(..., COLOR_BGR2GRAY)` fonksiyonu ile hem de sıfırdan yazılan `customBGR2Gray` fonksiyonu ile tek kanallı (`CV_8UC1`) gri tonlamalı görüntüye dönüştürülmüştür.

İnsan gözünün renk hassasiyetine uygun **ITU-R BT.601 Luminance** ağırlıkları kullanılmıştır:
* **Formül:** `Y = 0.299 × R + 0.587 × G + 0.114 × B`
* **Hata Ölçütü (SAD — Sum of Absolute Differences):** İki çıktı görüntüsünün aynı koordinattaki pikselleri arasındaki mutlak farkların toplamı (`∑ |I_OpenCV(r, c) - I_Manuel(r, c)|`) hesaplanmıştır.

---

## 2. Çıktı Görsellerinin Karşılaştırması

| OpenCV Hazır Fonksiyon (`cv::cvtColor`) | Manuel Fonksiyon (`customBGR2Gray`) |
| :---: | :---: |
| ![OpenCV Gray](output_images/hafta5_gorev3_opencv_gray.jpg) | ![Custom Gray](output_images/hafta5_gorev3_custom_gray.jpg) |

---

## 3. Terminal Hata Raporu ve Sayısal Sonuçlar

```text
=====================================================================
GRİ TONLAMALI DÖNÜŞÜM VE PİKSEL HATA RAPORU
=====================================================================
Goruntu Boyutu                 : 1000 x 667 (667000 piksel)
OpenCV Cikti Kanal Sayisi      : 1 (CV_8UC1)
Manuel Cikti Kanal Sayisi      : 1 (CV_8UC1)
---------------------------------------------------------------------
Mutlak Farklarin Toplami (SAD) : 916
Piksel Basina Ortalama Hata    : 0.001373
Farkli Deger Alan Piksel Sayisi: 916 / 667000
Maksimum Tekil Piksel Farki    : 1 (0-255 olceginde)
=====================================================================