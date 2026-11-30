# Fonksiyon Pointer Tabanlı Renk Uzayı Dönüşümleri ve OpenCV Hata Analizi

## 1. Amaç ve Yöntem (Objective & Methodology)
Bu çalışmada `images5.jpg` (`1000 × 667`) görüntüsü üzerinde **BGR ↔ RGB** ve **BGR ↔ HSV** renk uzayı dönüşümlerini gerçekleştiren fonksiyonlar sıfırdan yazılmış; tüm dönüşüm fonksiyonları C++ **fonksiyon pointer (`typedef Mat (*ColorSpaceFunc)(const Mat&);`)** yapısı üzerinden dinamik olarak çağrılmıştır.

Üretilen her çıktı görüntüsü, OpenCV'nin hazır `cv::cvtColor` fonksiyonunun çıktısıyla tüm satır, sütun ve kanallar bazında (`1000 × 667 × 3 = 2.001.000` eleman) **Mutlak Farkların Toplamı (SAD)** ve **Ortalama Mutlak Hata (MAE)** ölçütleriyle kıyaslanmıştır.

---

## 2. Dönüştürülen Görüntülerin Görsel Karşılaştırması

| BGR → RGB Çıktısı | RGB → BGR Çıktısı | BGR → HSV Çıktısı | HSV → BGR Çıktısı |
| :---: | :---: | :---: | :---: |
| ![BGR2RGB](output_images/hafta5_gorev4_bgr2rgb.jpg) | ![RGB2BGR](output_images/hafta5_gorev4_rgb2bgr.jpg) | ![BGR2HSV](output_images/hafta5_gorev4_bgr2hsv.jpg) | ![HSV2BGR](output_images/hafta5_gorev4_hsv2bgr.jpg) |

*(Not: `BGR → RGB` görselinde Mavi ve Kırmızı kanallar yer değiştirdiği için `imwrite` ile kaydedildiğinde renklerin ters dönmesi dönüşümün doğru çalıştığını kanıtlamaktadır.)*

---

## 3. Terminal Hata Raporu ve Sayısal Kıyaslama

```text
==================================================================================
FONKSİYON POINTER TABANLI RENK UZAYI DÖNÜŞÜMÜ VE OPENCV HATA RAPORU
Goruntu Boyutu: 1000 x 667 (Toplam 2001000 kanal elemani)
==================================================================================
Donusum         | Toplam Hata (SAD)      | Ortalama Hata (MAE)  | Farkli Eleman
----------------------------------------------------------------------------------
BGR -> RGB      | 0                      | 0.000000             | 0 / 2001000
RGB -> BGR      | 0                      | 0.000000             | 0 / 2001000
BGR -> HSV      | 7866                   | 0.003931             | 7866 / 2001000
HSV -> BGR      | 534301                 | 0.267017             | 534301 / 2001000
==================================================================================