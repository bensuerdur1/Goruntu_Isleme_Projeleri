# Stereo Eşleştirme (StereoBM & StereoSGBM) ve Fark Haritası (Disparity Map) Analizi

## 1. Görsel Karşılaştırma

| Sol Kamera (`left.jpg`) | StereoBM Fark Haritası | StereoSGBM Fark Haritası |
| :---: | :---: | :---: |
| ![Sol Görüntü](input_images/left.jpg) | ![StereoBM](output_images/2_stereobm_color.jpg) | ![StereoSGBM](output_images/4_stereosgbm_color.jpg) |

---

## 2. Fark Haritasındaki (Disparity Map) Renklerin Anlamı Nedir?

Fark haritası (*Disparity Map*), aynı sahneye yatay eksende farklı konumlardan bakan sol ve sağ kameralar arasındaki **piksel kayma miktarını** ($d = x_{\text{sol}} - x_{\text{sağ}}$) gösterir:

* **Gri Tonlamalı Haritalarda (`1_stereobm_gray.jpg`, `3_stereosgbm_gray.jpg`):**
  * **Beyaz ve Açık Gri Tonlar (Yüksek Disparity):** Kameraya **en yakın** nesneleri temsil eder. Nesne kameraya yaklaştıkça sol ve sağ görüntüdeki yatay konum farkı büyür.
  * **Koyu Gri Tonlar (Düşük Disparity):** Kameradan **uzak** arka plan bölgelerini temsil eder. Çok uzak nesnelerde iki kamera arasındaki kayma sıfıra yaklaşır ($d \to 0$).
  * **Tam Siyah Bölgeler (`0` Değerli Lekeler):** Görüntünün sol kenarındaki örtüşmeyen şeridi veya bir nesnenin arkasında kaldığı için kameralardan yalnızca birinin görüp diğerinin göremediği **örtülü (*occlusion*)** ve eşleştirilemeyen bölgeleri ifade eder.
* **Renklendirilmiş Haritalarda (`COLORMAP_JET` — `2_stereobm_color.jpg`, `4_stereosgbm_color.jpg`):**
  * **Sıcak Renkler (Kırmızı, Turuncu, Sarı):** Yüksek disparity değerini, yani kameraya **en yakın** nesne yüzeylerini gösterir.
  * **Soğuk Renkler (Açık Mavi, Lacivert):** Düşük disparity değerini, yani kameradan **en uzak** arka planı gösterir.

---

## 3. Gerçek Bir Derinlik Ölçümü Sağlıyor mu?

**Hayır, tek başına metrik (metre veya santimetre cinsinden) gerçek bir derinlik ölçümü sağlamaz; yalnızca göreceli derinlik (*relative depth*) bilgisi verir.**

Bunun temel matematiksel ve fiziksel nedenleri şunlardır:

1. **Ters Orantılı Ölçekleme ($Z \propto 1/d$):** Fark haritası doğrudan uzaklığı ($Z$) değil, iki görüntü arasındaki piksel kaymasını ($d$) ölçer. Üç boyutlu stereo üçgenleme (*triangulation*) formülüne göre gerçek derinlik kayma miktarıyla ters orantılıdır:
   $$Z = \frac{f \cdot B}{d}$$
   *(Burada $Z$ gerçek derinliği, $f$ kameranın piksel cinsinden odak uzaklığını, $B$ ise iki kamera merkezi arasındaki fiziksel taban mesafesini — baseline — ifade eder.)*
2. **Kalibrasyon Parametrelerinin Eksikliği:** `StereoBM` ve `StereoSGBM` algoritmaları yalnızca piksel cinsinden $d$ değerini hesaplar; kameraların odak uzaklığını ($f$) ve aralarındaki fiziksel mesafeyi ($B$) bilmedikleri için sonucu gerçek uzunluk birimine dönüştüremezler. Örneğin hangi nesnenin diğerinden daha önde olduğu kesin olarak anlaşılır, ancak kameraya tam olarak `1.45 metre` uzaklıkta olduğu doğrudan okunamaz.
3. **Gerçek Derinliğe Geçiş Şartı:** Gerçek metrik derinlik haritası (*Depth Map*) elde etmek için önce **stereo kamera kalibrasyonu (*stereo calibration*)** ve **doğrultma (*rectification*)** yapılmalı, elde edilen $Q$ (*disparity-to-depth mapping*) matrisi ile `cv::reprojectImageTo3D()` fonksiyonu uygulanmalıdır.