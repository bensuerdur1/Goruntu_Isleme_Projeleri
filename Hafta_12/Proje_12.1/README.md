# Fikstürde Tek Parça Bulma: `matchTemplate` 6 Yöntem Karşılaştırması

## 1. Görsel Çıktılar

### Altı Skor Haritası Yan Yana (`1_alti_skor_haritasi_yan_yana.jpg`)
![Altı Skor Haritası Yan Yana](output_images/1_alti_skor_haritasi_yan_yana.jpg)

### Altı Yöntemin Tespit Konumları (2×3 Izgara)
![Altı Yöntem Tespit](output_images/3_alti_yontem_tespit_2x3_izgara.jpg)

*(Not: Skor haritalarında `TM_SQDIFF` ve `TM_SQDIFF_NORMED` yöntemleri hata ölçtüğü için en iyi eşleşme **en düşük (koyu mavi)** noktada; `TM_CCORR*` ve `TM_CCOEFF*` yöntemleri benzerlik ölçtüğü için en iyi eşleşme **en yüksek (parlak kırmızı)** noktada oluşur.)*

---

## 2. Hangi Yöntemler Doğru Sonuç Verdi, Hangileri Yanıldı ve Neden?

Endüstriyel fikstür görüntülerinde (`fikstur_A.png`) kamera açısı, ortam aydınlatması veya metalik yüzey yansımaları nedeniyle şablon görüntü (`sablon_parca.png`) ile sahne arasında **parlaklık (*brightness*) ve kontrast (*gain*) farkları** bulunur. Bu fiziksel farklar 6 yöntemin başarımını doğrudan belirler:

| Yöntem | En İyi Kriter | Aydınlatma / Parlaklık Hassasiyeti | Tipik Sonuç ve Nedeni |
| :--- | :---: | :--- | :--- |
| **`TM_CCOEFF_NORMED`** | Maksimum (`maxLoc`) | **Parlaklık ve kontrasta karşı en dayanıklı** | **Doğru sonuç verir.** Hem şablonun hem aranan pencerenin kendi ortalama parlaklığını çıkarır (*zero-mean*) hem de standart sapmaya bölerek normalize eder. Işık değişimlerinden etkilenmeden gerçek parça üzerinde keskin bir kırmızı tepe oluşturur. |
| **`TM_SQDIFF_NORMED`** | Minimum (`minLoc`) | Normalize edildiği için ölçek farklarına dayanıklı | **Genellikle doğru sonuç verir.** Kare farklar toplamını pencere enerjisine bölerek `[0, 1]` aralığına indirger; gerçek parça konumunda belirgin koyu mavi bir çukur oluşturur. |
| **`TM_CCORR_NORMED`** | Maksimum (`maxLoc`) | Çarpımsal kazanç (*gain*) değişimlerine dayanıklı | **Genellikle doğru sonuç verir.** Çapraz korelasyonu iki bloğun normuna bölerek normalize ettiği için yüksek parlaklıktaki alakasız yüzeylerin skoru şişirmesini önler. |
| **`TM_CCOEFF`** | Maksimum (`maxLoc`) | Sabit parlaklık kaymasına dayanıklı, kontrast değişimine açık | **Çoğunlukla doğru / sınırda sonuç verir.** Ortalamayı çıkardığı için sabit ışık farkını tolere eder; ancak kontrast yüksek olan başka bölgelerde skoru büyüyebilir. |
| **`TM_SQDIFF`** | Minimum (`minLoc`) | **Parlaklık ve kontrast farkına çok duyarlı** | **Yanılabilir.** Normalize edilmemiş ham piksel farklarının karesini ($\sum (T - I)^2$) toplar. Sahnedeki parça şablondan biraz daha karanlık veya aydınlık çekilmişse karesel hata büyür ve algoritma şablona benzer ortalama parlaklıktaki yanlış bir arka plan bölgesini seçebilir. |
| **`TM_CCORR`** | Maksimum (`maxLoc`) | **Parlak bölgelere aşırı duyarlı (En kırılgan yöntem)** | **Yanılır.** Formülü $\sum (T \cdot I)$ doğrudan piksel parlaklıklarının çarpımını toplar. Şablonla dokusu uyuşmasa bile fikstür üzerindeki **en parlak (beyaz veya ışık yansıyan)** bölgeler çarpımı maksimize ettiği için tespit kutusu sahnedeki en parlak alana kayar. |

### Özet Değerlendirme
* **En Güvenilir Yöntemler:** Sıfır ortalamalı ve normalize edilmiş korelasyon katsayısı kullanan **`TM_CCOEFF_NORMED`** (ve normalize edilmiş **`TM_SQDIFF_NORMED`** / **`TM_CCORR_NORMED`**) aydınlatma değişimlerini bastırarak doğru parça koordinatını bulur.
* **En Hatalı Yöntem:** Normalize edilmemiş çapraz korelasyon (**`TM_CCORR`**) ve ham kare fark (**`TM_SQDIFF`**), piksel şiddet değerlerinin mutlak büyüklüğüne bağımlı oldukları için ışık farkı veya parlak yansımaların bulunduğu fikstür görüntüsünde yanlış konumlara sapar.