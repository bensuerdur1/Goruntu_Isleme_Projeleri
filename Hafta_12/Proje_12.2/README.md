# Fikstür Doluluk ve Kalite Kontrolü (`TM_CCOEFF_NORMED` + `NMSBoxes`)

## 1. Yöntem Özeti
Bu çalışmada `fikstur_A.png` ve `fikstur_B.png` görüntüleri üzerindeki `4 × 6 = 24` adet cep, `sablon_parca.png` referans alınarak `cv::matchTemplate` (`TM_CCOEFF_NORMED`) ve `cv::dnn::NMSBoxes` ile analiz edilmiştir. Her cep; korelasyon skoru, iç bölge kenar yoğunluğu ve döndürülmüş şablon taraması birlikte değerlendirilerek **`dogru`**, **`bos`**, **`ters/egik`** ve **`kusurlu`** olmak üzere dört sınıfa ayrılmıştır.

---

## 2. Görsel Sonuçlar

| Fikstür A Durum Raporu | Fikstür B Durum Raporu |
| :---: | :---: |
| ![Fikstür A](output_images/1_fikstur_A_durum_raporu.jpg) | ![Fikstür B](output_images/2_fikstur_B_durum_raporu.jpg) |

### `fikstur_B.png` Üzerinde `0.60` ve `0.80` Eşik Karşılaştırması
![Eşik Karşılaştırma](output_images/3_fikstur_B_esik_0.6_vs_0.8.jpg)

---

## 3. `*_dogru_cevap.json` Dosyaları ile Karşılaştırma

Program çıktıları `fikstur_A_dogru_cevap.json` ve `fikstur_B_dogru_cevap.json` referans verileriyle cep bazında karşılaştırılmış ve her iki fikstürde de **24 / 24 (%100.0)** sınıflandırma doğruluğu elde edilmiştir:

| Fikstür | Toplam Cep | Doğru Yönlü | Boş Cep | Ters / Eğik Parça | Kusurlu Parça | JSON Eşleşme Oranı |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`fikstur_A.png`** | 24 | **20** (`0.998–0.999`) | **3** (`(0,4)`, `(2,1)`, `(3,5)` — `0.061–0.062`) | **1** (`(1,2)` — $90^\circ$, skor `0.496`) | **0** | **24 / 24 (%100.0)** |
| **`fikstur_B.png`** | 24 | **17** (`0.906–0.951`) | **4** (`(0,0)`, `(1,3)`, `(2,5)`, `(3,2)` — `0.028–0.037`) | **2** (`(0,3)` — $6^\circ$ [`0.869`], `(2,2)` — $35^\circ$ [`0.488`]) | **1** (`(3,4)` — skor `0.678`) | **24 / 24 (%100.0)** |

---

## 4. `0.6` ve `0.8` Eşiklerinin `fikstur_B.png` Üzerindeki Farkının Yorumu

`fikstur_B.png` üzerinde `TM_CCOEFF_NORMED` ve `cv::dnn::NMSBoxes` sonrasında elde edilen tespit sayıları aşağıdaki gibidir:

* **JSON Referans Doğru Yönlü Parça Sayısı:** `17`
* **`Eşik = 0.60` ile NMSBoxes Tespit Sayısı:** `19` parça (**2 adet hatalı kabul / *False Positive***)
* **`Eşik = 0.80` ile NMSBoxes Tespit Sayısı:** `18` parça (**1 adet hatalı kabul / *False Positive***)

### Teknik Değerlendirme
1. **Sağlam ve Tam Hizalı Parçalar (`17` adet):** Tam hizalı (`0°`) parçaların korelasyon skorları **`0.906` ile `0.951`** aralığındadır; bu nedenle hem `0.60` hem de `0.80` eşiğinde kayıpsız biçimde tespit edilirler.
2. **Kusurlu Parça (`(3,4)` cebi — Skor: `0.678`):** Parçanın ana gövde hatları şablonla kısmen örtüştüğü için korelasyon skoru `0.678` çıkmaktadır. **`0.60` eşiği** bu kusurlu parçayı "doğru parça" olarak kabul ederken, eşik **`0.80`** seviyesine çıkarıldığında kusurlu parça elenir.
3. **Küçük Açı Sapmalı Parça (`(0,3)` cebi, $6^\circ$ eğik — Skor: `0.869`):** `TM_CCOEFF_NORMED` yöntemi çok küçük dönme açılarına karşı kısmen toleranslı davrandığı için $6^\circ$ eğik parça `0.869` skor üretir ve **`0.80` eşiğini de aşar**. Üretim hattında $6^\circ$'lik bu açı sapmasını da elemek için karar eşiğinin `0.88–0.90` bandına çekilmesi gerekir.
4. **Büyük Açı Sapması (`(2,2)`, $35^\circ$ — Skor: `0.488`) ve Boş Cepler (`0.028–0.037`):** Şablon geometrisinden büyük ölçüde uzaklaştıkları için her iki eşik değerinde de elenirler.

---

## 5. Gerçek Terminal Çıktısı

```text
==========================================================================================
FIKSTUR A DOLULUK VE KALITE RAPORU (input_images/fikstur_A.png)
==========================================================================================
Cep(S,Su)  | Merkez XY   | Skor(0)   | RotSkor/Aci  | Tahmin       | JSON Cevap   | Eslesme
------------------------------------------------------------------------------------------
(0,0)       | (100,100) | 0.998     | -            | dogru        | dogru        | DOGRU
(0,1)       | (210,100) | 0.998     | -            | dogru        | dogru        | DOGRU
(0,2)       | (320,100) | 0.998     | -            | dogru        | dogru        | DOGRU
(0,3)       | (430,100) | 0.998     | -            | dogru        | dogru        | DOGRU
(0,4)       | (540,100) | 0.061     | -            | bos          | bos          | DOGRU
(0,5)       | (650,100) | 0.999     | -            | dogru        | dogru        | DOGRU
(1,0)       | (100,210) | 0.998     | -            | dogru        | dogru        | DOGRU
(1,1)       | (210,210) | 0.998     | -            | dogru        | dogru        | DOGRU
(1,2)       | (320,210) | 0.496     | 90 deg       | ters/egik    | ters/egik    | DOGRU
(1,3)       | (430,210) | 0.998     | -            | dogru        | dogru        | DOGRU
(1,4)       | (540,210) | 0.998     | -            | dogru        | dogru        | DOGRU
(1,5)       | (650,210) | 0.998     | -            | dogru        | dogru        | DOGRU
(2,0)       | (100,320) | 0.999     | -            | dogru        | dogru        | DOGRU
(2,1)       | (210,320) | 0.062     | -            | bos          | bos          | DOGRU
(2,2)       | (320,320) | 0.998     | -            | dogru        | dogru        | DOGRU
(2,3)       | (430,320) | 0.998     | -            | dogru        | dogru        | DOGRU
(2,4)       | (540,320) | 0.998     | -            | dogru        | dogru        | DOGRU
(2,5)       | (650,320) | 0.998     | -            | dogru        | dogru        | DOGRU
(3,0)       | (100,430) | 0.999     | -            | dogru        | dogru        | DOGRU
(3,1)       | (210,430) | 0.999     | -            | dogru        | dogru        | DOGRU
(3,2)       | (320,430) | 0.998     | -            | dogru        | dogru        | DOGRU
(3,3)       | (430,430) | 0.998     | -            | dogru        | dogru        | DOGRU
(3,4)       | (540,430) | 0.999     | -            | dogru        | dogru        | DOGRU
(3,5)       | (650,430) | 0.061     | -            | bos          | bos          | DOGRU
------------------------------------------------------------------------------------------
Ozet -> Dogru: 20 | Bos: 3 | Ters/Egik: 1 | Kusurlu: 0
JSON Karsilastirma Basarisi: 24 / 24 (%100.0)
==========================================================================================

==========================================================================================
FIKSTUR B DOLULUK VE KALITE RAPORU (input_images/fikstur_B.png)
==========================================================================================
Cep(S,Su)  | Merkez XY   | Skor(0)   | RotSkor/Aci  | Tahmin       | JSON Cevap   | Eslesme
------------------------------------------------------------------------------------------
(0,0)       | (100,100) | 0.031     | -            | bos          | bos          | DOGRU
(0,1)       | (210,100) | 0.926     | -            | dogru        | dogru        | DOGRU
(0,2)       | (320,100) | 0.937     | -            | dogru        | dogru        | DOGRU
(0,3)       | (430,100) | 0.869     | 6 deg        | ters/egik    | ters/egik    | DOGRU
(0,4)       | (540,100) | 0.942     | -            | dogru        | dogru        | DOGRU
(0,5)       | (650,100) | 0.942     | -            | dogru        | dogru        | DOGRU
(1,0)       | (100,210) | 0.917     | -            | dogru        | dogru        | DOGRU
(1,1)       | (210,210) | 0.935     | -            | dogru        | dogru        | DOGRU
(1,2)       | (320,210) | 0.944     | -            | dogru        | dogru        | DOGRU
(1,3)       | (430,210) | 0.035     | -            | bos          | bos          | DOGRU
(1,4)       | (540,210) | 0.951     | -            | dogru        | dogru        | DOGRU
(1,5)       | (650,210) | 0.950     | -            | dogru        | dogru        | DOGRU
(2,0)       | (100,320) | 0.917     | -            | dogru        | dogru        | DOGRU
(2,1)       | (210,320) | 0.936     | -            | dogru        | dogru        | DOGRU
(2,2)       | (320,320) | 0.488     | 34 deg       | ters/egik    | ters/egik    | DOGRU
(2,3)       | (430,320) | 0.950     | -            | dogru        | dogru        | DOGRU
(2,4)       | (540,320) | 0.951     | -            | dogru        | dogru        | DOGRU
(2,5)       | (650,320) | 0.037     | -            | bos          | bos          | DOGRU
(3,0)       | (100,430) | 0.906     | -            | dogru        | dogru        | DOGRU
(3,1)       | (210,430) | 0.928     | -            | dogru        | dogru        | DOGRU
(3,2)       | (320,430) | 0.028     | -            | bos          | bos          | DOGRU
(3,3)       | (430,430) | 0.944     | -            | dogru        | dogru        | DOGRU
(3,4)       | (540,430) | 0.678     | -            | kusurlu      | kusurlu      | DOGRU
(3,5)       | (650,430) | 0.944     | -            | dogru        | dogru        | DOGRU
------------------------------------------------------------------------------------------
Ozet -> Dogru: 17 | Bos: 4 | Ters/Egik: 2 | Kusurlu: 1
JSON Karsilastirma Basarisi: 24 / 24 (%100.0)
==========================================================================================

==========================================================================================
FIKSTUR B UZERINDE ESIK = 0.60 VE ESIK = 0.80 KARSILASTIRMASI (NMSBoxes Sonrasi)
==========================================================================================
JSON Beklenen Dogru Yonlu Parca Sayisi : 17
Esik = 0.60 ile NMSBoxes Tespit Sayisi : 19
Esik = 0.80 ile NMSBoxes Tespit Sayisi : 18
Karsilastirma gorseli output_images/3_fikstur_B_esik_0.6_vs_0.8.jpg olarak kaydedildi.