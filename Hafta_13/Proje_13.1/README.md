# Şablon Ölçek Değişimi Analizi (`-10%` / `%100` / `+10%`)

## 1. Görsel Çıktı
![Ölçek Karşılaştırması](output_images/1_olcek_karsilastirma.jpg)

---

## 2. Ölçek Değişimi Karşılaştırma Tablosu (`fikstur_A.png`)

`sablon_parca.png` şablonu orijinal boyutunda (`68×68`), `%10` küçültülerek (`61×61`) ve `%10` büyütülerek (`75×75`) `cv::matchTemplate` (`TM_CCOEFF_NORMED`, eşik = `0.80`) ile test edilmiştir:

| Ölçek Oranı | Şablon Boyutu | Maksimum Skor | En İyi Konum | Tespit Sayısı (`Eşik = 0.80`) |
| :--- | :---: | :---: | :---: | :---: |
| **`%90` (`-10%` Küçük)** | `61×61` | `0.6825` | `(619, 289)` | **0** |
| **`%100` (Orijinal)** | `68×68` | **`0.9986`** | `(66, 286)` | **20** |
| **`%110` (`+10%` Büyük)** | `75×75` | `0.6967` | `(63, 283)` | **0** |

---

## 3. Kısa Teknik Yorum

* **Skor Düşüşü ve Tespit Kaybı:** Orijinal şablonda (`68×68`) `0.9986` korelasyonla **20** doğru parçanın tamamı yakalanırken, şablon boyutu yalnızca `%10` küçültüldüğünde (`61×61`) maksimum skor `0.6825`'e, `%10` büyütüldüğünde (`75×75`) ise `0.6967`'ye gerilemiş ve her iki durumda da `0.80` eşiği üzerinde **hiçbir parça tespit edilememiştir (`0`)**.
* **Yanlış Konum Eşleşmesi:** `%90` ölçeğinde en yüksek skor `(66, 286)` yerine farklı bir cep koordinatında `(619, 289)` oluşmuştur; boyut küçüldüğünde şablon parçanın dış sınırlarını kapsayamadığı için arka plan/iç doku benzerliği yanıltıcı zirve üretir.
* **Neden ve Çözüm:** Klasik `cv::matchTemplate` algoritması piksel-piksel uzamsal örtüşme hesapladığından **ölçek değişmezliğine (*scale invariance*) sahip değildir**. Ölçek farklılıklarının bulunduğu uygulamalarda çok ölçekli görüntü piramidi (*Multi-Scale Template Matching*) veya ölçek değişimine dayanıklı **SIFT / ORB** anahtar nokta eşleştirme yöntemleri kullanılmalıdır.

---

## 4. Gerçek Terminal Çıktısı

```text
=========================================================================================
HAFTA 13 - GOREV 1: SABLON OLCEK DEGISIMI (-%10 / %100 / +%10) KARSILASTIRMASI
=========================================================================================
Olcek                | Sablon Boyutu   | Max Skor       | En Iyi Konum     | Tespit (Esik=0.80)
-----------------------------------------------------------------------------------------
%90 (-10% Kucuk)     | 61x61           | 0.6825         | (619, 289)       | 0
%100 (Orijinal)      | 68x68           | 0.9986         | (66, 286)        | 20
%110 (+10% Buyuk)    | 75x75           | 0.6967         | (63, 283)        | 0
=========================================================================================
Gorsel cikti output_images/1_olcek_karsilastirma.jpg olarak kaydedildi.