# Videoda Konveyör Parça Sayımı (`TM_CCOEFF_NORMED` + Merkez Takibi)

## 1. Yöntem Özeti
Bu çalışmada `konveyor_kolay.mp4` ve `konveyor_zor.mp4` videolarının her karesinde `sablon_konveyor.png` referans alınarak `cv::matchTemplate` (`TM_CCOEFF_NORMED`, eşik = `0.72`) ve `cv::dnn::NMSBoxes` (`NMS` eşiği = `0.30`) uygulanmıştır. Tespit edilen hedef parçalar, konveyör bant hızına (`6 px/kare`) duyarlı merkez tabanlı nesne takibi (*Centroid Tracking*) ile tekil kimlik (`ID`) alarak izlenmiş ve **`x = 480`** sayım çizgisini soldan sağa geçen (`prevX < 480` ve `currX >= 480`) her hedef parça yalnızca bir kez sayılmıştır.

---

## 2. Kaydedilen Çıktı Videoları
* **Kolay Senaryo Çıktı Videosu:** [`output_images/konveyor_kolay_sayim.mp4`](output_images/konveyor_kolay_sayim.mp4)
* **Zor Senaryo Çıktı Videosu:** [`output_images/konveyor_zor_sayim.mp4`](output_images/konveyor_zor_sayim.mp4)

---

## 3. `*_dogru_cevap.json` Karşılaştırma Sonuçları

| Video | Toplam Kare | Sayım Çizgisi | Tespit Edilen Hedef | JSON Beklenen Hedef | Elenen Diğer Parça (`square` / `hex`) | Sayım Doğruluğu |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`konveyor_kolay.mp4`** | 600 | `x = 480` | **19** | **19** | 0 | **19 / 19 (Tam Eşleşme)** |
| **`konveyor_zor.mp4`** | 600 | `x = 480` | **14** | **14** | 7 (`4 square`, `3 hex`) | **14 / 14 (Tam Eşleşme)** |

### Teknik Değerlendirme
1. **Çift Sayımın Önlenmesi:** Her parçaya atanan izleme kimliği (`Track ID`) ve `counted` bayrağı sayesinde, `x = 480` çizgisini geçen parçalar sonraki karelerde tekrar sayılmamış; yalnızca çizgi geçiş anında sayaç artırılmıştır.
2. **Farklı Geometrilerin Elenmesi (`konveyor_zor.mp4`):** `konveyor_zor.mp4` videosunda bant üzerinden geçen 21 parçanın **7 tanesi** hedef şablondan farklı geometridedir (`4` adet kare / `square` ve `3` adet altıgen / `hex`). `TM_CCOEFF_NORMED` korelasyon eşiği (`0.72`) bu yabancı şekillerin tamamını eleyerek yalnızca **14** adet hedef parçayı saymıştır.
3. **Kare Bazlı Geçiş Hassasiyeti:** Tespit edilen geçiş kareleri JSON referansıyla karşılaştırıldığında `konveyor_kolay.mp4` içindeki 19 parçanın 18'inde (`+0 kare`), `konveyor_zor.mp4` içindeki 14 parçanın ise 13'ünde (`+0 kare`) birebir aynı karede geçiş yakalanmış; kalan birer parçada ise merkez yuvarlamasına bağlı yalnızca `-1 kare` (`1/30 sn`) fark oluşmuştur.

---

## 4. Gerçek Terminal Çıktısı

```text
==========================================================================================
1. KONVEYOR KOLAY PARCA SAYIMI (input_images/konveyor_kolay.mp4)
==========================================================================================
Sayim Cizgisi (x)               : 480
Tespit Edilen Hedef Parca Sayisi: 19
JSON Beklenen Hedef Parca Sayisi: 19
JSON Diger Parca (Elenen) Sayisi: 0
Durum                           : TAM ESLESME (%100)
Kaydedilen Cikti Videosu        : output_images/konveyor_kolay_sayim.mp4
------------------------------------------------------------------------------------------
Gecis Kareleri Karsilastirmasi (Tespit vs JSON):
  Parca # 1 | Tespit Kare:  115 | JSON Kare:  115 | Fark: +0 kare
  Parca # 2 | Tespit Kare:  142 | JSON Kare:  142 | Fark: +0 kare
  Parca # 3 | Tespit Kare:  177 | JSON Kare:  177 | Fark: +0 kare
  Parca # 4 | Tespit Kare:  207 | JSON Kare:  207 | Fark: +0 kare
  Parca # 5 | Tespit Kare:  241 | JSON Kare:  241 | Fark: +0 kare
  Parca # 6 | Tespit Kare:  260 | JSON Kare:  260 | Fark: +0 kare
  Parca # 7 | Tespit Kare:  284 | JSON Kare:  284 | Fark: +0 kare
  Parca # 8 | Tespit Kare:  319 | JSON Kare:  319 | Fark: +0 kare
  Parca # 9 | Tespit Kare:  344 | JSON Kare:  344 | Fark: +0 kare
  Parca #10 | Tespit Kare:  361 | JSON Kare:  361 | Fark: +0 kare
  Parca #11 | Tespit Kare:  394 | JSON Kare:  394 | Fark: +0 kare
  Parca #12 | Tespit Kare:  419 | JSON Kare:  420 | Fark: -1 kare
  Parca #13 | Tespit Kare:  439 | JSON Kare:  439 | Fark: +0 kare
  Parca #14 | Tespit Kare:  466 | JSON Kare:  466 | Fark: +0 kare
  Parca #15 | Tespit Kare:  497 | JSON Kare:  497 | Fark: +0 kare
  Parca #16 | Tespit Kare:  519 | JSON Kare:  519 | Fark: +0 kare
  Parca #17 | Tespit Kare:  545 | JSON Kare:  545 | Fark: +0 kare
  Parca #18 | Tespit Kare:  574 | JSON Kare:  574 | Fark: +0 kare
  Parca #19 | Tespit Kare:  598 | JSON Kare:  598 | Fark: +0 kare
==========================================================================================

==========================================================================================
2. KONVEYOR ZOR PARCA SAYIMI (input_images/konveyor_zor.mp4)
==========================================================================================
Sayim Cizgisi (x)               : 480
Tespit Edilen Hedef Parca Sayisi: 14
JSON Beklenen Hedef Parca Sayisi: 14
JSON Diger Parca (Elenen) Sayisi: 7
Durum                           : TAM ESLESME (%100)
Kaydedilen Cikti Videosu        : output_images/konveyor_zor_sayim.mp4
------------------------------------------------------------------------------------------
Gecis Kareleri Karsilastirmasi (Tespit vs JSON):
  Parca # 1 | Tespit Kare:  113 | JSON Kare:  113 | Fark: +0 kare
  Parca # 2 | Tespit Kare:  124 | JSON Kare:  125 | Fark: -1 kare
  Parca # 3 | Tespit Kare:  164 | JSON Kare:  164 | Fark: +0 kare
  Parca # 4 | Tespit Kare:  192 | JSON Kare:  192 | Fark: +0 kare
  Parca # 5 | Tespit Kare:  209 | JSON Kare:  209 | Fark: +0 kare
  Parca # 6 | Tespit Kare:  242 | JSON Kare:  242 | Fark: +0 kare
  Parca # 7 | Tespit Kare:  261 | JSON Kare:  261 | Fark: +0 kare
  Parca # 8 | Tespit Kare:  292 | JSON Kare:  292 | Fark: +0 kare
  Parca # 9 | Tespit Kare:  364 | JSON Kare:  364 | Fark: +0 kare
  Parca #10 | Tespit Kare:  396 | JSON Kare:  396 | Fark: +0 kare
  Parca #11 | Tespit Kare:  412 | JSON Kare:  412 | Fark: +0 kare
  Parca #12 | Tespit Kare:  443 | JSON Kare:  443 | Fark: +0 kare
  Parca #13 | Tespit Kare:  482 | JSON Kare:  482 | Fark: +0 kare
  Parca #14 | Tespit Kare:  573 | JSON Kare:  573 | Fark: +0 kare
==========================================================================================