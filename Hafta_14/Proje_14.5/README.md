# Hafta 14 — Görev 5: Model Değerlendirme, Öznitelik Karşılaştırması ve Hata Analizi

Bu klasör, Caltech-101 (`airplanes`, `Motorbikes`, `watch`, `bonsai`, `butterfly`) test kümesi (`N = 147`) üzerinde tüm eğitilmiş modellerin doğruluk oranlarını ve karışıklık matrislerini (*confusion matrix*), en iyi modelin tekli/birleşik özniteliklerle yeniden eğitim sonuçlarını ve yanlış sınıflandırılan 6 örneğin olası hata nedenlerini içerir.

- **Veri ve Modeller:** `../Proje_14.1` (test görüntüleri ve manifest), `../Proje_14.2/features` (`CV_32F` matrisler / `CV_32S` etiketler), `../Proje_14.4/models` (`svm_linear.yml`, `svm_rbf.yml`, `rtrees.yml`)
- **Ortam:** macOS (Apple Silicon), C++17 (`clang++`), OpenCV `5.0.0_12`

---

## 1. Test Kümesi Doğruluk Tablosu (`N = 147`)

| Model | Doğru / Toplam | Doğruluk |
| :--- | :---: | :---: |
| **`cv::ml::SVM (LINEAR)`** | **141 / 147** | **%95.92** *(En iyi model)* |
| `cv::ml::SVM (RBF)` | 140 / 147 | %95.24 |
| `cv::ml::RTrees` | 138 / 147 | %93.88 |
| `Custom k-NN (k=1)` | 123 / 147 | %83.67 |
| `cv::ml::KNearest (k=1)` | 123 / 147 | %83.67 |
| `Custom k-NN (k=5)` | 117 / 147 | %79.59 |
| `Custom k-NN (k=3)` | 116 / 147 | %78.91 |
| `cv::ml::KNearest (k=3)` | 113 / 147 | %76.87 |
| `cv::ml::KNearest (k=5)` | 111 / 147 | %75.51 |

`2116` boyutlu uzayda `344` eğitim örneği bulunduğundan doğrusal hiperdüzlem öğrenen `SVM (LINEAR)`, tüm özniteliklere eşit ağırlık veren `k-NN` (`k=1`) yöntemine göre `+12.25` puan daha yüksek doğruluk üretmiştir.

---

## 2. Karışıklık Matrisleri (*Confusion Matrices*)

### `cv::ml::SVM (LINEAR)` — %95.92 (141/147)

| Gerçek \ Tahmin | `airplanes` | `Motorbikes` | `watch` | `bonsai` | `butterfly` | Doğruluk |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`airplanes`** | 29 | 0 | 0 | 1 | 0 | %96.7 |
| **`Motorbikes`** | 0 | 30 | 0 | 0 | 0 | %100.0 |
| **`watch`** | 0 | 0 | 30 | 0 | 0 | %100.0 |
| **`bonsai`** | 1 | 0 | 2 | 27 | 0 | %90.0 |
| **`butterfly`** | 0 | 0 | 1 | 1 | 25 | %92.6 |

*(Doğruluk tek başına sınıf bazlı hata yönünü göstermeyebilir: `watch` sınıfında duyarlılık 30/30 [%100.0] iken 3 yanlış pozitif nedeniyle kesinlik 30/33 [%90.9]; `butterfly` sınıfında kesinlik 25/25 [%100.0], duyarlılık 25/27 [%92.6] olmuştur.)*

### `cv::ml::SVM (RBF)` — %95.24 (140/147)

| Gerçek \ Tahmin | `airplanes` | `Motorbikes` | `watch` | `bonsai` | `butterfly` | Doğruluk |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`airplanes`** | 29 | 0 | 0 | 1 | 0 | %96.7 |
| **`Motorbikes`** | 0 | 30 | 0 | 0 | 0 | %100.0 |
| **`watch`** | 0 | 0 | 30 | 0 | 0 | %100.0 |
| **`bonsai`** | 0 | 0 | 3 | 27 | 0 | %90.0 |
| **`butterfly`** | 0 | 0 | 2 | 1 | 24 | %88.9 |

### `cv::ml::RTrees` — %93.88 (138/147)

| Gerçek \ Tahmin | `airplanes` | `Motorbikes` | `watch` | `bonsai` | `butterfly` | Doğruluk |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`airplanes`** | 29 | 0 | 0 | 1 | 0 | %96.7 |
| **`Motorbikes`** | 0 | 29 | 0 | 1 | 0 | %96.7 |
| **`watch`** | 2 | 0 | 28 | 0 | 0 | %93.3 |
| **`bonsai`** | 0 | 0 | 0 | 28 | 2 | %93.3 |
| **`butterfly`** | 1 | 1 | 0 | 1 | 24 | %88.9 |

### `Custom k-NN (k=1)` — %83.67 (123/147)

| Gerçek \ Tahmin | `airplanes` | `Motorbikes` | `watch` | `bonsai` | `butterfly` | Doğruluk |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`airplanes`** | 28 | 0 | 1 | 1 | 0 | %93.3 |
| **`Motorbikes`** | 0 | 30 | 0 | 0 | 0 | %100.0 |
| **`watch`** | 2 | 2 | 21 | 3 | 2 | %70.0 |
| **`bonsai`** | 0 | 2 | 2 | 26 | 0 | %86.7 |
| **`butterfly`** | 0 | 2 | 3 | 4 | 18 | %66.7 |

### `Custom k-NN (k=3)` — %78.91 (116/147)

| Gerçek \ Tahmin | `airplanes` | `Motorbikes` | `watch` | `bonsai` | `butterfly` | Doğruluk |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`airplanes`** | 27 | 0 | 1 | 2 | 0 | %90.0 |
| **`Motorbikes`** | 1 | 28 | 0 | 1 | 0 | %93.3 |
| **`watch`** | 1 | 1 | 22 | 5 | 1 | %73.3 |
| **`bonsai`** | 0 | 1 | 1 | 27 | 1 | %90.0 |
| **`butterfly`** | 0 | 4 | 6 | 5 | 12 | %44.4 |

### `Custom k-NN (k=5)` — %79.59 (117/147)

| Gerçek \ Tahmin | `airplanes` | `Motorbikes` | `watch` | `bonsai` | `butterfly` | Doğruluk |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`airplanes`** | 29 | 0 | 0 | 1 | 0 | %96.7 |
| **`Motorbikes`** | 0 | 29 | 0 | 1 | 0 | %96.7 |
| **`watch`** | 1 | 1 | 20 | 7 | 1 | %66.7 |
| **`bonsai`** | 0 | 1 | 1 | 27 | 1 | %90.0 |
| **`butterfly`** | 0 | 3 | 4 | 8 | 12 | %44.4 |

### `cv::ml::KNearest (k=1)` — %83.67 (123/147)

| Gerçek \ Tahmin | `airplanes` | `Motorbikes` | `watch` | `bonsai` | `butterfly` | Doğruluk |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`airplanes`** | 28 | 0 | 1 | 1 | 0 | %93.3 |
| **`Motorbikes`** | 0 | 30 | 0 | 0 | 0 | %100.0 |
| **`watch`** | 2 | 2 | 21 | 3 | 2 | %70.0 |
| **`bonsai`** | 0 | 2 | 2 | 26 | 0 | %86.7 |
| **`butterfly`** | 0 | 2 | 3 | 4 | 18 | %66.7 |

### `cv::ml::KNearest (k=3)` — %76.87 (113/147)

| Gerçek \ Tahmin | `airplanes` | `Motorbikes` | `watch` | `bonsai` | `butterfly` | Doğruluk |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`airplanes`** | 27 | 0 | 1 | 2 | 0 | %90.0 |
| **`Motorbikes`** | 1 | 28 | 0 | 1 | 0 | %93.3 |
| **`watch`** | 2 | 0 | 23 | 5 | 0 | %76.7 |
| **`bonsai`** | 2 | 2 | 0 | 25 | 1 | %83.3 |
| **`butterfly`** | 2 | 5 | 5 | 5 | 10 | %37.0 |

### `cv::ml::KNearest (k=5)` — %75.51 (111/147)

| Gerçek \ Tahmin | `airplanes` | `Motorbikes` | `watch` | `bonsai` | `butterfly` | Doğruluk |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`airplanes`** | 29 | 0 | 0 | 1 | 0 | %96.7 |
| **`Motorbikes`** | 1 | 28 | 0 | 1 | 0 | %93.3 |
| **`watch`** | 1 | 1 | 20 | 7 | 1 | %66.7 |
| **`bonsai`** | 1 | 1 | 4 | 23 | 1 | %76.7 |
| **`butterfly`** | 1 | 4 | 4 | 7 | 11 | %40.7 |

---

## 3. En İyi Model (`cv::ml::SVM (LINEAR)`) Öznitelik Karşılaştırması

Her öznitelik alt kümesi satır bazında yeniden L2-normalize edilerek `cv::ml::SVM (LINEAR)` modeli `trainAuto` ile yeniden eğitilmiştir:

| Öznitelik Kümesi | Boyut | Seçilen `C` | Doğru / Toplam | Doğruluk | Yorum |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Yalnız Renk | 96 | `0.500` | 73 / 147 | %49.66 | En zayıf; aydınlatma ve arka plan rengine duyarlı |
| Yalnız LBP | 256 | `312.500` | 113 / 147 | %76.87 | Renkten `+27.21` puan yüksek; doku bilgisini yakalıyor |
| Yalnız HoG | 1764 | `2.500` | 138 / 147 | %93.88 | Şekil/silüet sayesinde ana taşıyıcı öznitelik |
| **Hepsi Birlikte** | **2116** | `62.500` | **141 / 147** | **%95.92** | Yalnız HoG'a göre **`+3` doğru (`+2.04` puan)** katkı |

---

## 4. Yanlış Sınıflandırılan 6 Örnek ve Olası Hata Nedenleri

Doğrusal SVM modelinin test kümesindeki **toplam 6 hatasının tamamı** aşağıda listelenmiştir:

![Yanlış Sınıflandırılan 6 Örnek](output_images/yanlis_siniflandirilan_ornekler.jpg)

| # | Test İndeksi | Dosya | Gerçek → Tahmin | Hatanın Olası Nedeni |
| :-: | :-: | :--- | :--- | :--- |
| 1 | `Test[1]` | `airplanes/image_0461.jpg` | `airplanes` → `bonsai` | Gökyüzü yerine yoğun yeşil çim ve ağaç arka planı, sönük ışık, sol kenarda kesilen kuyruk ve ikinci uçak ucu nedeniyle renk/LBP dokusu `bonsai` sınıfına yaklaşmış, klasik uçak HoG silüeti zayıflamış olabilir. |
| 2 | `Test[99]` | `bonsai/image_0043.jpg` | `bonsai` → `watch` | Düşük doygunluklu ağacın beyaza açılan oval bir vinyet içine alınmış olması, beyaz arka planlı yuvarlak kadranlı `watch` görsellerine benzer kenar ve doku dağılımı üretmiş olabilir. |
| 3 | `Test[131]` | `butterfly/image_0056.jpg` | `butterfly` → `bonsai` | Koyu dış kanatların karanlık yeşil yosun/yaprak arka planına karışması (ve sağ alttaki ikinci bulanık bölge), renk ve LBP özniteliklerini `bonsai` yönüne kaydırıp kanat konturunu zayıflatmış olabilir. |
| 4 | `Test[107]` | `bonsai/image_0067.jpg` | `bonsai` → `watch` | Parlak beyaz arka plan, belirgin mavi dikdörtgen saksı, seyrek yapraklar ve `128×128` boyutlandırmadaki en-boy oranı değişimi, stüdyo çekimli `watch` görsellerine yakın keskin kenar hatları oluşturmuş olabilir. |
| 5 | `Test[119]` | `bonsai/image_0022.jpg` | `bonsai` → `airplanes` | Yan yana iki ince bonsai arkasındaki Japon paravanının (*shoji*) güçlü yatay ve dikey ızgara çizgileri, seyrek dallardan daha baskın yatay HoG gradyanları üreterek modeli `airplanes` sınıfına kaydırmış olabilir. |
| 6 | `Test[132]` | `butterfly/image_0019.jpg` | `butterfly` → `watch` | Doğal fotoğraf yerine krem/beyaz fonda kare çerçeveli ve etiketli bir çizim/müze örneği olması ile alt kanatlardaki yuvarlak göz lekeleri, dairesel kadranlı `watch` örüntüsüne benzetilmiş olabilir. |

---

## Yeniden Çalıştırma (macOS / OpenCV 5)

```zsh
cd ~/Desktop/Goruntu_Isleme_Projeleri/Hafta_14/Proje_14.5
clang++ -std=c++17 -O2 main.cpp -o main \
    -I"/opt/homebrew/Cellar/opencv/5.0.0_12/include/opencv5" \
    -L"/opt/homebrew/lib" \
    -lopencv_core -lopencv_imgproc -lopencv_imgcodecs -lopencv_ml && ./main
rm -f main
```

Üretilen metin raporu: `results/degerlendirme_raporu.txt`
