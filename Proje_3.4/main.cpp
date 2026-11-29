#include <iostream>
#include <opencv2/opencv.hpp>
#include <cstdlib>
#include <ctime>

using namespace std;
using namespace cv;

// Resmi test edebilmek için rastgele Tuz-Biber gürültüsü ekleyen fonksiyon
void gurultuEkle(Mat& resim, double oran) {
    int bozulacakPikselSayisi = (resim.rows * resim.cols) * oran;
    for (int i = 0; i < bozulacakPikselSayisi; ++i) {
        int r = rand() % resim.rows;
        int c = rand() % resim.cols;
        resim.at<uchar>(r, c) = (rand() % 2 == 0) ? 0 : 255;
    }
}

int main() {
    srand(time(0));
    
    // 1. Resmi gri tonlamalı olarak oku
    string imgPath = "input_images/g_i_image2.jpg";
    Mat orjinal = imread(imgPath, IMREAD_GRAYSCALE);
    if (orjinal.empty()) {
        cout << "Goruntu okunamadi!" << endl;
        return -1;
    }

    // 2. Resmin kopyasını al ve %5 oranında gürültü ekle
    Mat gurultulu = orjinal.clone();
    gurultuEkle(gurultulu, 0.05); 

    // 3. Çıktı için orijinalle aynı boyutta, içi tamamen siyah (0) yeni bir matris oluştur
    Mat filtrelenmis = Mat::zeros(gurultulu.size(), gurultulu.type());

    // --- 4. MANUEL KONVOLÜSYON İŞLEMİ (3x3 Ortalama Filtresi) ---
    // Resmin sınırlarından dışarı taşmamak için döngüyü 0'dan değil 1'den başlatıyoruz
    // ve son satır/sütundan bir piksel önce (rows-1, cols-1) bitiriyoruz.
    for (int r = 1; r < gurultulu.rows - 1; r++) {
        for (int c = 1; c < gurultulu.cols - 1; c++) {
            
            int toplam = 0;
            
            // 3x3'lük Maskeyi (Kernel) gezdiren iç döngüler
            // i ve j değerleri -1, 0, 1 olarak değişir.
            for (int i = -1; i <= 1; i++) {
                for (int j = -1; j <= 1; j++) {
                    // Komşu pikselin değerini al ve toplama ekle
                    toplam += gurultulu.at<uchar>(r + i, c + j);
                }
            }
            
            // Konvolüsyon sonucunu hesapla: Toplamı 9'a bölerek ortalamayı bul (3x3 = 9 piksel)
            // Çıkan sonucu yeni resmin merkez pikseline yaz
            filtrelenmis.at<uchar>(r, c) = (uchar)(toplam / 9);
        }
    }

    // 5. Görselleştirme (Orijinal | Gürültülü | Filtrelenmiş)
    Mat tablo;
    hconcat(vector<Mat>{orjinal, gurultulu, filtrelenmis}, tablo);
    
    // Etiket ekleme işlemleri (Görselin ne olduğunu anlamak için)
    Mat renkliTablo;
    cvtColor(tablo, renkliTablo, COLOR_GRAY2BGR);
    putText(renkliTablo, "Orijinal", Point(10, 30), FONT_HERSHEY_SIMPLEX, 0.8, Scalar(0,0,255), 2);
    putText(renkliTablo, "Gurultulu", Point(orjinal.cols + 10, 30), FONT_HERSHEY_SIMPLEX, 0.8, Scalar(0,0,255), 2);
    putText(renkliTablo, "3x3 Ortalama Filtresi", Point(orjinal.cols * 2 + 10, 30), FONT_HERSHEY_SIMPLEX, 0.8, Scalar(0,0,255), 2);

    imwrite("output_images/hafta3_konvolusyon_ortalama.jpg", renkliTablo);
    cout << "Konvolusyon islemi tamamlandi. Gorsel kaydedildi." << endl;

    return 0;
}