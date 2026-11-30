#include <iostream>
#include <vector>
#include <algorithm> // std::sort (sıralama) işlemi için
#include <opencv2/opencv.hpp>
#include <cstdlib>
#include <ctime>

using namespace std;
using namespace cv;

// Rastgele Tuz-Biber (Salt & Pepper) gürültüsü ekleyen fonksiyon
void tuzBiberEkle(Mat& resim, double oran) {
    int bozulacakSayi = (resim.rows * resim.cols) * oran;
    for (int i = 0; i < bozulacakSayi; ++i) {
        int r = rand() % resim.rows;
        int c = rand() % resim.cols;
        resim.at<uchar>(r, c) = (rand() % 2 == 0) ? 0 : 255;
    }
}

int main() {
    srand(time(0));
    
    // 1. Görüntüyü gri tonlamalı oku
    Mat orjinal = imread("input_images/g_i_image2.jpg", IMREAD_GRAYSCALE);
    if (orjinal.empty()) return -1;

    // 2. Gürültülü resmi oluştur (%10 oranında tuz-biber)
    Mat gurultulu = orjinal.clone();
    tuzBiberEkle(gurultulu, 0.10);

    // --- 3. HAZIR FONKSİYON İLE MEDYAN FİLTRE (OpenCV) ---
    Mat cvMedyan;
    // 5 parametresi, filtrenin 5x5 boyutunda olacağını belirtir
    medianBlur(gurultulu, cvMedyan, 5);

    // --- 4. MANUEL 5x5 MEDYAN FİLTRE (Kendimiz Yazıyoruz) ---
    Mat manuelMedyan = Mat::zeros(gurultulu.size(), gurultulu.type());

    // 5x5 filtre için kenarlardan 2'şer piksel boşluk bırakmalıyız (Out of bounds hatasını önlemek için)
    // -2, -1, 0, 1, 2 şeklinde merkezden 2 birim uzağa gideceğiz.
    for (int r = 2; r < gurultulu.rows - 2; r++) {
        for (int c = 2; c < gurultulu.cols - 2; c++) {
            
            // 5x5 = 25 adet komşu pikseli tutacağımız liste
            vector<uchar> komsular;
            
            // 5x5 maskeyi (kernel) piksel etrafında gezdir
            for (int i = -2; i <= 2; i++) {
                for (int j = -2; j <= 2; j++) {
                    komsular.push_back(gurultulu.at<uchar>(r + i, c + j)); // Komşuyu listeye ekle
                }
            }
            
            // Listeyi küçükten büyüğe sırala
            sort(komsular.begin(), komsular.end());
            
            // 25 elemanlı (0-24 indeksli) sıralı listenin tam ortasındaki (12. indeks) elemanı al
            manuelMedyan.at<uchar>(r, c) = komsular[12];
        }
    }

    // 5. Görselleştirme (Gürültülü | OpenCV Medyan | Manuel Medyan)
    Mat tablo;
    hconcat(vector<Mat>{gurultulu, cvMedyan, manuelMedyan}, tablo);
    
    Mat renkliTablo;
    cvtColor(tablo, renkliTablo, COLOR_GRAY2BGR);
    putText(renkliTablo, "1. Gurultulu", Point(10, 30), FONT_HERSHEY_SIMPLEX, 0.8, Scalar(0,0,255), 2);
    putText(renkliTablo, "2. OpenCV 5x5 Medyan", Point(orjinal.cols + 10, 30), FONT_HERSHEY_SIMPLEX, 0.8, Scalar(0,0,255), 2);
    putText(renkliTablo, "3. Manuel 5x5 Medyan", Point(orjinal.cols * 2 + 10, 30), FONT_HERSHEY_SIMPLEX, 0.8, Scalar(0,0,255), 2);

    imwrite("output_images/hafta3_medyan_filtre.jpg", renkliTablo);
    cout << "5x5 Medyan filtre islemleri tamamlandi ve kaydedildi." << endl;

    return 0;
}