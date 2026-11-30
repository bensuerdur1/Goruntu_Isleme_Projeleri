#include <iostream>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;

int main() {
    // 1. Görüntüyü gri tonlamalı (grayscale) olarak oku
    Mat img = imread("input_images/images5.jpg", IMREAD_GRAYSCALE);
    if (img.empty()) {
        cout << "Goruntu okunamadi!" << endl;
        return -1;
    }

    // Komşuluk boyutu (n x n) - tek sayı olmalı (örneğin 3, 5, 7)
    int n = 5;
    int half = n / 2;

    // Çıktı matrisi (sele ID'lerini tutacak)
    Mat binIdImage = Mat::zeros(img.size(), CV_8UC1);

    // 2. Her pikselin n x n komşuluğu için 8-seleli (8-bin) histogram oluştur
    for (int r = 0; r < img.rows; ++r) {
        for (int c = 0; c < img.cols; ++c) {
            int hist[8] = {0};

            // n x n komşuluk penceresini gez
            for (int dr = -half; dr <= half; ++dr) {
                for (int dc = -half; dc <= half; ++dc) {
                    int nr = r + dr;
                    int nc = c + dc;

                    // Görüntü sınırları içinde kalma kontrolü
                    if (nr >= 0 && nr < img.rows && nc >= 0 && nc < img.cols) {
                        uchar val = img.at<uchar>(nr, nc);
                        int binIndex = val / 32; // 0-255 aralığını 8 seleye (0..7) böler
                        hist[binIndex]++;
                    }
                }
            }

            // 3. Histogramdaki en yüksek değerli sele ID'sini (0..7) bul
            int maxCount = -1;
            int bestBin = 0;
            for (int b = 0; b < 8; ++b) {
                if (hist[b] > maxCount) {
                    maxCount = hist[b];
                    bestBin = b;
                }
            }

            binIdImage.at<uchar>(r, c) = static_cast<uchar>(bestBin);
        }
    }

    // 4. Çıktı resmin parlaklığını 32 ile çarp ve kaydet
    Mat outputImage = binIdImage * 32;
    imwrite("output_images/hafta11_gorev1.jpg", outputImage);

    cout << "Islem tamamlandi! Cikti output_images/hafta11_gorev1.jpg olarak kaydedildi." << endl;
    return 0;
}