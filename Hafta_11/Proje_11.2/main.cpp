#include <iostream>
#include <climits>
#include <cmath>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;

// Kendi Stereo Block Matching (SAD) fonksiyonumuz
Mat customStereoBM(const Mat& leftImg, const Mat& rightImg, int blockSize, int maxDisparity) {
    int rows = leftImg.rows;
    int cols = leftImg.cols;
    int half = blockSize / 2;

    // Çıktı fark haritası (Disparity Map)
    Mat disparityMap = Mat::zeros(rows, cols, CV_8UC1);

    // Kenar taşmalarını önlemek için half'tan başlayıp rows - half'a kadar gez
    for (int r = half; r < rows - half; ++r) {
        for (int c = half; c < cols - half; ++c) {
            int minSAD = INT_MAX;
            int bestDisparity = 0;

            // Sağ görüntüde aynı satır (epipolar line) boyunca sola doğru tara
            for (int d = 0; d < maxDisparity; ++d) {
                // Sağ görüntüde bloğun sol kenarı dışarı taşıyorsa dur
                if (c - d - half < 0) {
                    break;
                }

                int sad = 0;
                // blockSize x blockSize penceresi içinde SAD hesapla
                for (int dr = -half; dr <= half; ++dr) {
                    for (int dc = -half; dc <= half; ++dc) {
                        int leftVal  = leftImg.at<uchar>(r + dr, c + dc);
                        int rightVal = rightImg.at<uchar>(r + dr, c - d + dc);
                        sad += abs(leftVal - rightVal);
                    }
                }

                // Daha iyi (küçük maliyetli) bir eşleşme bulunduysa güncelle
                if (sad < minSAD) {
                    minSAD = sad;
                    bestDisparity = d;
                }
            }

            // Disparity değerini [0, 255] aralığına ölçekleyerek (normalize) kaydet
            disparityMap.at<uchar>(r, c) = static_cast<uchar>((bestDisparity * 255) / maxDisparity);
        }
    }

    return disparityMap;
}

int main() {
    // 1. Sol ve sağ görüntüleri gri tonlamalı (grayscale) olarak oku
    Mat leftImg  = imread("input_images/left.jpg", IMREAD_GRAYSCALE);
    Mat rightImg = imread("input_images/right.jpg", IMREAD_GRAYSCALE);

    if (leftImg.empty() || rightImg.empty()) {
        cout << "Sol veya sag goruntu okunamadi!" << endl;
        return -1;
    }

    // Manuel 5 iç içe döngünün hızlı çalışması için büyük görselleri yarı boyuta küçült
    if (leftImg.cols > 600) {
        resize(leftImg, leftImg, Size(), 0.5, 0.5);
        resize(rightImg, rightImg, Size(), 0.5, 0.5);
    }

    // 2. Parametreler (blockSize tek sayı olmalıdır)
    int blockSize = 9;
    int maxDisparity = 64;

    cout << "Blok eslestirme hesaplaniyor, lutfen bekleyin..." << endl;
    Mat disparity = customStereoBM(leftImg, rightImg, blockSize, maxDisparity);

    // 3. Sonucu kaydet
    imwrite("output_images/hafta11_gorev2_disparity.jpg", disparity);
    cout << "Islem tamamlandi! Cikti output_images/hafta11_gorev2_disparity.jpg olarak kaydedildi." << endl;

    return 0;
}