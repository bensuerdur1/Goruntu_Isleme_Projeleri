#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <climits>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;

// =========================================================================
// KENDİ YAZDIĞIMIZ BLOK EŞLEŞTİRME (BLOCK MATCHING) FONKSİYONU
// =========================================================================
Mat customBlockMatching(const Mat& leftGray, const Mat& rightGray,
                        int numDisparities = 80, int blockSize = 11, int uniquenessRatio = 10) {
    int rows = leftGray.rows;
    int cols = leftGray.cols;
    int halfBlock = blockSize / 2;

    // Ham disparity (piksel kayma) değerlerini tutacak tek kanallı matris
    Mat rawDisparity = Mat::zeros(rows, cols, CV_8UC1);

    // Her piksel için aday disparity maliyetlerini (SAD) saklayacak geçici dizi
    vector<int> sadCosts(numDisparities, INT_MAX);

    for (int y = halfBlock; y < rows - halfBlock; ++y) {
        uchar* dispRowPtr = rawDisparity.ptr<uchar>(y);

        for (int x = halfBlock; x < cols - halfBlock; ++x) {
            // Sol kenarda görüntü dışına taşmamak için maksimum arama mesafesini sınırla
            int maxSearchD = min(numDisparities - 1, x - halfBlock);
            if (maxSearchD <= 1) continue;

            int minSAD = INT_MAX;
            int bestD = 0;

            // 1. AŞAMA: Epipolar çizgi (aynı y satırı) boyunca d = [0, maxSearchD] için SAD hesapla
            for (int d = 0; d <= maxSearchD; ++d) {
                int currentSAD = 0;

                for (int wy = -halfBlock; wy <= halfBlock; ++wy) {
                    const uchar* leftPtr  = leftGray.ptr<uchar>(y + wy);
                    const uchar* rightPtr = rightGray.ptr<uchar>(y + wy);

                    for (int wx = -halfBlock; wx <= halfBlock; ++wx) {
                        int diff = static_cast<int>(leftPtr[x + wx]) - static_cast<int>(rightPtr[x + wx - d]);
                        currentSAD += (diff >= 0) ? diff : -diff;
                    }
                }

                sadCosts[d] = currentSAD;

                if (currentSAD < minSAD) {
                    minSAD = currentSAD;
                    bestD = d;
                }
            }

            // 2. AŞAMA: Uniqueness (Tekillik) Kontrolü
            // Düz/dokusuz yüzeylerdeki sahte eşleşmeleri elemek için bestD dışındaki en düşük SAD'ı bul
            int secondMinSAD = INT_MAX;
            for (int d = 0; d <= maxSearchD; ++d) {
                if (abs(d - bestD) > 1 && sadCosts[d] < secondMinSAD) {
                    secondMinSAD = sadCosts[d];
                }
            }

            // En iyi eşleşme, ikinci en iyi eşleşmeden yeterince belirgin biçimde düşükse kabul et
            int margin = (minSAD * uniquenessRatio) / 100;
            if (secondMinSAD != INT_MAX && secondMinSAD > minSAD + margin) {
                dispRowPtr[x] = static_cast<uchar>(bestD);
            } else {
                dispRowPtr[x] = 0; // Belirsiz veya dokusuz bölge
            }
        }
    }

    return rawDisparity;
}

int main() {
    // 1. Sol ve sağ stereo görüntü çiftini gri tonlamalı olarak oku
    Mat leftGray  = imread("input_images/left.jpg", IMREAD_GRAYSCALE);
    Mat rightGray = imread("input_images/right.jpg", IMREAD_GRAYSCALE);

    if (leftGray.empty() || rightGray.empty()) {
        cout << "Hata: left.jpg veya right.jpg okunamadi!" << endl;
        return -1;
    }

    if (leftGray.size() != rightGray.size()) {
        cout << "Hata: Sol ve sag goruntu boyutlari eslesmiyor!" << endl;
        return -1;
    }

    // 2. Blok eşleştirme parametreleri
    int numDisparities  = 80; // Maksimum yatay piksel kayma aralığı
    int blockSize       = 11; // 11x11 eşleştirme penceresi (tek sayı)
    int uniquenessRatio = 10; // %10 tekillik eşiği

    cout << "Manuel Blok Eslestirme (SAD) calisiyor, lutfen bekleyin..." << endl;

    auto tStart = chrono::high_resolution_clock::now();
    Mat rawDisp = customBlockMatching(leftGray, rightGray, numDisparities, blockSize, uniquenessRatio);
    auto tEnd = chrono::high_resolution_clock::now();
    double elapsedMs = chrono::duration<double, milli>(tEnd - tStart).count();

    // 3. Görselleştirme için 0-255 aralığına ölçekle ve renk haritası uygula
    Mat dispNormalized = Mat::zeros(rawDisp.size(), CV_8UC1);
    long long validPixels = 0;
    double sumDisp = 0.0;
    int maxFoundDisp = 0;

    for (int r = 0; r < rawDisp.rows; ++r) {
        for (int c = 0; c < rawDisp.cols; ++c) {
            uchar d = rawDisp.at<uchar>(r, c);
            if (d > 0) {
                validPixels++;
                sumDisp += d;
                if (d > maxFoundDisp) maxFoundDisp = d;

                int scaled = static_cast<int>((static_cast<double>(d) / (numDisparities - 1)) * 255.0);
                dispNormalized.at<uchar>(r, c) = static_cast<uchar>(min(255, max(0, scaled)));
            }
        }
    }

    Mat dispColored;
    applyColorMap(dispNormalized, dispColored, COLORMAP_JET);

    // 4. Çıktıları kaydet
    imwrite("output_images/1_custom_bm_gray.jpg", dispNormalized);
    imwrite("output_images/2_custom_bm_color.jpg", dispColored);

    Mat leftColor = imread("input_images/left.jpg", IMREAD_COLOR);
    if (!leftColor.empty()) {
        Mat comparison;
        hconcat(vector<Mat>{leftColor, dispColored}, comparison);
        imwrite("output_images/3_sol_goruntu_ve_fark_haritasi.jpg", comparison);
    }

    // 5. Sayısal özet raporu
    long long totalPixels = static_cast<long long>(rawDisp.rows) * rawDisp.cols;
    double validPercent = (100.0 * validPixels) / totalPixels;
    double meanDisp = (validPixels > 0) ? (sumDisp / validPixels) : 0.0;

    cout << "=====================================================================" << endl;
    cout << "MANUEL BLOK ESLESTIRME (CUSTOM BLOCK MATCHING) RAPORU" << endl;
    cout << "=====================================================================" << endl;
    cout << "Goruntu Boyutu       : " << rawDisp.cols << " x " << rawDisp.rows << endl;
    cout << "Blok Boyutu (Window) : " << blockSize << " x " << blockSize << endl;
    cout << "Arama Araligi (Disp) : 0 - " << (numDisparities - 1) << " px" << endl;
    cout << fixed << setprecision(2);
    cout << "Calisma Suresi       : " << elapsedMs << " ms" << endl;
    cout << "Gecerli Piksel Orani : %" << validPercent << " (" << validPixels << " / " << totalPixels << ")" << endl;
    cout << "Maksimum Kayma       : " << maxFoundDisp << " px" << endl;
    cout << "Ortalama Kayma       : " << meanDisp << " px" << endl;
    cout << "=====================================================================" << endl;
    cout << "Ciktilar output_images klasorune kaydedildi." << endl;

    return 0;
}