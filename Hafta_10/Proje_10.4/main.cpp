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
// 1. AŞAMA: BAŞLANGIÇ MALİYET HACMİ (3D COST VOLUME - BLOCK SAD)
// Boyut: rows x cols x numDisparities (Düzleştirilmiş 1D vektörde tutulur)
// =========================================================================
vector<int> computeInitialCostVolume(const Mat& leftGray, const Mat& rightGray,
                                     int numDisparities, int blockSize) {
    int rows = leftGray.rows;
    int cols = leftGray.cols;
    int halfBlock = blockSize / 2;
    int maxSingleSad = blockSize * blockSize * 255;

    vector<int> costVolume(static_cast<size_t>(rows) * cols * numDisparities, maxSingleSad);

    for (int y = halfBlock; y < rows - halfBlock; ++y) {
        for (int x = halfBlock; x < cols - halfBlock; ++x) {
            size_t baseIdx = (static_cast<size_t>(y) * cols + x) * numDisparities;

            for (int d = 0; d < numDisparities; ++d) {
                if (x - d - halfBlock < 0) {
                    costVolume[baseIdx + d] = maxSingleSad;
                    continue;
                }

                int sad = 0;
                for (int wy = -halfBlock; wy <= halfBlock; ++wy) {
                    const uchar* leftPtr  = leftGray.ptr<uchar>(y + wy);
                    const uchar* rightPtr = rightGray.ptr<uchar>(y + wy);

                    for (int wx = -halfBlock; wx <= halfBlock; ++wx) {
                        int diff = static_cast<int>(leftPtr[x + wx]) - static_cast<int>(rightPtr[x + wx - d]);
                        sad += (diff >= 0) ? diff : -diff;
                    }
                }
                costVolume[baseIdx + d] = sad;
            }
        }
    }

    return costVolume;
}

// =========================================================================
// 2. & 3. AŞAMA: 8 YÖNLÜ DİNAMİK PROGRAMLAMA YOL BİRLEŞTİRME (SGBM / SGBC)
// Smoothness parametreleri: P1 (1 piksel eğim cezası), P2 (kenar sıçrama cezası)
// =========================================================================
Mat runCustomSGBM(const Mat& leftGray, const Mat& rightGray,
                  int numDisparities, int blockSize, int P1, int P2, int uniquenessRatio = 10) {
    int rows = leftGray.rows;
    int cols = leftGray.cols;
    int halfBlock = blockSize / 2;

    // 1. Başlangıç maliyet hacmini hesapla: C(y, x, d)
    vector<int> costVol = computeInitialCostVolume(leftGray, rightGray, numDisparities, blockSize);

    // 8 yönden toplanan toplam maliyet hacmi: S(y, x, d)
    vector<int> aggCostVol(costVol.size(), 0);

    // 8 tarama yönü: Sağ, Sol, Aşağı, Yukarı ve 4 Çapraz
    const int stepR[8] = {0,  0, 1, -1, 1, -1,  1, -1};
    const int stepC[8] = {1, -1, 0,  0, 1, -1, -1,  1};

    vector<int> prevL(numDisparities, 0);
    vector<int> currL(numDisparities, 0);

    // Her bir yön (r = 0..7) için dinamik programlama yol maliyeti L_r(p, d) hesapla
    for (int dir = 0; dir < 8; ++dir) {
        int dr = stepR[dir];
        int dc = stepC[dir];

        for (int startR = 0; startR < rows; ++startR) {
            for (int startC = 0; startC < cols; ++startC) {
                // Yalnızca tarama çizgisinin başlangıç sınırındaki piksellerden başla
                int prevStartR = startR - dr;
                int prevStartC = startC - dc;
                if (prevStartR >= 0 && prevStartR < rows && prevStartC >= 0 && prevStartC < cols) {
                    continue;
                }

                int curR = startR;
                int curC = startC;
                bool isFirstPixel = true;

                while (curR >= 0 && curR < rows && curC >= 0 && curC < cols) {
                    size_t baseIdx = (static_cast<size_t>(curR) * cols + curC) * numDisparities;

                    if (isFirstPixel) {
                        for (int d = 0; d < numDisparities; ++d) {
                            prevL[d] = costVol[baseIdx + d];
                            aggCostVol[baseIdx + d] += prevL[d];
                        }
                        isFirstPixel = false;
                    } else {
                        // Önceki pikseldeki en düşük yol maliyetini bul: min_k L_r(p - r, k)
                        int minPrevL = INT_MAX;
                        for (int k = 0; k < numDisparities; ++k) {
                            if (prevL[k] < minPrevL) {
                                minPrevL = prevL[k];
                            }
                        }

                        // Smoothness (P1 ve P2) cezaları ile yeni yol maliyetini güncelle
                        for (int d = 0; d < numDisparities; ++d) {
                            int costSame   = prevL[d];
                            int costMinus1 = (d > 0) ? (prevL[d - 1] + P1) : INT_MAX;
                            int costPlus1  = (d < numDisparities - 1) ? (prevL[d + 1] + P1) : INT_MAX;
                            int costJump   = minPrevL + P2;

                            int bestPrev = min({costSame, costMinus1, costPlus1, costJump});
                            currL[d] = costVol[baseIdx + d] + bestPrev - minPrevL;
                            aggCostVol[baseIdx + d] += currL[d];
                        }

                        prevL.swap(currL);
                    }

                    curR += dr;
                    curC += dc;
                }
            }
        }
    }

    // 4. AŞAMA: Winner-Takes-All (WTA) ile en düşük toplam maliyetli disparity seçimi
    Mat rawDisparity = Mat::zeros(rows, cols, CV_8UC1);

    for (int y = halfBlock; y < rows - halfBlock; ++y) {
        uchar* dispRow = rawDisparity.ptr<uchar>(y);

        for (int x = halfBlock; x < cols - halfBlock; ++x) {
            int maxSearchD = min(numDisparities - 1, x - halfBlock);
            if (maxSearchD <= 1) continue;

            size_t baseIdx = (static_cast<size_t>(y) * cols + x) * numDisparities;

            int minTotalCost = INT_MAX;
            int bestD = 0;
            for (int d = 0; d <= maxSearchD; ++d) {
                if (aggCostVol[baseIdx + d] < minTotalCost) {
                    minTotalCost = aggCostVol[baseIdx + d];
                    bestD = d;
                }
            }

            // Uniqueness (Tekillik) kontrolü
            int secondMinCost = INT_MAX;
            for (int d = 0; d <= maxSearchD; ++d) {
                if (abs(d - bestD) > 1 && aggCostVol[baseIdx + d] < secondMinCost) {
                    secondMinCost = aggCostVol[baseIdx + d];
                }
            }

            int margin = (minTotalCost * uniquenessRatio) / 100;
            if (secondMinCost != INT_MAX && secondMinCost > minTotalCost + margin) {
                dispRow[x] = static_cast<uchar>(bestD);
            } else {
                dispRow[x] = 0;
            }
        }
    }

    return rawDisparity;
}

// Disparity matrisini 0-255 aralığına ölçekleyip renklendiren yardımcı fonksiyon
Mat colorizeDisparity(const Mat& rawDisp, int numDisparities, Mat& outGray) {
    outGray = Mat::zeros(rawDisp.size(), CV_8UC1);
    for (int r = 0; r < rawDisp.rows; ++r) {
        for (int c = 0; c < rawDisp.cols; ++c) {
            uchar d = rawDisp.at<uchar>(r, c);
            if (d > 0) {
                int scaled = static_cast<int>((static_cast<double>(d) / (numDisparities - 1)) * 255.0);
                outGray.at<uchar>(r, c) = static_cast<uchar>(min(255, max(0, scaled)));
            }
        }
    }
    Mat colored;
    applyColorMap(outGray, colored, COLORMAP_JET);
    return colored;
}

int main() {
    // 1. Sol ve sağ stereo görüntü çiftini oku
    Mat leftGray  = imread("input_images/left.jpg", IMREAD_GRAYSCALE);
    Mat rightGray = imread("input_images/right.jpg", IMREAD_GRAYSCALE);

    if (leftGray.empty() || rightGray.empty()) {
        cout << "Hata: left.jpg veya right.jpg okunamadi!" << endl;
        return -1;
    }

    int numDisparities = 64;
    int blockSize      = 5;

    cout << "Manuel SGBM / SGBC (8 Yonlu Dinamik Programlama) calisiyor..." << endl;

    // Test A: Düşük Smoothness parametresi (P1 = 20, P2 = 80) -> Gürültüye açık
    Mat grayLowSmooth;
    Mat dispLowSmooth = runCustomSGBM(leftGray, rightGray, numDisparities, blockSize, 20, 80, 8);
    Mat colorLowSmooth = colorizeDisparity(dispLowSmooth, numDisparities, grayLowSmooth);

    // Test B: İdeal Smoothness parametresi (P1 = 8*B^2 = 200, P2 = 32*B^2 = 800)
    int P1 = 8  * blockSize * blockSize;
    int P2 = 32 * blockSize * blockSize;

    auto t1 = chrono::high_resolution_clock::now();
    Mat dispOptimal = runCustomSGBM(leftGray, rightGray, numDisparities, blockSize, P1, P2, 8);
    auto t2 = chrono::high_resolution_clock::now();
    double elapsedMs = chrono::duration<double, milli>(t2 - t1).count();

    Mat grayOptimal;
    Mat colorOptimal = colorizeDisparity(dispOptimal, numDisparities, grayOptimal);

    // Geçerli piksel oranını hesapla
    long long validCount = 0;
    long long totalPixels = static_cast<long long>(dispOptimal.rows) * dispOptimal.cols;
    for (int r = 0; r < dispOptimal.rows; ++r) {
        for (int c = 0; c < dispOptimal.cols; ++c) {
            if (dispOptimal.at<uchar>(r, c) > 0) validCount++;
        }
    }

    // Çıktıları kaydet
    imwrite("output_images/1_sgbm_dusuk_smoothness.jpg", colorLowSmooth);
    imwrite("output_images/2_sgbm_ideal_gray.jpg", grayOptimal);
    imwrite("output_images/3_sgbm_ideal_color.jpg", colorOptimal);

    Mat comparison;
    hconcat(vector<Mat>{colorLowSmooth, colorOptimal}, comparison);
    imwrite("output_images/4_smoothness_etkisi_karsilastirma.jpg", comparison);

    cout << "=====================================================================" << endl;
    cout << "MANUEL SGBM / SGBC (8 YONLU YOL BIRLESTIRME) SONUC RAPORU" << endl;
    cout << "=====================================================================" << endl;
    cout << "Goruntu Boyutu          : " << leftGray.cols << " x " << leftGray.rows << endl;
    cout << "Blok Boyutu / Disparity : " << blockSize << "x" << blockSize << " / 0-" << (numDisparities - 1) << " px" << endl;
    cout << "Smoothness Cezalari     : P1 = " << P1 << ", P2 = " << P2 << endl;
    cout << fixed << setprecision(2);
    cout << "Calisma Suresi          : " << elapsedMs << " ms" << endl;
    cout << "Gecerli Piksel Orani    : %" << (100.0 * validCount / totalPixels) << endl;
    cout << "=====================================================================" << endl;
    cout << "Ciktilar output_images klasorune kaydedildi." << endl;

    return 0;
}