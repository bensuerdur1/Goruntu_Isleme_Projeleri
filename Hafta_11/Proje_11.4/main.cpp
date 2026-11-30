#include <iostream>
#include <vector>
#include <algorithm>
#include <climits>
#include <cmath>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;

// 1. ADIM: Maliyet Hacmi (Cost Volume) Hesaplama - SAD tabanlı
// costVolume[r][c][d] -> (r, c) pikselinin d kayması için eşleşme maliyeti
vector<vector<vector<int>>> computeCostVolume(const Mat& leftImg, const Mat& rightImg,
                                              int blockSize, int maxDisparity) {
    int rows = leftImg.rows;
    int cols = leftImg.cols;
    int half = blockSize / 2;

    vector<vector<vector<int>>> cost(rows, vector<vector<int>>(cols, vector<int>(maxDisparity, 0)));

    for (int r = half; r < rows - half; ++r) {
        for (int c = half; c < cols - half; ++c) {
            for (int d = 0; d < maxDisparity; ++d) {
                if (c - d - half < 0) {
                    cost[r][c][d] = 255 * blockSize * blockSize; // Geçersiz bölge için yüksek maliyet
                    continue;
                }
                int sad = 0;
                for (int dr = -half; dr <= half; ++dr) {
                    for (int dc = -half; dc <= half; ++dc) {
                        sad += abs(static_cast<int>(leftImg.at<uchar>(r + dr, c + dc)) -
                                   static_cast<int>(rightImg.at<uchar>(r + dr, c - d + dc)));
                    }
                }
                cost[r][c][d] = sad;
            }
        }
    }
    return cost;
}

// 2. ADIM: Tek Bir Yön Boyunca Dinamik Programlama ile Maliyet Toplama (Cost Aggregation)
void aggregatePath(const vector<vector<vector<int>>>& cost,
                   vector<vector<vector<int>>>& totalCost,
                   int rows, int cols, int maxDisparity,
                   int dr, int dc, int P1, int P2) {
    // Bu yön için geçici L matrisi
    vector<vector<vector<int>>> L(rows, vector<vector<int>>(cols, vector<int>(maxDisparity, 0)));

    // Yöne göre tarama başlangıç ve bitiş sınırlarını belirle
    int rStart = (dr > 0) ? 0 : rows - 1;
    int rEnd   = (dr > 0) ? rows : -1;
    int rStep  = (dr > 0) ? 1 : -1;

    int cStart = (dc > 0) ? 0 : cols - 1;
    int cEnd   = (dc > 0) ? cols : -1;
    int cStep  = (dc > 0) ? 1 : -1;

    for (int r = rStart; r != rEnd; r += rStep) {
        for (int c = cStart; c != cEnd; c += cStep) {
            int pr = r - dr; // Önceki piksel satırı
            int pc = c - dc; // Önceki piksel sütunu

            // Eğer ilk pikseldeysek (önceki piksel sınır dışındaysa) doğrudan başlangıç maliyetini al
            if (pr < 0 || pr >= rows || pc < 0 || pc >= cols) {
                for (int d = 0; d < maxDisparity; ++d) {
                    L[r][c][d] = cost[r][c][d];
                    totalCost[r][c][d] += L[r][c][d];
                }
                continue;
            }

            // Önceki pikseldeki en küçük maliyeti (min_k L(p-r, k)) bul
            int minPrev = INT_MAX;
            for (int d = 0; d < maxDisparity; ++d) {
                if (L[pr][pc][d] < minPrev) minPrev = L[pr][pc][d];
            }

            // SGBM Dinamik Programlama Formülü
            for (int d = 0; d < maxDisparity; ++d) {
                int costSame  = L[pr][pc][d];
                int costMinus = (d > 0) ? L[pr][pc][d - 1] + P1 : INT_MAX;
                int costPlus  = (d < maxDisparity - 1) ? L[pr][pc][d + 1] + P1 : INT_MAX;
                int costOther = minPrev + P2;

                int minPath = min({costSame, costMinus, costPlus, costOther});
                L[r][c][d] = cost[r][c][d] + minPath - minPrev;

                // Toplam maliyete (S) ekle
                totalCost[r][c][d] += L[r][c][d];
            }
        }
    }
}

// Kendi SGBM Fonksiyonumuz
Mat customSGBM(const Mat& leftImg, const Mat& rightImg,
               int blockSize, int maxDisparity, int P1, int P2) {
    int rows = leftImg.rows;
    int cols = leftImg.cols;

    cout << "1/3 Maliyet hacmi (Cost Volume) hesaplaniyor..." << endl;
    auto cost = computeCostVolume(leftImg, rightImg, blockSize, maxDisparity);

    vector<vector<vector<int>>> totalCost(rows, vector<vector<int>>(cols, vector<int>(maxDisparity, 0)));

    cout << "2/3 4 yonde maliyet toplama (Cost Aggregation) yapiliyor..." << endl;
    // 4 ana yön: Soldan Sağa, Sağdan Sola, Yukarıdan Aşağı, Aşağıdan Yukarı
    aggregatePath(cost, totalCost, rows, cols, maxDisparity,  0,  1, P1, P2); // Soldan -> Sağa
    aggregatePath(cost, totalCost, rows, cols, maxDisparity,  0, -1, P1, P2); // Sağdan -> Sola
    aggregatePath(cost, totalCost, rows, cols, maxDisparity,  1,  0, P1, P2); // Yukarıdan -> Aşağı
    aggregatePath(cost, totalCost, rows, cols, maxDisparity, -1,  0, P1, P2); // Aşağıdan -> Yukarı

    cout << "3/3 Fark haritasi (Disparity Map - WTA) olusturuluyor..." << endl;
    Mat disparityMap = Mat::zeros(rows, cols, CV_8UC1);
    int half = blockSize / 2;

    // 3. ADIM: Winner-Takes-All (WTA) - En düşük toplam maliyetli disparity'yi seç
    for (int r = half; r < rows - half; ++r) {
        for (int c = half; c < cols - half; ++c) {
            int minCost = INT_MAX;
            int bestD = 0;
            for (int d = 0; d < maxDisparity; ++d) {
                if (totalCost[r][c][d] < minCost) {
                    minCost = totalCost[r][c][d];
                    bestD = d;
                }
            }
            disparityMap.at<uchar>(r, c) = static_cast<uchar>((bestD * 255) / maxDisparity);
        }
    }

    return disparityMap;
}

int main() {
    Mat leftImg  = imread("input_images/left.jpg", IMREAD_GRAYSCALE);
    Mat rightImg = imread("input_images/right.jpg", IMREAD_GRAYSCALE);

    if (leftImg.empty() || rightImg.empty()) {
        cout << "Goruntuler okunamadi!" << endl;
        return -1;
    }

    // Hızlı ve bellek dostu çalışması için görüntüyü küçült
    if (leftImg.cols > 400) {
        resize(leftImg, leftImg, Size(), 0.35, 0.35);
        resize(rightImg, rightImg, Size(), 0.35, 0.35);
    }

    int blockSize = 5;
    int maxDisparity = 48;

    // Smoothness (Yumuşak Geçiş) Parametreleri:
    // OpenCV standardına benzer şekilde: P1 = 8 * blockSize^2, P2 = 32 * blockSize^2
    int P1 = 8 * blockSize * blockSize;
    int P2 = 32 * blockSize * blockSize;

    Mat disparity = customSGBM(leftImg, rightImg, blockSize, maxDisparity, P1, P2);

    imwrite("output_images/hafta11_gorev4_sgbm.jpg", disparity);
    cout << "Islem tamamlandi! Cikti output_images/hafta11_gorev4_sgbm.jpg olarak kaydedildi." << endl;

    return 0;
}