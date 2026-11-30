#include <iostream>
#include <vector>
#include <queue>
#include <cmath>
#include <algorithm>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;

const double PI = 3.14159265358979323846;

// Yardımcı Fonksiyon: Manuel 2B Konvolüsyon
Mat manualConvolve2D(const Mat& src, const vector<vector<double>>& kernel) {
    int rows = src.rows;
    int cols = src.cols;
    int half = static_cast<int>(kernel.size()) / 2;
    Mat dst = Mat::zeros(rows, cols, CV_64F);

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            double acc = 0.0;
            for (int kr = -half; kr <= half; ++kr) {
                for (int kc = -half; kc <= half; ++kc) {
                    int nr = max(0, min(rows - 1, r + kr));
                    int nc = max(0, min(cols - 1, c + kc));
                    acc += src.at<double>(nr, nc) * kernel[kr + half][kc + half];
                }
            }
            dst.at<double>(r, c) = acc;
        }
    }
    return dst;
}

// Yardımcı Fonksiyon: Ara çıktıları görselleştirme için CV_8UC1 formatına çevir
Mat normalizeToUint8(const Mat& src) {
    double maxVal = 0.0;
    for (int r = 0; r < src.rows; ++r)
        for (int c = 0; c < src.cols; ++c)
            maxVal = max(maxVal, src.at<double>(r, c));

    Mat out = Mat::zeros(src.size(), CV_8UC1);
    if (maxVal < 1e-6) return out;

    for (int r = 0; r < src.rows; ++r) {
        for (int c = 0; c < src.cols; ++c) {
            double scaled = (src.at<double>(r, c) / maxVal) * 255.0;
            out.at<uchar>(r, c) = static_cast<uchar>(round(max(0.0, min(255.0, scaled))));
        }
    }
    return out;
}

// =========================================================================
// 1. ALT FONKSİYON: Gürültü Bastırma (5x5 Gauss Filtresi Kullanarak)
// =========================================================================
Mat gaussianNoiseReduction(const Mat& srcDouble, double sigma) {
    int kSize = 5;
    int half = kSize / 2;
    vector<vector<double>> kernel(kSize, vector<double>(kSize, 0.0));
    double sum = 0.0;

    // 5x5 Gauss çekirdeğini oluştur
    for (int r = -half; r <= half; ++r) {
        for (int c = -half; c <= half; ++c) {
            double val = exp(-(r * r + c * c) / (2.0 * sigma * sigma)) / (2.0 * PI * sigma * sigma);
            kernel[r + half][c + half] = val;
            sum += val;
        }
    }

    // Toplamı 1 olacak şekilde normalize et
    for (int r = 0; r < kSize; ++r) {
        for (int c = 0; c < kSize; ++c) {
            kernel[r][c] /= sum;
        }
    }

    return manualConvolve2D(srcDouble, kernel);
}

// =========================================================================
// 2. ALT FONKSİYON: Sobel Filtre ile Gradyan Büyüklüğü ve Yönü Hesaplama
// =========================================================================
void computeSobelGradients(const Mat& smoothed, Mat& magnitude, Mat& direction) {
    vector<vector<double>> sobelX = {
        {-1.0, 0.0, 1.0},
        {-2.0, 0.0, 2.0},
        {-1.0, 0.0, 1.0}
    };

    vector<vector<double>> sobelY = {
        {-1.0, -2.0, -1.0},
        { 0.0,  0.0,  0.0},
        { 1.0,  2.0,  1.0}
    };

    Mat gx = manualConvolve2D(smoothed, sobelX);
    Mat gy = manualConvolve2D(smoothed, sobelY);

    int rows = smoothed.rows;
    int cols = smoothed.cols;
    magnitude = Mat::zeros(rows, cols, CV_64F);
    direction = Mat::zeros(rows, cols, CV_64F);

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            double vx = gx.at<double>(r, c);
            double vy = gy.at<double>(r, c);
            magnitude.at<double>(r, c) = sqrt(vx * vx + vy * vy);
            direction.at<double>(r, c) = atan2(vy, vx) * (180.0 / PI); // Derece cinsinden açı
        }
    }
}

// =========================================================================
// 3. ALT FONKSİYON: Non-Maximum Suppression (Maksimum Olmayanları Bastırma)
// =========================================================================
Mat nonMaximumSuppression(const Mat& magnitude, const Mat& direction) {
    int rows = magnitude.rows;
    int cols = magnitude.cols;
    Mat suppressed = Mat::zeros(rows, cols, CV_64F);

    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            double angle = direction.at<double>(r, c);
            if (angle < 0.0) {
                angle += 180.0; // Açıyı [0, 180) aralığına taşı
            }

            double mag = magnitude.at<double>(r, c);
            double neighbor1 = 0.0;
            double neighbor2 = 0.0;

            // Gradyan yönüne göre komşu pikselleri seç
            if ((angle >= 0.0 && angle < 22.5) || (angle >= 157.5 && angle <= 180.0)) {
                // 0 derece (Yatay gradyan -> Sol ve Sağ komşular)
                neighbor1 = magnitude.at<double>(r, c - 1);
                neighbor2 = magnitude.at<double>(r, c + 1);
            } else if (angle >= 22.5 && angle < 67.5) {
                // 45 derece (Çapraz gradyan -> Sol-Üst ve Sağ-Alt komşular)
                neighbor1 = magnitude.at<double>(r - 1, c - 1);
                neighbor2 = magnitude.at<double>(r + 1, c + 1);
            } else if (angle >= 67.5 && angle < 112.5) {
                // 90 derece (Dikey gradyan -> Üst ve Alt komşular)
                neighbor1 = magnitude.at<double>(r - 1, c);
                neighbor2 = magnitude.at<double>(r + 1, c);
            } else {
                // 112.5 - 157.5 arası -> 135 derece (Sağ-Üst ve Sol-Alt komşular)
                neighbor1 = magnitude.at<double>(r - 1, c + 1);
                neighbor2 = magnitude.at<double>(r + 1, c - 1);
            }

            // Yalnızca yerel maksimum olan pikseli koru
            if (mag >= neighbor1 && mag >= neighbor2) {
                suppressed.at<double>(r, c) = mag;
            } else {
                suppressed.at<double>(r, c) = 0.0;
            }
        }
    }

    return suppressed;
}

// =========================================================================
// 4. ALT FONKSİYON: Hysteresis Thresholding (Çift Eşikleme ve Kenar Takibi)
// =========================================================================
Mat hysteresisThresholding(const Mat& nms, double lowRatio, double highRatio) {
    int rows = nms.rows;
    int cols = nms.cols;

    // Maksimum NMS değerine göre dinamik alt ve üst eşikleri belirle
    double maxVal = 0.0;
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c)
            maxVal = max(maxVal, nms.at<double>(r, c));

    double highThreshold = maxVal * highRatio;
    double lowThreshold  = highThreshold * lowRatio;

    const uchar STRONG = 255;
    const uchar WEAK   = 75;

    Mat edges = Mat::zeros(rows, cols, CV_8UC1);
    queue<Point> strongQueue;

    // 1. Aşama: Çift Eşikleme (Double Thresholding)
    for (int r = 1; r < rows - 1; ++r) {
        for (int c = 1; c < cols - 1; ++c) {
            double val = nms.at<double>(r, c);
            if (val >= highThreshold) {
                edges.at<uchar>(r, c) = STRONG;
                strongQueue.push(Point(c, r));
            } else if (val >= lowThreshold) {
                edges.at<uchar>(r, c) = WEAK;
            }
        }
    }

    // 2. Aşama: Histerezis ile Kenar Takibi (8-komşuluk BFS)
    while (!strongQueue.empty()) {
        Point p = strongQueue.front();
        strongQueue.pop();

        for (int dr = -1; dr <= 1; ++dr) {
            for (int dc = -1; dc <= 1; ++dc) {
                if (dr == 0 && dc == 0) continue;
                int nr = p.y + dr;
                int nc = p.x + dc;

                if (nr >= 0 && nr < rows && nc >= 0 && nc < cols) {
                    if (edges.at<uchar>(nr, nc) == WEAK) {
                        edges.at<uchar>(nr, nc) = STRONG;
                        strongQueue.push(Point(nc, nr));
                    }
                }
            }
        }
    }

    // Güçlü bir kenara bağlanamayan zayıf kenarları temizle
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            if (edges.at<uchar>(r, c) != STRONG) {
                edges.at<uchar>(r, c) = 0;
            }
        }
    }

    return edges;
}

// =========================================================================
// ANA CANNY BORU HATTI (4 Alt Fonksiyonu Sırasıyla Çağıran Ana Fonksiyon)
// =========================================================================
Mat customCanny(const Mat& grayImg, double sigma, double lowRatio, double highRatio) {
    Mat imgDouble = Mat::zeros(grayImg.size(), CV_64F);
    for (int r = 0; r < grayImg.rows; ++r)
        for (int c = 0; c < grayImg.cols; ++c)
            imgDouble.at<double>(r, c) = static_cast<double>(grayImg.at<uchar>(r, c));

    // Adım 1: 5x5 Gauss Filtre ile Gürültü Bastırma
    Mat smoothed = gaussianNoiseReduction(imgDouble, sigma);
    imwrite("output_images/1_gauss_5x5.jpg", normalizeToUint8(smoothed));

    // Adım 2: Sobel Filtre ile Gradyan Hesaplama
    Mat magnitude, direction;
    computeSobelGradients(smoothed, magnitude, direction);
    imwrite("output_images/2_sobel_magnitude.jpg", normalizeToUint8(magnitude));

    // Adım 3: Non-Maximum Suppression
    Mat nms = nonMaximumSuppression(magnitude, direction);
    imwrite("output_images/3_nms.jpg", normalizeToUint8(nms));

    // Adım 4: Hysteresis Thresholding
    Mat finalEdges = hysteresisThresholding(nms, lowRatio, highRatio);
    imwrite("output_images/4_canny_final.jpg", finalEdges);

    return finalEdges;
}

int main() {
    Mat img = imread("input_images/images5.jpg", IMREAD_GRAYSCALE);
    if (img.empty()) {
        cout << "Goruntu okunamadi!" << endl;
        return -1;
    }

    cout << "Sifirdan Canny kenar tespiti baslatiliyor..." << endl;
    Mat cannyResult = customCanny(img, 1.4, 0.40, 0.18);

    cout << "Islem tamamlandi! Tum ara adimlar output_images klasorune kaydedildi:" << endl;
    cout << "1. output_images/1_gauss_5x5.jpg       (5x5 Gauss Gurultu Bastirma)" << endl;
    cout << "2. output_images/2_sobel_magnitude.jpg (Sobel Gradyan Buyuklugu)" << endl;
    cout << "3. output_images/3_nms.jpg             (Non-Maximum Suppression)" << endl;
    cout << "4. output_images/4_canny_final.jpg     (Hysteresis Thresholding - Final)" << endl;

    return 0;
}