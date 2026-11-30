#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;

// 1. Manuel 2B Gauss Çekirdeği (Gaussian Kernel) Oluşturma
vector<vector<double>> createGaussianKernel(int kSize, double sigma) {
    vector<vector<double>> kernel(kSize, vector<double>(kSize, 0.0));
    int half = kSize / 2;
    double sum = 0.0;

    for (int r = -half; r <= half; ++r) {
        for (int c = -half; c <= half; ++c) {
            double val = exp(-(r * r + c * c) / (2.0 * sigma * sigma)) / (2.0 * M_PI * sigma * sigma);
            kernel[r + half][c + half] = val;
            sum += val;
        }
    }

    // Çekirdek ağırlıkları toplamını 1'e normalize et
    for (int r = 0; r < kSize; ++r) {
        for (int c = 0; c < kSize; ++c) {
            kernel[r][c] /= sum;
        }
    }

    return kernel;
}

// 2. Manuel 2B Konvolüsyon Fonksiyonu (Hazır filter2D / Laplacian kullanmadan)
Mat manualConvolve2D(const Mat& src, const vector<vector<double>>& kernel) {
    int rows = src.rows;
    int cols = src.cols;
    int kSize = static_cast<int>(kernel.size());
    int half = kSize / 2;

    Mat dst = Mat::zeros(rows, cols, CV_64F);

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            double acc = 0.0;

            for (int kr = -half; kr <= half; ++kr) {
                for (int kc = -half; kc <= half; ++kc) {
                    // Sınır taşmalarını önlemek için en yakın kenar pikselini tekrarla (Border Replicate)
                    int nr = max(0, min(rows - 1, r + kr));
                    int nc = max(0, min(cols - 1, c + kc));

                    double pixelVal = src.at<double>(nr, nc);
                    acc += pixelVal * kernel[kr + half][kc + half];
                }
            }

            dst.at<double>(r, c) = acc;
        }
    }

    return dst;
}

// 3. Double matrisi görselleştirme ve kaydetme için [0, 255] aralığında CV_8UC1 formatına dönüştür
Mat toUint8Image(const Mat& src, bool takeAbsolute) {
    Mat out = Mat::zeros(src.size(), CV_8UC1);

    for (int r = 0; r < src.rows; ++r) {
        for (int c = 0; c < src.cols; ++c) {
            double val = src.at<double>(r, c);
            if (takeAbsolute) {
                val = abs(val);
            }
            // [0, 255] aralığına sıkıştır (Clamping)
            val = max(0.0, min(255.0, val));
            out.at<uchar>(r, c) = static_cast<uchar>(round(val));
        }
    }

    return out;
}

int main() {
    // 1. Görüntüyü gri tonlamalı (Grayscale) olarak oku
    Mat img = imread("input_images/images5.jpg", IMREAD_GRAYSCALE);
    if (img.empty()) {
        cout << "Goruntu okunamadi!" << endl;
        return -1;
    }

    // İşlem hassasiyeti için görüntüyü manuel olarak double (CV_64F) matrise aktar
    Mat imgDouble = Mat::zeros(img.size(), CV_64F);
    for (int r = 0; r < img.rows; ++r) {
        for (int c = 0; c < img.cols; ++c) {
            imgDouble.at<double>(r, c) = static_cast<double>(img.at<uchar>(r, c));
        }
    }

    // 2. ADIM: Gauss filtresi ile görüntüyü hafif yumuşat (3x3, sigma = 1.0)
    vector<vector<double>> gaussianKernel = createGaussianKernel(3, 1.0);
    Mat smoothedDouble = manualConvolve2D(imgDouble, gaussianKernel);
    imwrite("output_images/hafta4_gorev5_gauss.jpg", toUint8Image(smoothedDouble, false));

    // 3. ADIM: 3x3 Laplacian Çekirdeği (4-Komşuluklu / 4-Connected)
    vector<vector<double>> laplacian4Kernel = {
        { 0.0,  1.0,  0.0},
        { 1.0, -4.0,  1.0},
        { 0.0,  1.0,  0.0}
    };
    Mat laplacian4Double = manualConvolve2D(smoothedDouble, laplacian4Kernel);
    imwrite("output_images/hafta4_gorev5_laplacian_4.jpg", toUint8Image(laplacian4Double, true));

    // 4. ADIM: 3x3 Laplacian Çekirdeği (8-Komşuluklu / 8-Connected - Çaprazlar dahil)
    vector<vector<double>> laplacian8Kernel = {
        { 1.0,  1.0,  1.0},
        { 1.0, -8.0,  1.0},
        { 1.0,  1.0,  1.0}
    };
    Mat laplacian8Double = manualConvolve2D(smoothedDouble, laplacian8Kernel);
    imwrite("output_images/hafta4_gorev5_laplacian_8.jpg", toUint8Image(laplacian8Double, true));

    cout << "Islem tamamlandi! Ciktilar output_images klasorune kaydedildi:" << endl;
    cout << "- hafta4_gorev5_gauss.jpg (Yumusatilmis ara goruntu)" << endl;
    cout << "- hafta4_gorev5_laplacian_4.jpg (4-Komsuluklu Laplacian)" << endl;
    cout << "- hafta4_gorev5_laplacian_8.jpg (8-Komsuluklu Laplacian)" << endl;

    return 0;
}