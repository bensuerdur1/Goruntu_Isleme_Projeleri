#include <iostream>
#include <climits>
#include <cmath>
#include <chrono>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;

// 1. Seyrek (Sparse) Stereo Blok Eşleştirme: Sadece kenar piksellerini (edges > 0) eşleştirir
Mat sparseStereoBM(const Mat& leftImg, const Mat& rightImg, const Mat& edgesLeft,
                   int blockSize, int maxDisparity, int& processedPixels) {
    int rows = leftImg.rows;
    int cols = leftImg.cols;
    int half = blockSize / 2;
    processedPixels = 0;

    Mat sparseDisparity = Mat::zeros(rows, cols, CV_8UC1);

    for (int r = half; r < rows - half; ++r) {
        for (int c = half; c < cols - half; ++c) {
            // Kenar olmayan pikselleri tamamen atla (Seyrek stereo mantığı)
            if (edgesLeft.at<uchar>(r, c) == 0) {
                continue;
            }

            processedPixels++;
            int minSAD = INT_MAX;
            int bestDisparity = 0;

            // Epipolar doğru (aynı satır) boyunca sola doğru blok eşleştirme yap
            for (int d = 0; d < maxDisparity; ++d) {
                if (c - d - half < 0) break;

                int sad = 0;
                for (int dr = -half; dr <= half; ++dr) {
                    for (int dc = -half; dc <= half; ++dc) {
                        int leftVal  = leftImg.at<uchar>(r + dr, c + dc);
                        int rightVal = rightImg.at<uchar>(r + dr, c - d + dc);
                        sad += abs(leftVal - rightVal);
                    }
                }

                if (sad < minSAD) {
                    minSAD = sad;
                    bestDisparity = d;
                }
            }

            // Arka plan (0) ile karışmaması için kenar disparity değerlerini [30, 255] aralığına ölçekle
            sparseDisparity.at<uchar>(r, c) = static_cast<uchar>(30 + (bestDisparity * 225) / maxDisparity);
        }
    }

    return sparseDisparity;
}

// 2. Kıyaslama için Yoğun (Dense) Stereo Blok Eşleştirme: Tüm pikselleri işler
Mat denseStereoBM(const Mat& leftImg, const Mat& rightImg,
                  int blockSize, int maxDisparity, int& processedPixels) {
    int rows = leftImg.rows;
    int cols = leftImg.cols;
    int half = blockSize / 2;
    processedPixels = 0;

    Mat denseDisparity = Mat::zeros(rows, cols, CV_8UC1);

    for (int r = half; r < rows - half; ++r) {
        for (int c = half; c < cols - half; ++c) {
            processedPixels++;
            int minSAD = INT_MAX;
            int bestDisparity = 0;

            for (int d = 0; d < maxDisparity; ++d) {
                if (c - d - half < 0) break;

                int sad = 0;
                for (int dr = -half; dr <= half; ++dr) {
                    for (int dc = -half; dc <= half; ++dc) {
                        int leftVal  = leftImg.at<uchar>(r + dr, c + dc);
                        int rightVal = rightImg.at<uchar>(r + dr, c - d + dc);
                        sad += abs(leftVal - rightVal);
                    }
                }

                if (sad < minSAD) {
                    minSAD = sad;
                    bestDisparity = d;
                }
            }

            denseDisparity.at<uchar>(r, c) = static_cast<uchar>((bestDisparity * 255) / maxDisparity);
        }
    }

    return denseDisparity;
}

int main() {
    Mat leftImg  = imread("input_images/left.jpg", IMREAD_GRAYSCALE);
    Mat rightImg = imread("input_images/right.jpg", IMREAD_GRAYSCALE);

    if (leftImg.empty() || rightImg.empty()) {
        cout << "Stereo goruntu cifti okunamadi!" << endl;
        return -1;
    }

    if (leftImg.cols > 600) {
        resize(leftImg, leftImg, Size(), 0.5, 0.5);
        resize(rightImg, rightImg, Size(), 0.5, 0.5);
    }

    // 1. ADIM: Görüntüdeki kenarları bul (Canny Edge Detection)
    Mat blurred, edgesLeft;
    GaussianBlur(leftImg, blurred, Size(3, 3), 0);
    Canny(blurred, edgesLeft, 50, 150);
    imwrite("output_images/edges_left.jpg", edgesLeft);

    int blockSize = 9;
    int maxDisparity = 64;
    int sparsePixels = 0, densePixels = 0;

    // 2. ADIM: Seyrek (Sparse) Stereo Hesapla ve Süreyi Ölç
    auto t1 = chrono::high_resolution_clock::now();
    Mat sparseMap = sparseStereoBM(leftImg, rightImg, edgesLeft, blockSize, maxDisparity, sparsePixels);
    auto t2 = chrono::high_resolution_clock::now();
    double sparseMs = chrono::duration<double, milli>(t2 - t1).count();

    // 3. ADIM: Kıyaslama için Yoğun (Dense) Stereo Hesapla ve Süreyi Ölç
    auto t3 = chrono::high_resolution_clock::now();
    Mat denseMap = denseStereoBM(leftImg, rightImg, blockSize, maxDisparity, densePixels);
    auto t4 = chrono::high_resolution_clock::now();
    double denseMs = chrono::duration<double, milli>(t4 - t3).count();

    // Sonuçları kaydet
    imwrite("output_images/sparse_disparity.jpg", sparseMap);
    imwrite("output_images/dense_disparity.jpg", denseMap);

    // 4. ADIM: Hız ve Piksel Kapsamı Raporu
    double coverage = (100.0 * sparsePixels) / densePixels;
    cout << "=== SEYREK (SPARSE) vs YOGUN (DENSE) STEREO KIYASLAMASI ===" << endl;
    cout << "Islenen Piksel (Sparse) : " << sparsePixels << " / " << densePixels
         << " (%" << coverage << ")" << endl;
    cout << "Sparse Stereo Suresi    : " << sparseMs << " ms" << endl;
    cout << "Dense Stereo Suresi     : " << denseMs << " ms" << endl;
    cout << "Hiz Kazanci (Speedup)   : " << (denseMs / sparseMs) << "x daha hizli" << endl;

    return 0;
}