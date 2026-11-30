#include <iostream>
#include <vector>
#include <algorithm>
#include <string>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;

// =========================================================================
// KENDİ YAZDIĞIMIZ CALCHIST FONKSİYONU (Tek Kanal İçin Çalışır)
// =========================================================================
vector<int> myCalcHist(const Mat& src, int channelIndex, int histSize = 256, int minVal = 0, int maxVal = 256) {
    vector<int> hist(histSize, 0);

    // Kanal ve görüntü doğrulaması
    if (src.empty() || channelIndex < 0 || channelIndex >= src.channels()) {
        cerr << "Gecersiz goruntu veya kanal indeksi!" << endl;
        return hist;
    }

    double rangeSpan = static_cast<double>(maxVal - minVal);

    for (int r = 0; r < src.rows; ++r) {
        for (int c = 0; c < src.cols; ++c) {
            int intensity = 0;

            if (src.channels() == 3) {
                intensity = src.at<Vec3b>(r, c)[channelIndex];
            } else {
                intensity = src.at<uchar>(r, c);
            }

            // Değer belirlenen aralık içindeyse ilgili kutunun (bin) sayacını artır
            if (intensity >= minVal && intensity < maxVal) {
                int binIndex = static_cast<int>(((intensity - minVal) / rangeSpan) * histSize);
                if (binIndex >= 0 && binIndex < histSize) {
                    hist[binIndex]++;
                }
            }
        }
    }

    return hist;
}

// Histogram vektörünü görsel grafiğe dönüştüren yardımcı fonksiyon
Mat plotHistogram(const vector<int>& hist, const Scalar& color, const string& title) {
    int histSize = static_cast<int>(hist.size());
    int binWidth = max(1, 512 / histSize);
    int width = histSize * binWidth;
    int height = 400;
    int margin = 40;

    Mat canvas(height + 2 * margin, width + 2 * margin, CV_8UC3, Scalar(255, 255, 255));

    int maxFreq = 0;
    for (int count : hist) {
        maxFreq = max(maxFreq, count);
    }
    if (maxFreq == 0) return canvas;

    // X ve Y eksen çizgileri
    line(canvas, Point(margin, margin), Point(margin, height + margin), Scalar(50, 50, 50), 2);
    line(canvas, Point(margin, height + margin), Point(width + margin, height + margin), Scalar(50, 50, 50), 2);

    // Histogram çubuklarını çiz
    for (int i = 0; i < histSize; ++i) {
        int barHeight = static_cast<int>((static_cast<double>(hist[i]) / maxFreq) * height);
        int x1 = margin + i * binWidth;
        int x2 = x1 + binWidth - 1;
        int yTop = height + margin - barHeight;
        int yBottom = height + margin;

        rectangle(canvas, Point(x1, yTop), Point(x2, yBottom), color, FILLED);
    }

    putText(canvas, title, Point(margin, 25), FONT_HERSHEY_SIMPLEX, 0.7, Scalar(20, 20, 20), 2);
    putText(canvas, "0", Point(margin - 5, height + margin + 20), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(50, 50, 50), 1);
    putText(canvas, "255", Point(width + margin - 20, height + margin + 20), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(50, 50, 50), 1);

    return canvas;
}

int main() {
    // 1. Renkli görüntüyü oku
    Mat img = imread("input_images/images5.jpg", IMREAD_COLOR);
    if (img.empty()) {
        cout << "Goruntu okunamadi!" << endl;
        return -1;
    }

    // 2. Kendi yazdığımız myCalcHist fonksiyonunu HER KANAL İÇİN AYRI AYRI çalıştır
    vector<int> histBlue  = myCalcHist(img, 0, 256, 0, 256); // 0: Blue (Mavi)
    vector<int> histGreen = myCalcHist(img, 1, 256, 0, 256); // 1: Green (Yesil)
    vector<int> histRed   = myCalcHist(img, 2, 256, 0, 256); // 2: Red (Kirmizi)

    // 3. Doğrulama: Her kanaldaki toplam piksel sayısının görüntü boyutuna eşit olduğunu kontrol et
    long long sumB = 0, sumG = 0, sumR = 0;
    for (int i = 0; i < 256; ++i) {
        sumB += histBlue[i];
        sumG += histGreen[i];
        sumR += histRed[i];
    }

    cout << "Goruntu Piksel Sayisi : " << img.rows * img.cols << endl;
    cout << "Blue  Kanal Toplami   : " << sumB << endl;
    cout << "Green Kanal Toplami   : " << sumG << endl;
    cout << "Red   Kanal Toplami   : " << sumR << endl;

    // 4. Her kanalın histogram grafiğini kaydet
    imwrite("output_images/hafta5_gorev2_mycalchist_blue.jpg",  plotHistogram(histBlue,  Scalar(255, 0, 0), "myCalcHist - Blue (Mavi) Kanali"));
    imwrite("output_images/hafta5_gorev2_mycalchist_green.jpg", plotHistogram(histGreen, Scalar(0, 180, 0), "myCalcHist - Green (Yesil) Kanali"));
    imwrite("output_images/hafta5_gorev2_mycalchist_red.jpg",   plotHistogram(histRed,   Scalar(0, 0, 255), "myCalcHist - Red (Kirmizi) Kanali"));

    cout << "Islem tamamlandi! Ciktilar output_images klasorune kaydedildi." << endl;

    return 0;
}