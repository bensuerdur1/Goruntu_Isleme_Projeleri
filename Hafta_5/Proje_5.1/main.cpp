#include <iostream>
#include <vector>
#include <algorithm>
#include <iomanip>
#include <string>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;

// Tek bir renk kanalı için histogram grafiği çizen manuel fonksiyon
Mat drawSingleChannelHistogram(const vector<int>& hist, const Scalar& lineColor, const string& title) {
    int width = 512;      // 256 seviye * 2 piksel genişlik
    int height = 400;     // Grafik yüksekliği
    int margin = 40;      // Kenar boşluğu

    Mat canvas(height + 2 * margin, width + 2 * margin, CV_8UC3, Scalar(255, 255, 255));

    // Maksimum frekansı bul (ölçekleme için)
    int maxFreq = 0;
    for (int i = 0; i < 256; ++i) {
        if (hist[i] > maxFreq) {
            maxFreq = hist[i];
        }
    }
    if (maxFreq == 0) return canvas;

    // Eksen çizgileri (X ve Y eksenleri)
    line(canvas, Point(margin, margin), Point(margin, height + margin), Scalar(60, 60, 60), 2);
    line(canvas, Point(margin, height + margin), Point(width + margin, height + margin), Scalar(60, 60, 60), 2);

    // Histogram çubuklarını çiz
    for (int i = 0; i < 256; ++i) {
        int barHeight = static_cast<int>((static_cast<double>(hist[i]) / maxFreq) * height);
        int x = margin + i * 2;
        int yTop = height + margin - barHeight;
        int yBottom = height + margin;

        line(canvas, Point(x, yBottom), Point(x, yTop), lineColor, 2);
    }

    // Başlık ve eksen etiketleri
    putText(canvas, title, Point(margin, 25), FONT_HERSHEY_SIMPLEX, 0.7, Scalar(20, 20, 20), 2);
    putText(canvas, "0", Point(margin - 5, height + margin + 20), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(60, 60, 60), 1);
    putText(canvas, "128", Point(margin + 250, height + margin + 20), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(60, 60, 60), 1);
    putText(canvas, "255", Point(margin + 495, height + margin + 20), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(60, 60, 60), 1);

    return canvas;
}

// Üç kanalı (B, G, R) aynı grafik üzerinde çizgi grafiği olarak birleştiren fonksiyon
Mat drawCombinedHistogram(const vector<int>& histB, const vector<int>& histG, const vector<int>& histR) {
    int width = 512;
    int height = 400;
    int margin = 40;

    Mat canvas(height + 2 * margin, width + 2 * margin, CV_8UC3, Scalar(255, 255, 255));

    int maxFreq = 0;
    for (int i = 0; i < 256; ++i) {
        maxFreq = max({maxFreq, histB[i], histG[i], histR[i]});
    }
    if (maxFreq == 0) return canvas;

    // Eksenler
    line(canvas, Point(margin, margin), Point(margin, height + margin), Scalar(60, 60, 60), 2);
    line(canvas, Point(margin, height + margin), Point(width + margin, height + margin), Scalar(60, 60, 60), 2);

    // Ardışık parlaklık seviyelerini çizgilerle birleştir
    for (int i = 1; i < 256; ++i) {
        int x1 = margin + (i - 1) * 2;
        int x2 = margin + i * 2;

        int yB1 = height + margin - static_cast<int>((static_cast<double>(histB[i - 1]) / maxFreq) * height);
        int yB2 = height + margin - static_cast<int>((static_cast<double>(histB[i]) / maxFreq) * height);
        line(canvas, Point(x1, yB1), Point(x2, yB2), Scalar(255, 0, 0), 2);

        int yG1 = height + margin - static_cast<int>((static_cast<double>(histG[i - 1]) / maxFreq) * height);
        int yG2 = height + margin - static_cast<int>((static_cast<double>(histG[i]) / maxFreq) * height);
        line(canvas, Point(x1, yG1), Point(x2, yG2), Scalar(0, 180, 0), 2);

        int yR1 = height + margin - static_cast<int>((static_cast<double>(histR[i - 1]) / maxFreq) * height);
        int yR2 = height + margin - static_cast<int>((static_cast<double>(histR[i]) / maxFreq) * height);
        line(canvas, Point(x1, yR1), Point(x2, yR2), Scalar(0, 0, 255), 2);
    }

    putText(canvas, "Birlesik BGR Kanal Histogrami", Point(margin, 25), FONT_HERSHEY_SIMPLEX, 0.7, Scalar(20, 20, 20), 2);
    putText(canvas, "0", Point(margin - 5, height + margin + 20), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(60, 60, 60), 1);
    putText(canvas, "128", Point(margin + 250, height + margin + 20), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(60, 60, 60), 1);
    putText(canvas, "255", Point(margin + 495, height + margin + 20), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(60, 60, 60), 1);

    return canvas;
}

// Kanal istatistiklerini hesaplayıp terminale yazdıran yardımcı fonksiyon
void printChannelStats(const string& channelName, const vector<int>& hist, int totalPixels) {
    int minIntensity = 255;
    int maxIntensity = 0;
    long long weightedSum = 0;
    int peakIntensity = 0;
    int peakCount = 0;

    for (int i = 0; i < 256; ++i) {
        if (hist[i] > 0) {
            if (i < minIntensity) minIntensity = i;
            if (i > maxIntensity) maxIntensity = i;
        }
        weightedSum += static_cast<long long>(i) * hist[i];
        if (hist[i] > peakCount) {
            peakCount = hist[i];
            peakIntensity = i;
        }
    }

    double meanIntensity = static_cast<double>(weightedSum) / totalPixels;

    cout << left << setw(14) << channelName
         << " | Min: " << setw(3) << minIntensity
         << " | Max: " << setw(3) << maxIntensity
         << " | Ortalama: " << fixed << setprecision(2) << setw(6) << meanIntensity
         << " | Tepe Deger: " << setw(3) << peakIntensity << " (" << peakCount << " piksel)" << endl;
}

int main() {
    // 1. Renkli görüntüyü OpenCV kullanarak BGR formatında oku
    Mat img = imread("input_images/images5.jpg", IMREAD_COLOR);
    if (img.empty()) {
        cout << "Renkli goruntu okunamadi!" << endl;
        return -1;
    }

    int rows = img.rows;
    int cols = img.cols;
    int totalPixels = rows * cols;

    // 2. Her bir renk kanalı için 256 elemanlı histogram dizileri (Manuel)
    vector<int> histBlue(256, 0);
    vector<int> histGreen(256, 0);
    vector<int> histRed(256, 0);

    // 3. Tüm pikselleri dolaşarak B, G, R kanallarının frekanslarını hesapla
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            Vec3b pixel = img.at<Vec3b>(r, c);
            uchar b = pixel[0]; // Blue kanalı
            uchar g = pixel[1]; // Green kanalı
            uchar rVal = pixel[2]; // Red kanalı

            histBlue[b]++;
            histGreen[g]++;
            histRed[rVal]++;
        }
    }

    // 4. Kanal istatistiklerini terminale yazdır
    cout << "Goruntu Boyutu: " << cols << " x " << rows << " (Toplam " << totalPixels << " piksel)" << endl;
    cout << "--------------------------------------------------------------------------" << endl;
    printChannelStats("Blue (Mavi)", histBlue, totalPixels);
    printChannelStats("Green (Yesil)", histGreen, totalPixels);
    printChannelStats("Red (Kirmizi)", histRed, totalPixels);
    cout << "--------------------------------------------------------------------------" << endl;

    // 5. Her kanal için ayrı ve birleşik histogram görsellerini oluşturup kaydet
    Mat imgHistBlue  = drawSingleChannelHistogram(histBlue,  Scalar(255, 0, 0),   "Blue (Mavi) Kanal Histogrami");
    Mat imgHistGreen = drawSingleChannelHistogram(histGreen, Scalar(0, 180, 0),   "Green (Yesil) Kanal Histogrami");
    Mat imgHistRed   = drawSingleChannelHistogram(histRed,   Scalar(0, 0, 255),   "Red (Kirmizi) Kanal Histogrami");
    Mat imgHistAll   = drawCombinedHistogram(histBlue, histGreen, histRed);

    imwrite("output_images/hafta5_gorev1_hist_blue.jpg", imgHistBlue);
    imwrite("output_images/hafta5_gorev1_hist_green.jpg", imgHistGreen);
    imwrite("output_images/hafta5_gorev1_hist_red.jpg", imgHistRed);
    imwrite("output_images/hafta5_gorev1_hist_combined.jpg", imgHistAll);

    cout << "Islem tamamlandi! Histogram grafikleri output_images klasorune kaydedildi." << endl;

    return 0;
}