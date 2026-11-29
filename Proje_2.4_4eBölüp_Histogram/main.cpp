#include <iostream>
#include <vector>
#include <thread>
#include <algorithm> // max_element için
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;

// Thread'lerin kullanacağı histogram hesaplama fonksiyonu
void calcHistogram(const Mat& src, Rect roi, vector<int>& hist) {
    // İlgili vektörün içini önce tamamen sıfırlarla doldur
    fill(hist.begin(), hist.end(), 0);
    
    // Sadece verilen bölge (ROI) içindeki pikselleri gez
    for (int r = roi.y; r < roi.y + roi.height; ++r) {
        for (int c = roi.x; c < roi.x + roi.width; ++c) {
            int pixelValue = src.at<uchar>(r, c);
            hist[pixelValue]++; // Pikselin parlaklık değerine karşılık gelen indeksi 1 artır
        }
    }
}

int main() {
    // 1. Görüntüyü gri seviye olarak oku
    string imgPath = "input_images/g_i_image2.jpg";
    Mat img = imread(imgPath, IMREAD_GRAYSCALE);

    if (img.empty()) {
        cout << "Goruntu okunamadi!" << endl;
        return -1;
    }

    // 2. Görüntüyü 4 eşit çeyreğe böl
    int w = img.cols;
    int h = img.rows;
    Rect roi1(0, 0, w/2, h/2);
    Rect roi2(w/2, 0, w - w/2, h/2);
    Rect roi3(0, h/2, w/2, h - h/2);
    Rect roi4(w/2, h/2, w - w/2, h - h/2);

    // 4 ayrı bölge için 256 elemanlı (0 ile doldurulmuş) vektörler oluştur
    vector<int> h1(256, 0), h2(256, 0), h3(256, 0), h4(256, 0);

    // 3. 4 Ayrı Thread başlat ve her birine kendi bölgesini/vektörünü ver
    thread t1(calcHistogram, cref(img), roi1, ref(h1));
    thread t2(calcHistogram, cref(img), roi2, ref(h2));
    thread t3(calcHistogram, cref(img), roi3, ref(h3));
    thread t4(calcHistogram, cref(img), roi4, ref(h4));

    // Thread'lerin işlerini bitirmesini bekle
    t1.join(); t2.join(); t3.join(); t4.join();

    // 4. Parçalanmış histogramları ana histogramda birleştir
    vector<int> mainHist(256, 0);
    for(int i = 0; i < 256; i++) {
        mainHist[i] = h1[i] + h2[i] + h3[i] + h4[i];
    }

    // --- GÖRSELLEŞTİRME (Kanıt için Histogram Çizimi) ---
    int hist_w = 512, hist_h = 400;
    int bin_w = cvRound((double) hist_w / 256);
    // Beyaz arka planlı boş bir matris oluştur
    Mat histImage(hist_h, hist_w, CV_8UC1, Scalar(255));
    
    // Çizimin ekrana sığması için en yüksek piksel sayısını bul (Normalizasyon için)
    int max_val = *max_element(mainHist.begin(), mainHist.end());
    
    // Histogram değerlerini çizgi olarak çiz
    for(int i = 1; i < 256; i++) {
        line(histImage, 
             Point(bin_w*(i-1), hist_h - cvRound(mainHist[i-1]*hist_h/max_val)),
             Point(bin_w*(i), hist_h - cvRound(mainHist[i]*hist_h/max_val)),
             Scalar(0), 2, 8, 0);
    }

    // Çizilen histogram grafiğini kaydet
    imwrite("output_images/gorev4_ana_histogram.jpg", histImage);
    
    cout << "Histogramlar 4 thread ile paralel hesaplandi, birlestirildi ve grafik olarak kaydedildi." << endl;

    return 0;
}