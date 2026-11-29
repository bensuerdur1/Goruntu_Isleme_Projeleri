#include <iostream>
#include <thread>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;

// Thread'lerin kullanacağı parlaklık değiştirme fonksiyonu
void adjustBrightness(const Mat& src, Mat& dst, Rect roi, int delta) {
    for (int r = roi.y; r < roi.y + roi.height; ++r) {
        for (int c = roi.x; c < roi.x + roi.width; ++c) {
            int newVal = src.at<uchar>(r, c) + delta;
            // 0-255 sınırı dışına çıkmasını engelliyoruz
            dst.at<uchar>(r, c) = saturate_cast<uchar>(newVal);
        }
    }
}

int main() {
    // 1. Görüntüyü gri seviye olarak okuma
    string imgPath = "input_images/g_i_image.jpg";
    Mat img = imread(imgPath, IMREAD_GRAYSCALE);

    if (img.empty()) {
        cout << "Goruntu okunamadi!" << endl;
        return -1;
    }

    // 2. Görüntüyü 4 eşit parçaya (dikdörtgen bölgelere) bölme
    int w = img.cols;
    int h = img.rows;
    Rect roi1(0, 0, w/2, h/2);                // Sol Üst
    Rect roi2(w/2, 0, w - w/2, h/2);          // Sağ Üst
    Rect roi3(0, h/2, w/2, h - h/2);          // Sol Alt
    Rect roi4(w/2, h/2, w - w/2, h - h/2);    // Sağ Alt

    // Üzerinde değişiklik yapacağımız çıktı matrisini oluştur
    Mat outputImg = img.clone();

    // 3. 4 Ayrı Thread (İş parçacığı) başlatma
    // Her bir çeyreğe farklı bir parlaklık değeri (+20, +40, +60, +80) ekliyoruz
    thread t1(adjustBrightness, cref(img), ref(outputImg), roi1, 20);
    thread t2(adjustBrightness, cref(img), ref(outputImg), roi2, 40);
    thread t3(adjustBrightness, cref(img), ref(outputImg), roi3, 60);
    thread t4(adjustBrightness, cref(img), ref(outputImg), roi4, 80);

    // Thread'lerin işlerini bitirmesini bekleme
    t1.join(); 
    t2.join(); 
    t3.join(); 
    t4.join();

    // 4. Sonucu kaydetme
    imwrite("output_images/gorev2_4thread_parlaklik.jpg", outputImg);
    
    cout << "Görüntü 4 parçaya bölündü, 4 thread ile parlakliklari degistirildi ve kaydedildi." << endl;

    return 0;
}