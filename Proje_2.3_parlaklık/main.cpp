#include <iostream>
#include <thread>
#include <chrono>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;

// Thread'lerin kullanacağı parlaklık değiştirme fonksiyonu
void adjustBrightness(const Mat& src, Mat& dst, Rect roi, int delta) {
    for (int r = roi.y; r < roi.y + roi.height; ++r) {
        for (int c = roi.x; c < roi.x + roi.width; ++c) {
            int newVal = src.at<uchar>(r, c) + delta;
            dst.at<uchar>(r, c) = saturate_cast<uchar>(newVal);
        }
    }
}

int main() {
    // 1. Görüntüyü gri seviye olarak okuma
    string imgPath = "input_images/g_i_image2.jpg";
    Mat img = imread(imgPath, IMREAD_GRAYSCALE);

    if (img.empty()) {
        cout << "Goruntu okunamadi!" << endl;
        return -1;
    }

    int w = img.cols;
    int h = img.rows;

    // --- 1. DURUM: TEK THREAD (1 İş Parçacığı) İLE İŞLEM ---
    Mat out1 = img.clone();
    
    // Kronometreyi başlat
    auto start1 = chrono::high_resolution_clock::now();
    
    // Tüm görüntüye (0,0'dan w,h'ye kadar) tek seferde parlaklık uygula
    adjustBrightness(img, out1, Rect(0, 0, w, h), 30);
    
    // Kronometreyi durdur ve süreyi hesapla
    auto end1 = chrono::high_resolution_clock::now();
    auto duration1 = chrono::duration_cast<chrono::microseconds>(end1 - start1).count();


    // --- 2. DURUM: ÇOKLU THREAD (4 İş Parçacığı) İLE İŞLEM ---
    Mat out4 = img.clone();
    Rect roi1(0, 0, w/2, h/2);
    Rect roi2(w/2, 0, w - w/2, h/2);
    Rect roi3(0, h/2, w/2, h - h/2);
    Rect roi4(w/2, h/2, w - w/2, h - h/2);

    // Kronometreyi başlat
    auto start4 = chrono::high_resolution_clock::now();
    
    // 4 farklı thread başlat ve her birine resmin bir çeyreğini ver
    thread t1(adjustBrightness, cref(img), ref(out4), roi1, 30);
    thread t2(adjustBrightness, cref(img), ref(out4), roi2, 30);
    thread t3(adjustBrightness, cref(img), ref(out4), roi3, 30);
    thread t4(adjustBrightness, cref(img), ref(out4), roi4, 30);
    
    // Thread'lerin bitmesini bekle
    t1.join(); 
    t2.join(); 
    t3.join(); 
    t4.join();
    
    // Kronometreyi durdur ve süreyi hesapla
    auto end4 = chrono::high_resolution_clock::now();
    auto duration4 = chrono::duration_cast<chrono::microseconds>(end4 - start4).count();


    // --- SONUÇLARI TERMİNALE YAZDIR ---
    cout << "\n--- CALISMA SURESI KARSILASTIRMASI ---" << endl;
    cout << "1 Thread ile gecen sure : " << duration1 << " mikrosaniye" << endl;
    cout << "4 Thread ile gecen sure : " << duration4 << " mikrosaniye" << endl;

    // İşlemlerin doğru yapıldığını kanıtlamak için çıktıları kaydet
    imwrite("output_images/gorev3_1thread.jpg", out1);
    imwrite("output_images/gorev3_4thread.jpg", out4);
    
    return 0;
}