#include <iostream>
#include <vector>
#include <thread>
#include <chrono>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;

// Vektör içini sıfırlayıp belirtilen bölgedeki (ROI) piksellerin histogramını hesaplar
void calcHistogram(const Mat& src, Rect roi, vector<int>& hist) {
    fill(hist.begin(), hist.end(), 0);
    for (int r = roi.y; r < roi.y + roi.height; ++r) {
        for (int c = roi.x; c < roi.x + roi.width; ++c) {
            hist[src.at<uchar>(r, c)]++;
        }
    }
}

int main() {
    string imgPath = "input_images/g_i_image2.jpg";
    Mat img = imread(imgPath, IMREAD_GRAYSCALE);

    if (img.empty()) {
        cout << "Goruntu okunamadi!" << endl;
        return -1;
    }

    int w = img.cols;
    int h = img.rows;

    // --- 1. DURUM: 1 THREAD İLE HESAPLAMA ---
    vector<int> hist1Thread(256, 0);
    
    auto start1 = chrono::high_resolution_clock::now();
    calcHistogram(img, Rect(0, 0, w, h), hist1Thread);
    auto end1 = chrono::high_resolution_clock::now();
    
    auto duration1 = chrono::duration_cast<chrono::microseconds>(end1 - start1).count();


    // --- 2. DURUM: 4 THREAD İLE HESAPLAMA ---
    vector<int> h1(256, 0), h2(256, 0), h3(256, 0), h4(256, 0);
    vector<int> hist4Thread(256, 0);
    
    Rect roi1(0, 0, w/2, h/2);
    Rect roi2(w/2, 0, w - w/2, h/2);
    Rect roi3(0, h/2, w/2, h - h/2);
    Rect roi4(w/2, h/2, w - w/2, h - h/2);

    auto start4 = chrono::high_resolution_clock::now();
    
    thread t1(calcHistogram, cref(img), roi1, ref(h1));
    thread t2(calcHistogram, cref(img), roi2, ref(h2));
    thread t3(calcHistogram, cref(img), roi3, ref(h3));
    thread t4(calcHistogram, cref(img), roi4, ref(h4));
    
    t1.join(); t2.join(); t3.join(); t4.join();
    
    // Parçalanmış histogramları birleştirme süresi de 4 thread performansına dahildir
    for(int i = 0; i < 256; i++) {
        hist4Thread[i] = h1[i] + h2[i] + h3[i] + h4[i];
    }
    
    auto end4 = chrono::high_resolution_clock::now();
    
    auto duration4 = chrono::duration_cast<chrono::microseconds>(end4 - start4).count();


    // --- SONUÇLARI TERMİNALE YAZDIR ---
    cout << "\n--- HISTOGRAM HESAPLAMA SURELERI ---" << endl;
    cout << "1 Thread Suresi : " << duration1 << " mikrosaniye" << endl;
    cout << "4 Thread Suresi : " << duration4 << " mikrosaniye" << endl;

    return 0;
}