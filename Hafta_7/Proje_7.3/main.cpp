#include <iostream>
#include <vector>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;

// GÖREV 1: Sinüs Üretme
void sinusUret(vector<double>& vec, double genlik, double frekans, double faz) {
    int boyut = vec.size();
    for (int i = 0; i < boyut; i++) {
        double x = (double)i / boyut;
        vec[i] = genlik * sin(2 * M_PI * frekans * x + faz);
    }
}

// GÖREV 2: Gürültü Ekleme
void gurultuEkle(vector<double>& vec, double genlik, double gurultuOrani) {
    srand(time(0));
    for (int i = 0; i < vec.size(); i++) {
        double rastgele = ((double)rand() / RAND_MAX) * 2.0 - 1.0;
        vec[i] += genlik * gurultuOrani * rastgele;
    }
}

// Çizim işlemlerini kısaltmak için yardımcı fonksiyon
void grafikCiz(Mat& img, const vector<double>& vec, int ofsetY, Scalar renk) {
    line(img, Point(0, ofsetY), Point(vec.size(), ofsetY), Scalar(200, 200, 200), 1);
    for (int i = 1; i < vec.size(); i++) {
        Point p1(i - 1, ofsetY - (int)vec[i - 1]);
        Point p2(i, ofsetY - (int)vec[i]);
        line(img, p1, p2, renk, 2);
    }
}

int main() {
    int boyut = 512;
    double genlik = 100.0;
    
    // Temel sinyali oluştur ve kopyasına gürültü ekle
    vector<double> orjinalSinyal(boyut, 0.0);
    sinusUret(orjinalSinyal, genlik, 3.0, 0.0);
    
    vector<double> gurultuluSinyal = orjinalSinyal; 
    gurultuEkle(gurultuluSinyal, genlik, 0.2); // %20 gürültü

    // --- GÖREV 3: FİLTRELEME İŞLEMLERİ ---
    // 1. C++ Vektörünü OpenCV Matrisine (cv::Mat) çevirme
    Mat matSinyal(1, boyut, CV_32F);
    for(int i = 0; i < boyut; i++) {
        matSinyal.at<float>(0, i) = gurultuluSinyal[i];
    }

    Mat matGauss, matMedian;
    
    // Gauss Filtresi Uygulama (Yatay eksende 1x9 boyutunda çekirdek/kernel)
    GaussianBlur(matSinyal, matGauss, Size(9, 1), 0);
    
    // Medyan Filtresi Uygulama (5 boyutunda çekirdek)
    medianBlur(matSinyal, matMedian, 5);

    // 2. OpenCV Matrisini tekrar C++ Vektörüne çevirme
    vector<double> gaussSinyali(boyut, 0.0);
    vector<double> medianSinyali(boyut, 0.0);
    for(int i = 0; i < boyut; i++) {
        gaussSinyali[i] = matGauss.at<float>(0, i);
        medianSinyali[i] = matMedian.at<float>(0, i);
    }

    // --- GÖRSELLEŞTİRME ---
    // 3 grafiği alt alta koymak için 900 piksel yüksekliğinde bir tuval açıyoruz
    Mat karsilastirmaEkrani(900, boyut, CV_8UC3, Scalar(255, 255, 255));

    // Kırmızı: Gürültülü Sinyal
    grafikCiz(karsilastirmaEkrani, gurultuluSinyal, 150, Scalar(0, 0, 255));
    putText(karsilastirmaEkrani, "Gurultulu Sinyal", Point(10, 30), FONT_HERSHEY_SIMPLEX, 0.6, Scalar(0,0,0), 2);

    // Mavi: Gauss Filtresi
    grafikCiz(karsilastirmaEkrani, gaussSinyali, 450, Scalar(255, 0, 0));
    putText(karsilastirmaEkrani, "Gauss Filtresi", Point(10, 330), FONT_HERSHEY_SIMPLEX, 0.6, Scalar(0,0,0), 2);

    // Yeşil: Medyan Filtresi
    grafikCiz(karsilastirmaEkrani, medianSinyali, 750, Scalar(0, 150, 0));
    putText(karsilastirmaEkrani, "Medyan Filtresi", Point(10, 630), FONT_HERSHEY_SIMPLEX, 0.6, Scalar(0,0,0), 2);

    imwrite("output_images/hafta7_filtre_karsilastirma.jpg", karsilastirmaEkrani);
    cout << "Filtreleme tamamlandi. Gorseller kaydedildi." << endl;

    return 0;
}