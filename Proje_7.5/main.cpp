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
    for (int i = 0; i < vec.size(); i++) {
        double rastgele = ((double)rand() / RAND_MAX) * 2.0 - 1.0;
        vec[i] += genlik * gurultuOrani * rastgele;
    }
}

// DFT Hesaplama Fonksiyonu
vector<double> hesaplaDFT(const vector<double>& girdiSinyali) {
    int boyut = girdiSinyali.size();
    Mat gercekKisim(1, boyut, CV_32F);
    for(int i = 0; i < boyut; i++) {
        gercekKisim.at<float>(0, i) = girdiSinyali[i];
    }

    Mat sanalKisim = Mat::zeros(1, boyut, CV_32F);
    vector<Mat> kanallar = {gercekKisim, sanalKisim};
    Mat dftGirdisi, dftCiktisi;
    merge(kanallar, dftGirdisi);
    dft(dftGirdisi, dftCiktisi);
    split(dftCiktisi, kanallar);

    Mat genlikMatrisi;
    magnitude(kanallar[0], kanallar[1], genlikMatrisi);

    vector<double> harmonikVektor(boyut, 0.0);
    for(int i = 0; i < boyut; i++) {
        harmonikVektor[i] = genlikMatrisi.at<float>(0, i);
    }
    return harmonikVektor;
}

// DFT Spektrumu Çizim Fonksiyonu
void spektrumCiz(Mat& img, const vector<double>& vec, int ofsetY, double maxGenlik, Scalar renk) {
    int yariBoyut = vec.size() / 2;
    line(img, Point(0, ofsetY), Point(yariBoyut * 2, ofsetY), Scalar(200, 200, 200), 1);
    for (int i = 1; i < yariBoyut; i++) { 
        int h1 = (int)((vec[i-1] / maxGenlik) * 120); 
        int h2 = (int)((vec[i] / maxGenlik) * 120);
        line(img, Point((i - 1) * 2, ofsetY - h1), Point(i * 2, ofsetY - h2), renk, 2);
    }
}

// Zaman/Uzay Sinyali Çizim Fonksiyonu
void grafikCiz(Mat& img, const vector<double>& vec, int ofsetY, Scalar renk) {
    line(img, Point(0, ofsetY), Point(vec.size(), ofsetY), Scalar(200, 200, 200), 1);
    for (int i = 1; i < vec.size(); i++) {
        Point p1(i - 1, ofsetY - (int)vec[i - 1]);
        Point p2(i, ofsetY - (int)vec[i]);
        line(img, p1, p2, renk, 2);
    }
}

int main() {
    srand(time(0));
    int boyut = 512; 
    
    // 1. Sinyal 1'i Oluştur (Frekans: 50, Genlik: 12) ve Gürültü Ekle
    vector<double> sinyal1(boyut, 0.0);
    sinusUret(sinyal1, 12.0, 50.0, 0.0);
    gurultuEkle(sinyal1, 12.0, 0.5);

    // 2. Sinyal 2'yi Oluştur (Frekans: 30, Genlik: 5) ve Gürültü Ekle
    vector<double> sinyal2(boyut, 0.0);
    sinusUret(sinyal2, 5.0, 30.0, 0.0);
    gurultuEkle(sinyal2, 5.0, 0.5);

    // 3. Ayrı Ayrı DFT Analizlerini Yap
    vector<double> harmonik1 = hesaplaDFT(sinyal1);
    vector<double> harmonik2 = hesaplaDFT(sinyal2);

    // 4. İki Sinyali Topla (Süperpozisyon)
    vector<double> toplamSinyal(boyut, 0.0);
    for(int i = 0; i < boyut; i++) {
        toplamSinyal[i] = sinyal1[i] + sinyal2[i];
    }

    // 5. Toplam Sinyalin DFT Analizini Yap
    vector<double> toplamHarmonik = hesaplaDFT(toplamSinyal);

    // --- GÖRSELLEŞTİRME ---
    Mat ekran(800, boyut, CV_8UC3, Scalar(255, 255, 255));
    
    // Ölçekleme için toplam spektrumdaki en yüksek değeri bul
    double maxGenel = *max_element(toplamHarmonik.begin(), toplamHarmonik.end());

    // 1. Grafik: Sinyal 1'in DFT'si (F=50)
    spektrumCiz(ekran, harmonik1, 150, maxGenel, Scalar(255, 0, 0));
    putText(ekran, "Sinyal 1 DFT (f=50, A=12)", Point(10, 20), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(0,0,0), 2);

    // 2. Grafik: Sinyal 2'nin DFT'si (F=30)
    spektrumCiz(ekran, harmonik2, 350, maxGenel, Scalar(0, 150, 0));
    putText(ekran, "Sinyal 2 DFT (f=30, A=5)", Point(10, 220), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(0,0,0), 2);

    // 3. Grafik: Toplam Sinyalin Zaman Grafiği (Karmaşık Yapı)
    grafikCiz(ekran, toplamSinyal, 550, Scalar(100, 100, 100));
    putText(ekran, "Toplam Sinyal (Zaman Ekseninde Karma ve Gurultulu)", Point(10, 420), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(0,0,0), 2);

    // 4. Grafik: Toplam Sinyalin DFT'si
    spektrumCiz(ekran, toplamHarmonik, 750, maxGenel, Scalar(0, 0, 255));
    putText(ekran, "Toplam Sinyal DFT (f=30 ve f=50 tepeleri bir arada)", Point(10, 620), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(0,0,0), 2);

    imwrite("output_images/hafta7_toplam_dft.jpg", ekran);
    cout << "DFT islemleri tamamlandi. Gorseller output_images klasorune kaydedildi." << endl;

    return 0;
}