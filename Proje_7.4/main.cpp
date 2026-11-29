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

// --- GÖREV 4: DFT HESAPLAMA FONKSİYONU ---
vector<double> hesaplaDFT(const vector<double>& girdiSinyali) {
    int boyut = girdiSinyali.size();
    
    // 1. C++ Vektörünü OpenCV Matrisine (Sadece Gerçek Kısım) çevir
    Mat gercekKisim(1, boyut, CV_32F);
    for(int i = 0; i < boyut; i++) {
        gercekKisim.at<float>(0, i) = girdiSinyali[i];
    }

    // 2. DFT işlemi karmaşık sayılar (Gerçek + Sanal) bekler. 
    // Sanal kısmı 0'larla doldurup iki matrisi birleştiriyoruz.
    Mat sanalKisim = Mat::zeros(1, boyut, CV_32F);
    vector<Mat> kanallar = {gercekKisim, sanalKisim};
    Mat dftGirdisi;
    merge(kanallar, dftGirdisi);

    // 3. Ayrık Fourier Dönüşümünü (DFT) uygula
    Mat dftCiktisi;
    dft(dftGirdisi, dftCiktisi);

    // 4. Çıktıyı tekrar Gerçek ve Sanal olarak ayır
    split(dftCiktisi, kanallar);

    // 5. Harmonik (Genlik/Magnitude) değerini hesapla: sqrt(Re^2 + Im^2)
    Mat genlikMatrisi;
    magnitude(kanallar[0], kanallar[1], genlikMatrisi);

    // 6. Matrisi tekrar C++ vektörüne (Harmonik Vektör) dönüştür
    vector<double> harmonikVektor(boyut, 0.0);
    for(int i = 0; i < boyut; i++) {
        harmonikVektor[i] = genlikMatrisi.at<float>(0, i);
    }

    return harmonikVektor;
}

// Grafik çizdirme yardımcı fonksiyonu
void spektrumCiz(Mat& img, const vector<double>& vec, int ofsetY, double maxGenlik, Scalar renk) {
    // DFT sonuçları simetrik olduğu için spektrumun sadece ilk yarısını çiziyoruz
    int yariBoyut = vec.size() / 2;
    line(img, Point(0, ofsetY), Point(yariBoyut * 2, ofsetY), Scalar(200, 200, 200), 1);
    
    for (int i = 1; i < yariBoyut; i++) { 
        int h1 = (int)((vec[i-1] / maxGenlik) * 150); // Ekrana sığması için ölçekleme
        int h2 = (int)((vec[i] / maxGenlik) * 150);
        
        Point p1((i - 1) * 2, ofsetY - h1); // x ekseninde daha geniş görünsün diye * 2
        Point p2(i * 2, ofsetY - h2);
        line(img, p1, p2, renk, 2);
    }
}

int main() {
    int boyut = 512; // 2'nin kuvveti (2^9)
    double genlik = 100.0;
    
    // Temel ve gürültülü sinyalleri oluştur
    vector<double> temizSinyal(boyut, 0.0);
    sinusUret(temizSinyal, genlik, 3.0, 0.0); // Frekans = 3
    
    vector<double> gurultuluSinyal = temizSinyal; 
    gurultuEkle(gurultuluSinyal, genlik, 0.5); // %50 gürültü eklendi

    // DFT fonksiyonuna gönderip harmonik vektörleri al
    vector<double> temizHarmonik = hesaplaDFT(temizSinyal);
    vector<double> gurultuluHarmonik = hesaplaDFT(gurultuluSinyal);

    // Çizim ölçeklendirmesi için maksimum değeri bul
    double maxGenel = *max_element(temizHarmonik.begin(), temizHarmonik.end());

    // --- GÖRSELLEŞTİRME ---
    Mat ekran(650, boyut, CV_8UC3, Scalar(255, 255, 255));

    // Temiz Sinyal DFT Grafiği
    spektrumCiz(ekran, temizHarmonik, 280, maxGenel, Scalar(255, 0, 0));
    putText(ekran, "Temiz Sinyal DFT (Sadece frekans 3'te dik bir tepe var)", Point(10, 30), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(0,0,0), 2);

    // Gürültülü Sinyal DFT Grafiği
    spektrumCiz(ekran, gurultuluHarmonik, 600, maxGenel, Scalar(0, 0, 255));
    putText(ekran, "Gurultulu Sinyal DFT (Zeminde beyaz gurultu dagilimi var)", Point(10, 350), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(0,0,0), 2);

    imwrite("output_images/hafta7_dft_karsilastirma.jpg", ekran);
    cout << "DFT islemleri tamamlandi. Gorseller output_images klasorune kaydedildi." << endl;

    return 0;
}