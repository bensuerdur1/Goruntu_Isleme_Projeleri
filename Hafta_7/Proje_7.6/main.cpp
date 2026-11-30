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

// --- GÖREV 6: FREKANS FİLTRESİ VE GERİ DÖNÜŞÜM (IDFT) FONKSİYONU ---
vector<double> frekansFiltresi(const vector<double>& girdiSinyali, double esikDegeri) {
    int boyut = girdiSinyali.size();
    
    // 1. Sinyali DFT için hazırla (Gerçek ve Sanal kısımlar)
    Mat gercekKisim(1, boyut, CV_32F);
    for(int i = 0; i < boyut; i++) gercekKisim.at<float>(0, i) = girdiSinyali[i];
    
    Mat sanalKisim = Mat::zeros(1, boyut, CV_32F);
    vector<Mat> kanallar = {gercekKisim, sanalKisim};
    Mat kompleksSinyal;
    merge(kanallar, kompleksSinyal);

    // 2. İleri DFT (Frekans uzayına geçiş)
    dft(kompleksSinyal, kompleksSinyal);
    split(kompleksSinyal, kanallar);

    // 3. Harmonik vektörü (genlikleri) hesapla
    Mat genlikMatrisi;
    magnitude(kanallar[0], kanallar[1], genlikMatrisi);

    // 4. FİLTRELEME: Eşik değerinin altındakileri sıfırla (Gürültüyü sil)
    for(int i = 0; i < boyut; i++) {
        if(genlikMatrisi.at<float>(0, i) < esikDegeri) {
            kanallar[0].at<float>(0, i) = 0.0f; // Gerçek kısmı sıfırla
            kanallar[1].at<float>(0, i) = 0.0f; // Sanal kısmı sıfırla
        }
    }

    // 5. Temizlenmiş kanalları tekrar birleştir
    merge(kanallar, kompleksSinyal);

    // 6. Ters DFT (IDFT - Zaman uzayına geri dönüş) 
    // DFT_SCALE: Değerleri orijinal boyutuna küçültür
    // DFT_REAL_OUTPUT: Sonucun sadece gerçek sayılardan oluşacağını belirtir
    Mat tersDftSonucu;
    idft(kompleksSinyal, tersDftSonucu, DFT_SCALE | DFT_REAL_OUTPUT);

    // 7. Sonucu tekrar C++ vektörüne dönüştür
    vector<double> temizlenmisVektor(boyut, 0.0);
    for(int i = 0; i < boyut; i++) {
        temizlenmisVektor[i] = tersDftSonucu.at<float>(0, i);
    }

    return temizlenmisVektor;
}

// Grafik Çizim Fonksiyonu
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
    
    // 5. Görevdeki sinyalleri oluştur ve gürültü ekle
    vector<double> sinyal1(boyut, 0.0), sinyal2(boyut, 0.0);
    sinusUret(sinyal1, 12.0, 50.0, 0.0);
    gurultuEkle(sinyal1, 12.0, 0.5); // %50 gürültü

    sinusUret(sinyal2, 5.0, 30.0, 0.0);
    gurultuEkle(sinyal2, 5.0, 0.5); // %50 gürültü

    // İki sinyali topla (Karmaşık ve gürültülü veri)
    vector<double> toplamSinyal(boyut, 0.0);
    for(int i = 0; i < boyut; i++) {
        toplamSinyal[i] = sinyal1[i] + sinyal2[i];
    }

    // --- FREKANS FİLTRESİNİ UYGULA ---
    // Eşik değeri: Gürültü genlikleri genelde küçük kalırken, 
    // f=30 ve f=50 tepe noktaları çok yüksek çıkar. 
    // Eşiği 500 olarak belirleyip küçük titreşimleri siliyoruz.
    double esik = 500.0;
    vector<double> temizSinyal = frekansFiltresi(toplamSinyal, esik);

    // --- GÖRSELLEŞTİRME ---
    Mat ekran(500, boyut, CV_8UC3, Scalar(255, 255, 255));
    
    // Üstte: Orijinal Gürültülü Sinyal
    grafikCiz(ekran, toplamSinyal, 150, Scalar(0, 0, 255));
    putText(ekran, "Filtre Oncesi: Gurultulu Toplam Sinyal", Point(10, 20), FONT_HERSHEY_SIMPLEX, 0.6, Scalar(0,0,0), 2);

    // Altta: Filtrelenmiş ve Yeniden Üretilmiş Sinyal
    grafikCiz(ekran, temizSinyal, 350, Scalar(255, 0, 0));
    putText(ekran, "Filtre Sonrasi: Frekans Filtresi ile Temizlenmis Sinyal (IDFT)", Point(10, 220), FONT_HERSHEY_SIMPLEX, 0.6, Scalar(0,0,0), 2);

    imwrite("output_images/hafta7_frekans_filtresi.jpg", ekran);
    cout << "Frekans filtreleme ve geri donusum tamamlandi. Gorsel kaydedildi." << endl;

    return 0;
}