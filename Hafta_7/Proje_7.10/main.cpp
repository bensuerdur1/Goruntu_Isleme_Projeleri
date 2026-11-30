#include <iostream>
#include <opencv2/opencv.hpp>
#include <cmath>

using namespace std;
using namespace cv;

// --- GÜRÜLTÜ EKLEME ---
void gaussGurultusuEkle(const Mat& girdi, Mat& cikti, double kuvvet) {
    Mat gurultu(girdi.size(), CV_16S);
    randn(gurultu, 0, kuvvet);
    Mat gecici;
    girdi.convertTo(gecici, CV_16S);
    add(gecici, gurultu, gecici);
    gecici.convertTo(cikti, girdi.type());
}

// --- FİLTRE MASKESİ OLUŞTURUCU ---
// filterType: 0 (Low-Pass), 1 (High-Pass), 2 (Band-Pass), 3 (Band-Reject)
Mat filtreMaskesiOlustur(Size boyut, int filtreTipi, double D0, double D1 = 0) {
    Mat maske(boyut, CV_32F, Scalar(0));
    Point merkez(boyut.width / 2, boyut.height / 2);
    
    for (int y = 0; y < boyut.height; y++) {
        for (int x = 0; x < boyut.width; x++) {
            double mesafe = norm(Point(x, y) - merkez);
            
            if (filtreTipi == 0 && mesafe <= D0) maske.at<float>(y, x) = 1.0;          // Low-Pass
            else if (filtreTipi == 1 && mesafe > D0) maske.at<float>(y, x) = 1.0;      // High-Pass
            else if (filtreTipi == 2 && mesafe >= D0 && mesafe <= D1) maske.at<float>(y, x) = 1.0; // Band-Pass
            else if (filtreTipi == 3 && (mesafe < D0 || mesafe > D1)) maske.at<float>(y, x) = 1.0; // Band-Reject
        }
    }
    return maske;
}

// --- FREKANS UZAYINDA FİLTRE UYGULAMA VE IDFT ---
Mat filtreUygula(const Mat& girdiResmi, const Mat& maske) {
    Mat genisletilmis;
    int m = getOptimalDFTSize(girdiResmi.rows);
    int n = getOptimalDFTSize(girdiResmi.cols);
    copyMakeBorder(girdiResmi, genisletilmis, 0, m - girdiResmi.rows, 0, n - girdiResmi.cols, BORDER_CONSTANT, Scalar::all(0));

    Mat kanallar[] = {Mat_<float>(genisletilmis), Mat::zeros(genisletilmis.size(), CV_32F)};
    Mat kompleksResim;
    merge(kanallar, 2, kompleksResim);
    dft(kompleksResim, kompleksResim);

    // Spektrumu ortala
    int cx = genisletilmis.cols / 2, cy = genisletilmis.rows / 2;
    Mat q0(kompleksResim, Rect(0, 0, cx, cy)), q1(kompleksResim, Rect(cx, 0, cx, cy));
    Mat q2(kompleksResim, Rect(0, cy, cx, cy)), q3(kompleksResim, Rect(cx, cy, cx, cy));
    Mat gecici;
    q0.copyTo(gecici); q3.copyTo(q0); gecici.copyTo(q3);
    q1.copyTo(gecici); q2.copyTo(q1); gecici.copyTo(q2);

    // Maskeyi iki kanala genişlet ve frekanslarla çarp
    Mat maskeKanallari[] = {maske, maske};
    Mat kompleksMaske;
    merge(maskeKanallari, 2, kompleksMaske);
    mulSpectrums(kompleksResim, kompleksMaske, kompleksResim, 0);

    // Spektrumu geri kaydır
    q0.copyTo(gecici); q3.copyTo(q0); gecici.copyTo(q3);
    q1.copyTo(gecici); q2.copyTo(q1); gecici.copyTo(q2);

    // Ters Fourier (IDFT)
    idft(kompleksResim, kompleksResim, DFT_SCALE | DFT_REAL_OUTPUT);
    
    // Orijinal boyuta kırp ve görüntü formatına çevir
    Mat sonuc = kompleksResim(Rect(0, 0, girdiResmi.cols, girdiResmi.rows));
    normalize(sonuc, sonuc, 0, 255, NORM_MINMAX);
    sonuc.convertTo(sonuc, CV_8UC1);

    return sonuc;
}

// Görseli tabloya eklemek için yardımcı fonksiyon
void tabloyaEkle(Mat& tablo, const Mat& resim, int satir, int sutun, const string& baslik) {
    Mat renkli;
    cvtColor(resim, renkli, COLOR_GRAY2BGR);
    putText(renkli, baslik, Point(10, 25), FONT_HERSHEY_SIMPLEX, 0.7, Scalar(0, 0, 255), 2);
    renkli.copyTo(tablo(Rect(sutun * resim.cols, satir * resim.rows, resim.cols, resim.rows)));
}

int main() {
    Mat orj = imread("output_images/orijinal_zone_plate.jpg", IMREAD_GRAYSCALE);
    if (orj.empty()) { cout << "Hata: Görüntü bulunamadı!" << endl; return -1; }

    // 1. Gürültülü Görüntüyü Üret
    Mat gurultulu;
    gaussGurultusuEkle(orj, gurultulu, 30.0);

    // 2. Optimum DFT Boyutu İçin Maskeleri Hazırla
    Size optBoyut(getOptimalDFTSize(orj.cols), getOptimalDFTSize(orj.rows));
    
    Mat maskeLPF = filtreMaskesiOlustur(optBoyut, 0, 60);       // Low-Pass (r=60)
    Mat maskeHPF = filtreMaskesiOlustur(optBoyut, 1, 30);       // High-Pass (r=30)
    Mat maskeBPF = filtreMaskesiOlustur(optBoyut, 2, 30, 90);   // Band-Pass (30-90 arası)
    Mat maskeBRF = filtreMaskesiOlustur(optBoyut, 3, 30, 90);   // Band-Reject (30-90 hariç)

    // 3. Filtreleri Uygula
    Mat sonucLPF = filtreUygula(gurultulu, maskeLPF);
    Mat sonucHPF = filtreUygula(gurultulu, maskeHPF);
    Mat sonucBPF = filtreUygula(gurultulu, maskeBPF);
    Mat sonucBRF = filtreUygula(gurultulu, maskeBRF);

    // 4. Görselleştirme (2x3 Tablo)
    Mat tablo(orj.rows * 2, orj.cols * 3, CV_8UC3, Scalar(0,0,0));
    tabloyaEkle(tablo, orj, 0, 0, "1. Orijinal");
    tabloyaEkle(tablo, gurultulu, 0, 1, "2. Gurultulu");
    tabloyaEkle(tablo, sonucLPF, 0, 2, "3. Low-Pass Filter");
    tabloyaEkle(tablo, sonucHPF, 1, 0, "4. High-Pass Filter");
    tabloyaEkle(tablo, sonucBPF, 1, 1, "5. Band-Pass Filter");
    tabloyaEkle(tablo, sonucBRF, 1, 2, "6. Band-Reject Filter");

    imwrite("output_images/hafta7_filtre_analizi.jpg", tablo);
    cout << "Filtreleme tamamlandi. 'hafta7_filtre_analizi.jpg' kaydedildi." << endl;

    return 0;
}
/*
=======================================================================
GÖREV 10 RAPORU: FREKANS FİLTRELERİNİN ETKİLERİ
=======================================================================
- Low-Pass Filter (Alçak Geçiren): Sadece merkezdeki düşük frekansları 
  geçirir. Genel parlaklığı (DC bileşeni sıfır noktasında olduğu için) korur. 
  Yüksek frekanslı rastgele gürültüyü çok başarılı şekilde temizler, ancak 
  keskin kenar geçişlerini yumuşattığı için (blur) görüntü bulanıklaşır.
- High-Pass Filter (Yüksek Geçiren): Merkeze yakın düşük frekansları keser. 
  DC (sıfır frekans) bileşeni engellendiği için resmin genel parlaklığı düşer 
  ve koyulaşır. Sadece ani değişimleri (keskin kenarları) ön plana çıkarır. 
  Gürültü de yüksek frekanslı olduğu için gürültüyü silmez, aksine vurgular.
- Band-Pass Filter (Bant Geçiren): Sadece belirlenen bir frekans aralığını 
  geçirir. Resmin genel parlaklığı kaybolur, sadece seçilen kalınlıktaki 
  halkalar (kenarlar) ve o aralığa düşen gürültü belirginleşir. 
- Band-Reject Filter (Bant Söndüren): Belirlenen aralığı silip diğer tüm 
  frekansları korur. Görüntünün genel parlaklığı korunur ve çok keskin detaylar 
  kalır; ancak filtrenin sildiği o özel frekans bandındaki dokular kaybolur.
=======================================================================
*/