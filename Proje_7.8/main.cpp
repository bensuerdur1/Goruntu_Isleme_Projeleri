#include <iostream>
#include <cstdlib>
#include <ctime>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;

// --- 7. GÖREVDEN GELEN 2-BOYUTLU DFT FONKSİYONU ---
Mat hesapla2D_DFT(const Mat& resim) {
    Mat genisletilmisResim;
    int m = getOptimalDFTSize(resim.rows);
    int n = getOptimalDFTSize(resim.cols);
    copyMakeBorder(resim, genisletilmisResim, 0, m - resim.rows, 0, n - resim.cols, BORDER_CONSTANT, Scalar::all(0));

    Mat kanallar[] = {Mat_<float>(genisletilmisResim), Mat::zeros(genisletilmisResim.size(), CV_32F)};
    Mat kompleksResim;
    merge(kanallar, 2, kompleksResim);

    dft(kompleksResim, kompleksResim);

    split(kompleksResim, kanallar);
    Mat harmonikMatris;
    magnitude(kanallar[0], kanallar[1], harmonikMatris);

    harmonikMatris += Scalar::all(1);
    log(harmonikMatris, harmonikMatris);

    harmonikMatris = harmonikMatris(Rect(0, 0, harmonikMatris.cols & -2, harmonikMatris.rows & -2));

    int cx = harmonikMatris.cols / 2;
    int cy = harmonikMatris.rows / 2;
    Mat q0(harmonikMatris, Rect(0, 0, cx, cy));
    Mat q1(harmonikMatris, Rect(cx, 0, cx, cy));
    Mat q2(harmonikMatris, Rect(0, cy, cx, cy));
    Mat q3(harmonikMatris, Rect(cx, cy, cx, cy));

    Mat gecici;
    q0.copyTo(gecici); q3.copyTo(q0); gecici.copyTo(q3);
    q1.copyTo(gecici); q2.copyTo(q1); gecici.copyTo(q2);

    normalize(harmonikMatris, harmonikMatris, 0, 1, NORM_MINMAX);
    harmonikMatris.convertTo(harmonikMatris, CV_8UC1, 255);

    return harmonikMatris;
}

// --- GÖREV 8: GAUSS GÜRÜLTÜSÜ EKLEME FONKSİYONU ---
// Parametre: Kuvvet (Standart Sapma)
void gaussGurultusuEkle(const Mat& girdi, Mat& cikti, double kuvvet) {
    // Aynı boyutta, negatif değerleri de tutabilen bir matris oluştur
    Mat gurultu(girdi.size(), CV_16S);
    // OpenCV'nin hazır fonksiyonu ile Normal (Gauss) dağılımlı rastgele sayılar üret
    randn(gurultu, 0, kuvvet); 
    
    Mat gecici;
    girdi.convertTo(gecici, CV_16S); // Taşmaları önlemek için 16-bit'e çevir
    add(gecici, gurultu, gecici);    // Resmi ve gürültüyü topla
    gecici.convertTo(cikti, girdi.type()); // Tekrar 8-bit'e (0-255 arasına) sınırla
}

// --- GÖREV 8: TUZ VE BİBER (SALT & PEPPER) GÜRÜLTÜSÜ EKLEME FONKSİYONU ---
// Parametre: Oran (0.0 ile 1.0 arası, resmin yüzde kaçı bozulacak)
void tuzBiberGurultusuEkle(const Mat& girdi, Mat& cikti, double oran) {
    cikti = girdi.clone();
    int toplamPiksel = cikti.rows * cikti.cols;
    int bozulacakPikselSayisi = toplamPiksel * oran;

    for (int i = 0; i < bozulacakPikselSayisi; ++i) {
        int r = rand() % cikti.rows;
        int c = rand() % cikti.cols;
        // Rastgele 0 (Biber/Siyah) veya 255 (Tuz/Beyaz) ata
        cikti.at<uchar>(r, c) = (rand() % 2 == 0) ? 0 : 255;
    }
}

int main() {
    srand(time(0));
    string imgPath = "input_images/g_i_image.jpg"; 
    Mat orijinal = imread(imgPath, IMREAD_GRAYSCALE);

    if (orijinal.empty()) {
        cout << "Goruntu okunamadi!" << endl;
        return -1;
    }

    // Gürültülü resimleri oluştur
    Mat gaussResmi, tuzBiberResmi;
    gaussGurultusuEkle(orijinal, gaussResmi, 30.0); 
    tuzBiberGurultusuEkle(orijinal, tuzBiberResmi, 0.05); 

    // Her üç resmin 2D DFT Harmonik Matrisini hesapla
    Mat orijinalDFT = hesapla2D_DFT(orijinal);
    Mat gaussDFT = hesapla2D_DFT(gaussResmi);
    Mat tuzBiberDFT = hesapla2D_DFT(tuzBiberResmi);

    // --- HATA ÇÖZÜMÜ: DFT Sonuçlarının Boyutlarını Orijinale Eşitle ---
    resize(orijinalDFT, orijinalDFT, orijinal.size());
    resize(gaussDFT, gaussDFT, orijinal.size());
    resize(tuzBiberDFT, tuzBiberDFT, orijinal.size());

    // Görselleştirme (Büyük bir tabloda yan yana birleştirme)
    Mat karsilastirmaEkrani(orijinal.rows * 3, orijinal.cols * 2, CV_8UC1, Scalar(0));
    
    // Sol Sütun: Uzay (Zaman) Görüntüleri
    orijinal.copyTo(karsilastirmaEkrani(Rect(0, 0, orijinal.cols, orijinal.rows)));
    gaussResmi.copyTo(karsilastirmaEkrani(Rect(0, orijinal.rows, orijinal.cols, orijinal.rows)));
    tuzBiberResmi.copyTo(karsilastirmaEkrani(Rect(0, orijinal.rows * 2, orijinal.cols, orijinal.rows)));

    // Sağ Sütun: Frekans (DFT) Görüntüleri
    orijinalDFT.copyTo(karsilastirmaEkrani(Rect(orijinal.cols, 0, orijinal.cols, orijinal.rows)));
    gaussDFT.copyTo(karsilastirmaEkrani(Rect(orijinal.cols, orijinal.rows, orijinal.cols, orijinal.rows)));
    tuzBiberDFT.copyTo(karsilastirmaEkrani(Rect(orijinal.cols, orijinal.rows * 2, orijinal.cols, orijinal.rows)));

    // Çıktıyı kaydet
    imwrite("output_images/hafta7_gurultu_ve_dft_karsilastirmasi.jpg", karsilastirmaEkrani);
    cout << "Resimler uretildi ve spektrum karsilastirma tablosu kaydedildi." << endl;

    return 0;
}