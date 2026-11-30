#include <iostream>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;

// --- GÖREV 7: 2-BOYUTLU DFT FONKSİYONU ---
Mat hesapla2D_DFT(const Mat& resim) {
    // 1. DFT işleminin hızlı çalışması için resim boyutlarını en uygun (optimal) boyuta genişlet
    Mat genisletilmisResim;
    int m = getOptimalDFTSize(resim.rows);
    int n = getOptimalDFTSize(resim.cols);
    // Alt ve sağ kenarlara siyah (0) pikseller ekleyerek boyutu tamamla
    copyMakeBorder(resim, genisletilmisResim, 0, m - resim.rows, 0, n - resim.cols, BORDER_CONSTANT, Scalar::all(0));

    // 2. Karmaşık sayılar için 2 kanallı matris oluştur (Kanal 1: Gerçek, Kanal 2: Sanal)
    Mat kanallar[] = {Mat_<float>(genisletilmisResim), Mat::zeros(genisletilmisResim.size(), CV_32F)};
    Mat kompleksResim;
    merge(kanallar, 2, kompleksResim);

    // 3. 2 Boyutlu Ayrık Fourier Dönüşümünü (DFT) uygula
    dft(kompleksResim, kompleksResim);

    // 4. Harmonik Spektrumu (Büyüklük/Magnitude) hesapla
    split(kompleksResim, kanallar); 
    Mat harmonikMatris;
    magnitude(kanallar[0], kanallar[1], harmonikMatris);

    // 5. Görselleştirme için Logaritmik Dönüşüm yap 
    // (Yüksek frekanslar çok küçük çıktığı için logaritma almadan ekranda siyah bir boşluk görürüz)
    harmonikMatris += Scalar::all(1);
    log(harmonikMatris, harmonikMatris);

    // 6. Matrisi kırp (Eğer tek sayılı bir boyut eklendiyse düzelt)
    harmonikMatris = harmonikMatris(Rect(0, 0, harmonikMatris.cols & -2, harmonikMatris.rows & -2));

    // 7. Düşük frekansları (merkezi enerjiyi) resmin tam ortasına kaydırma işlemi
    int cx = harmonikMatris.cols / 2;
    int cy = harmonikMatris.rows / 2;
    Mat q0(harmonikMatris, Rect(0, 0, cx, cy));   // Sol Üst
    Mat q1(harmonikMatris, Rect(cx, 0, cx, cy));  // Sağ Üst
    Mat q2(harmonikMatris, Rect(0, cy, cx, cy));  // Sol Alt
    Mat q3(harmonikMatris, Rect(cx, cy, cx, cy)); // Sağ Alt

    Mat gecici; 
    q0.copyTo(gecici); q3.copyTo(q0); gecici.copyTo(q3); // Sol Üst ile Sağ Altı yer değiştir
    q1.copyTo(gecici); q2.copyTo(q1); gecici.copyTo(q2); // Sağ Üst ile Sol Altı yer değiştir

    // 8. 0 ile 1 arasına normalize edip 8-bit (0-255) gri seviye resim formatına çevir
    normalize(harmonikMatris, harmonikMatris, 0, 1, NORM_MINMAX);
    harmonikMatris.convertTo(harmonikMatris, CV_8UC1, 255);

    return harmonikMatris;
}

int main() {
    // 1. Resmi gri seviye olarak oku
    string imgPath = "input_images/g_i_image2.jpg"; // Daha önce kullandığınız sisli dağ resmi
    Mat orijinalResim = imread(imgPath, IMREAD_GRAYSCALE);

    if (orijinalResim.empty()) {
        cout << "Goruntu okunamadi!" << endl;
        return -1;
    }

    // 2. Yazdığımız fonksiyonu çağırarak 2B Harmonik Matrisi elde et
    Mat harmonikSpektrum = hesapla2D_DFT(orijinalResim);

    // 3. Sonuçları kaydet
    imwrite("output_images/hafta7_2D_DFT_spektrum.jpg", harmonikSpektrum);
    cout << "2-Boyutlu DFT islemi tamamlandi. Spektrum goruntusu kaydedildi." << endl;

    return 0;
}