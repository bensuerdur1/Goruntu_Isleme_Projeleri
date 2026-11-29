#include <iostream>
#include <opencv2/opencv.hpp>
#include <cmath>

using namespace std;
using namespace cv;

// --- GÖREV 8'DEN GELEN GÜRÜLTÜ FONKSİYONLARI ---
void gaussGurultusuEkle(const Mat& girdi, Mat& cikti, double kuvvet) {
    Mat gurultu(girdi.size(), CV_16S);
    randn(gurultu, 0, kuvvet); 
    Mat gecici;
    girdi.convertTo(gecici, CV_16S); 
    add(gecici, gurultu, gecici);    
    gecici.convertTo(cikti, girdi.type()); 
}

void tuzBiberGurultusuEkle(const Mat& girdi, Mat& cikti, double oran) {
    cikti = girdi.clone();
    int bozulacakPikselSayisi = (cikti.rows * cikti.cols) * oran;
    for (int i = 0; i < bozulacakPikselSayisi; ++i) {
        cikti.at<uchar>(rand() % cikti.rows, rand() % cikti.cols) = (rand() % 2 == 0) ? 0 : 255;
    }
}

// --- ZNCC (Zero Mean Normalized Cross Correlation) HESAPLAMA ---
double hesaplaZNCC(const Mat& img1, const Mat& img2) {
    Mat f1, f2;
    img1.convertTo(f1, CV_32F);
    img2.convertTo(f2, CV_32F);

    Scalar mean1, stddev1, mean2, stddev2;
    meanStdDev(f1, mean1, stddev1);
    meanStdDev(f2, mean2, stddev2);

    // Ortalamayı çıkar (Zero Mean)
    f1 -= mean1[0];
    f2 -= mean2[0];

    // Pay: (I1 - u1) * (I2 - u2) toplamı
    double pay = sum(f1.mul(f2))[0];
    // Payda: Karelerin toplamının karekökü
    double payda = sqrt(sum(f1.mul(f1))[0] * sum(f2.mul(f2))[0]);

    if (payda == 0) return 0.0;
    return pay / payda;
}

// --- FREKANS FİLTRESİ (ALÇAK GEÇİREN) VE IDFT ---
Mat filtreleVeIDFT(const Mat& girdiResmi, int yaricap) {
    Mat padded;
    int m = getOptimalDFTSize(girdiResmi.rows);
    int n = getOptimalDFTSize(girdiResmi.cols);
    copyMakeBorder(girdiResmi, padded, 0, m - girdiResmi.rows, 0, n - girdiResmi.cols, BORDER_CONSTANT, Scalar::all(0));

    Mat planes[] = {Mat_<float>(padded), Mat::zeros(padded.size(), CV_32F)};
    Mat complexI;
    merge(planes, 2, complexI);
    dft(complexI, complexI);

    // Spektrumu ortala
    int cx = padded.cols / 2;
    int cy = padded.rows / 2;
    Mat q0(complexI, Rect(0, 0, cx, cy)), q1(complexI, Rect(cx, 0, cx, cy));
    Mat q2(complexI, Rect(0, cy, cx, cy)), q3(complexI, Rect(cx, cy, cx, cy));
    Mat tmp;
    q0.copyTo(tmp); q3.copyTo(q0); tmp.copyTo(q3);
    q1.copyTo(tmp); q2.copyTo(q1); tmp.copyTo(q2);

    // Alçak Geçiren Filtre Maskesi Oluştur (Sadece merkezdeki düşük frekansları tut)
    Mat mask = Mat::zeros(padded.size(), CV_32F);
    circle(mask, Point(cx, cy), yaricap, Scalar(1), -1); // Merkezde beyaz daire
    
    // Maskeyi gerçek ve sanal kanallara uygula
    Mat maskKanallari[] = {mask, mask};
    Mat kompleksMaske;
    merge(maskKanallari, 2, kompleksMaske);
    mulSpectrums(complexI, kompleksMaske, complexI, 0); // Filtreleme işlemi

    // Spektrumu geri kaydır
    q0.copyTo(tmp); q3.copyTo(q0); tmp.copyTo(q3);
    q1.copyTo(tmp); q2.copyTo(q1); tmp.copyTo(q2);

    // IDFT (Ters Fourier Dönüşümü)
    Mat tersDönüsüm;
    idft(complexI, tersDönüsüm, DFT_SCALE | DFT_REAL_OUTPUT);

    // Orijinal boyuta kırp ve 0-255 arasına çek
    Mat kirpilmis = tersDönüsüm(Rect(0, 0, girdiResmi.cols, girdiResmi.rows));
    Mat sonuc;
    normalize(kirpilmis, sonuc, 0, 255, NORM_MINMAX);
    sonuc.convertTo(sonuc, CV_8UC1);

    return sonuc;
}

int main() {
    srand(time(0));
    // Önceki görevdeki yapay görüntünüzü kullanıyoruz (hocanızın istediği)
    Mat orijinal = imread("input_images/g_i_image.jpg", IMREAD_GRAYSCALE);
    if (orijinal.empty()) { cout << "Hata: Goruntu bulunamadi!" << endl; return -1; }

    Mat gaussResmi, tuzBiberResmi;
    gaussGurultusuEkle(orijinal, gaussResmi, 30.0);
    tuzBiberGurultusuEkle(orijinal, tuzBiberResmi, 0.05);

    // Yarıçap (Radius) değeri filtre şiddetidir. Gürültüyü silmek için düşük frekansları (merkezi) koruyoruz.
    Mat kurtarilmisGauss = filtreleVeIDFT(gaussResmi, 150); 
    Mat kurtarilmisTuzBiber = filtreleVeIDFT(tuzBiberResmi, 150);

    // ZNCC Metriği Hesaplamaları
    double znccGauss = hesaplaZNCC(orijinal, kurtarilmisGauss);
    double znccTuzBiber = hesaplaZNCC(orijinal, kurtarilmisTuzBiber);

    cout << "\n--- ZNCC METRIGI SONUCLARI (-1 ile 1 arasi, 1'e ne kadar yakinsa o kadar iyi) ---" << endl;
    cout << "Orijinal vs Kurtarilmis Gauss ZNCC     : " << znccGauss << endl;
    cout << "Orijinal vs Kurtarilmis Tuz-Biber ZNCC : " << znccTuzBiber << endl;

    // Görsel kanıtları kaydet
    imwrite("output_images/hafta7_kurtarilmis_gauss.jpg", kurtarilmisGauss);
    imwrite("output_images/hafta7_kurtarilmis_tuz_biber.jpg", kurtarilmisTuzBiber);

    return 0;
}
/*
=======================================================================
GÖREV 9 RAPORU: GÖRÜNTÜ BENZERLİK METRİKLERİ VE KIYASLAMASI
=======================================================================
Alçak geçiren filtre (Low-Pass) ile gürültüden temizlenen görüntülerin, 
orijinal (Yapay Test) görüntüye benzerliği ZNCC metriği ile ölçülmüş 
ve her iki gürültü tipi için de ~0.71 skor elde edilmiştir. Pikseller 
arası benzerliği ölçmek için kullanılabilecek metrikler şunlardır:

1. ZNCC (Zero Mean Normalized Cross-Correlation)
- Avantajı: Görüntünün ortalama değerini sıfıra çektiği için aydınlanma 
  ve kontrast değişimlerine karşı oldukça dirençlidir.
- Dezavantajı: Karekök ve çapraz çarpım işlemleri barındırdığı için 
  matematiksel maliyeti yüksek ve çalışma süresi uzundur.

2. MSE (Mean Squared Error - Hata Kareler Ortalaması)
- Avantajı: Formülü basittir, hesaplaması çok hızlıdır. Türevlenebilir 
  olduğu için optimizasyon problemlerinde kolayca kullanılır.
- Dezavantajı: İnsan gözünün algısını yansıtmaz. Hataların karesini 
  aldığı için, Tuz-Biber gibi anlık piksel sıçramalarını aşırı abartır.

3. PSNR (Peak Signal-to-Noise Ratio)
- Avantajı: Görüntü işleme ve sıkıştırma literatüründe evrensel bir 
  standarttır, farklı algoritmaların performansını kıyaslamayı sağlar.
- Dezavantajı: Temelini MSE'den aldığı için tıpkı MSE gibi yapısal 
  bütünlüğü (örneğin resimdeki hafif bir kaymayı) doğru değerlendiremez.

4. SSIM (Structural Similarity Index)
- Avantajı: İnsan görsel sistemine en yakın değerlendirmeyi yapar. Resmi 
  sadece tekil pikseller olarak değil; parlaklık, kontrast ve yapısal 
  bütünlük olarak üç ayrı bileşende inceler.
- Dezavantajı: Algoritması çok karmaşıktır, sistem kaynaklarını ve 
  hesaplama süresini diğer tüm metriklerden daha fazla tüketir.
=======================================================================
*/