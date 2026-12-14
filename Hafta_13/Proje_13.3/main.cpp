#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include <iomanip>
#include <stdexcept>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;

// =========================================================================
// 1. ÖZNİTELİK VEKTÖRÜ ÇIKARMA (96 Boyutlu L2-Normalize BGR Renk Histogramı)
// =========================================================================
vector<float> extractColorHistFeature(const Mat& roiBgr, int binsPerChannel = 32) {
    vector<Mat> bgrPlanes;
    split(roiBgr, bgrPlanes);

    float range[] = {0.0f, 256.0f};
    const float* histRange[] = {range};

    Mat histB, histG, histR;
    calcHist(&bgrPlanes[0], 1, 0, Mat(), histB, 1, &binsPerChannel, histRange, true, false);
    calcHist(&bgrPlanes[1], 1, 0, Mat(), histG, 1, &binsPerChannel, histRange, true, false);
    calcHist(&bgrPlanes[2], 1, 0, Mat(), histR, 1, &binsPerChannel, histRange, true, false);

    Mat rawFeatureMat, normFeatureMat;
    vconcat(vector<Mat>{histB, histG, histR}, rawFeatureMat);
    normalize(rawFeatureMat, normFeatureMat, 1.0, 0.0, NORM_L2);

    return vector<float>(normFeatureMat.begin<float>(), normFeatureMat.end<float>());
}

// =========================================================================
// 2. YAKINLIK ÖLÇÜTÜ A: KOSİNÜS BENZERLİĞİ (Cosine Similarity)
// [0, 1] aralığında skor üretir; 1.0'a yaklaştıkça yakınlık artar.
// =========================================================================
double cosineSimilarity(const vector<float>& v1, const vector<float>& v2) {
    if (v1.size() != v2.size()) {
        throw invalid_argument("Oznitelik vektorlerinin boyutlari esit olmalidir!");
    }

    double dotProduct = 0.0;
    double normSq1 = 0.0;
    double normSq2 = 0.0;

    for (size_t i = 0; i < v1.size(); ++i) {
        double a = static_cast<double>(v1[i]);
        double b = static_cast<double>(v2[i]);
        dotProduct += a * b;
        normSq1 += a * a;
        normSq2 += b * b;
    }

    double denom = sqrt(normSq1) * sqrt(normSq2);
    if (denom < 1e-12) {
        return 0.0;
    }
    return dotProduct / denom;
}

// =========================================================================
// 3. YAKINLIK ÖLÇÜTÜ B: ÖKLİD UZAKLIĞI (Euclidean Distance / L2 Mesafesi)
// 0.0'a yaklaştıkça iki vektör birbirine daha yakındır.
// =========================================================================
double euclideanDistance(const vector<float>& v1, const vector<float>& v2) {
    if (v1.size() != v2.size()) {
        throw invalid_argument("Oznitelik vektorlerinin boyutlari esit olmalidir!");
    }

    double sumSq = 0.0;
    for (size_t i = 0; i < v1.size(); ++i) {
        double diff = static_cast<double>(v1[i]) - static_cast<double>(v2[i]);
        sumSq += diff * diff;
    }
    return sqrt(sumSq);
}

int main() {
    Mat image = imread("input_images/fikstur_A.png", IMREAD_COLOR);
    if (image.empty()) {
        cout << "Hata: input_images/fikstur_A.png okunamadi!" << endl;
        return -1;
    }

    Rect imgBounds(0, 0, image.cols, image.rows);

    // Karşılaştırılacak 3 farklı ROI bölgesi
    Rect roiRef   = Rect(66, 176, 68, 68)  & imgBounds; // Referans dolu cep
    Rect roiSame  = Rect(176, 176, 68, 68) & imgBounds; // Aynı tip başka bir dolu cep
    Rect roiEmpty = Rect(396, 176, 68, 68) & imgBounds; // Boş cep (farklı doku/renk)

    vector<float> featRef   = extractColorHistFeature(image(roiRef));
    vector<float> featSame  = extractColorHistFeature(image(roiSame));
    vector<float> featEmpty = extractColorHistFeature(image(roiEmpty));

    double simSelf  = cosineSimilarity(featRef, featRef);
    double distSelf = euclideanDistance(featRef, featRef);

    double simSame  = cosineSimilarity(featRef, featSame);
    double distSame = euclideanDistance(featRef, featSame);

    double simEmpty  = cosineSimilarity(featRef, featEmpty);
    double distEmpty = euclideanDistance(featRef, featEmpty);

    cout << "==========================================================================================" << endl;
    cout << "HAFTA 13 - GOREV 3: IKI OZNITELIK VEKTORUNUN YAKINLIK OLCUMU (" << featRef.size() << " Boyutlu Vektor)" << endl;
    cout << "==========================================================================================" << endl;
    cout << left << setw(34) << "Karsilastirma Cifti"
         << " | " << setw(20) << "Kosinus Benzerligi"
         << " | " << setw(18) << "Oklid Uzakligi"
         << " | " << "Yakinlik Durumu" << endl;
    cout << "------------------------------------------------------------------------------------------" << endl;
    cout << fixed << setprecision(4);
    cout << left << setw(34) << "ROI 1 (Ref) vs ROI 1 (Kendisi)"
         << " | " << setw(20) << simSelf
         << " | " << setw(18) << distSelf
         << " | Ozdes (Tam Eslesme)" << endl;
    cout << left << setw(34) << "ROI 1 (Ref) vs ROI 2 (Dolu Cep)"
         << " | " << setw(20) << simSame
         << " | " << setw(18) << distSame
         << " | Cok Yakin (Ayni Parca)" << endl;
    cout << left << setw(34) << "ROI 1 (Ref) vs ROI 3 (Bos Cep)"
         << " | " << setw(20) << simEmpty
         << " | " << setw(18) << distEmpty
         << " | Uzak (Farkli Bolge)" << endl;
    cout << "==========================================================================================" << endl;

    // Görselleştirme
    Mat vis = image.clone();
    rectangle(vis, roiRef, Scalar(255, 180, 0), 3);
    putText(vis, "ROI 1 (Referans)", Point(roiRef.x, max(22, roiRef.y - 8)),
            FONT_HERSHEY_SIMPLEX, 0.50, Scalar(255, 180, 0), 2, LINE_AA);

    rectangle(vis, roiSame, Scalar(0, 220, 0), 3);
    putText(vis, format("ROI 2 | Cos: %.3f | Dist: %.3f", simSame, distSame),
            Point(roiSame.x, max(22, roiSame.y - 8)),
            FONT_HERSHEY_SIMPLEX, 0.48, Scalar(0, 220, 0), 2, LINE_AA);

    rectangle(vis, roiEmpty, Scalar(0, 60, 255), 3);
    putText(vis, format("ROI 3 | Cos: %.3f | Dist: %.3f", simEmpty, distEmpty),
            Point(roiEmpty.x, max(22, roiEmpty.y - 8)),
            FONT_HERSHEY_SIMPLEX, 0.48, Scalar(0, 60, 255), 2, LINE_AA);

    imwrite("output_images/1_vektor_yakinlik_karsilastirma.jpg", vis);
    cout << "Gorsel cikti output_images/1_vektor_yakinlik_karsilastirma.jpg olarak kaydedildi." << endl;

    return 0;
}