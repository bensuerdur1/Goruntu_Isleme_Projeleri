#include <iostream>
#include <vector>
#include <string>
#include <iomanip>
#include <opencv2/opencv.hpp>

using namespace std;
using namespace cv;

// Verilen ROI görüntüsünden BGR renk histogramı tabanlı 1B öznitelik vektörü çıkarır
vector<float> extractColorHistFeature(const Mat& roiBgr, int binsPerChannel,
                                      Mat& outHistB, Mat& outHistG, Mat& outHistR) {
    vector<Mat> bgrPlanes;
    split(roiBgr, bgrPlanes);

    float range[] = {0.0f, 256.0f};
    const float* histRange[] = {range};

    calcHist(&bgrPlanes[0], 1, 0, Mat(), outHistB, 1, &binsPerChannel, histRange, true, false);
    calcHist(&bgrPlanes[1], 1, 0, Mat(), outHistG, 1, &binsPerChannel, histRange, true, false);
    calcHist(&bgrPlanes[2], 1, 0, Mat(), outHistR, 1, &binsPerChannel, histRange, true, false);

    // 3 kanalın histogramını tek bir sütun matrisinde birleştir: (3 * binsPerChannel) x 1
    Mat rawFeatureMat, normFeatureMat;
    vconcat(vector<Mat>{outHistB, outHistG, outHistR}, rawFeatureMat);

    // ROI alanından (piksel sayısından) bağımsız olması için L2 normalizasyonu uygula
    normalize(rawFeatureMat, normFeatureMat, 1.0, 0.0, NORM_L2);

    return vector<float>(normFeatureMat.begin<float>(), normFeatureMat.end<float>());
}

// B, G, R histogramlarını çizgi grafiği olarak görselleştirir
Mat drawHistogramPlot(const Mat& histB, const Mat& histG, const Mat& histR,
                      int width, int height, int bins) {
    Mat plot(height, width, CV_8UC3, Scalar(24, 24, 28));

    Mat bNorm, gNorm, rNorm;
    int marginTop = 45, marginBottom = 35, marginSide = 30;
    int plotH = height - marginTop - marginBottom;
    int plotW = width - 2 * marginSide;

    normalize(histB, bNorm, 0, plotH, NORM_MINMAX);
    normalize(histG, gNorm, 0, plotH, NORM_MINMAX);
    normalize(histR, rNorm, 0, plotH, NORM_MINMAX);

    // Arka plan ızgara çizgileri
    for (int i = 0; i <= 4; ++i) {
        int y = marginTop + (plotH * i) / 4;
        line(plot, Point(marginSide, y), Point(width - marginSide, y), Scalar(55, 55, 62), 1);
    }

    double binStep = static_cast<double>(plotW) / max(1, bins - 1);
    for (int i = 1; i < bins; ++i) {
        int x1 = marginSide + cvRound((i - 1) * binStep);
        int x2 = marginSide + cvRound(i * binStep);

        int yB1 = height - marginBottom - cvRound(bNorm.at<float>(i - 1));
        int yB2 = height - marginBottom - cvRound(bNorm.at<float>(i));
        line(plot, Point(x1, yB1), Point(x2, yB2), Scalar(255, 130, 40), 2, LINE_AA);

        int yG1 = height - marginBottom - cvRound(gNorm.at<float>(i - 1));
        int yG2 = height - marginBottom - cvRound(gNorm.at<float>(i));
        line(plot, Point(x1, yG1), Point(x2, yG2), Scalar(60, 220, 80), 2, LINE_AA);

        int yR1 = height - marginBottom - cvRound(rNorm.at<float>(i - 1));
        int yR2 = height - marginBottom - cvRound(rNorm.at<float>(i));
        line(plot, Point(x1, yR1), Point(x2, yR2), Scalar(60, 70, 255), 2, LINE_AA);
    }

    putText(plot, "ROI Renk Histogrami (B / G / R - 32 Bin)", Point(marginSide, 28),
            FONT_HERSHEY_SIMPLEX, 0.62, Scalar(240, 240, 240), 2, LINE_AA);
    putText(plot, "Bin 0", Point(marginSide, height - 12),
            FONT_HERSHEY_SIMPLEX, 0.45, Scalar(180, 180, 180), 1, LINE_AA);
    putText(plot, "Bin " + to_string(bins - 1), Point(width - marginSide - 48, height - 12),
            FONT_HERSHEY_SIMPLEX, 0.45, Scalar(180, 180, 180), 1, LINE_AA);

    return plot;
}

int main() {
    Mat image = imread("input_images/fikstur_A.png", IMREAD_COLOR);
    if (image.empty()) {
        cout << "Hata: input_images/fikstur_A.png okunamadi!" << endl;
        return -1;
    }

    // Analiz edilecek ROI (Region of Interest) dikdörtgenini tanımla ve görüntü sınırlarına sabitle
    Rect roiRect(60, 60, 190, 190);
    roiRect = roiRect & Rect(0, 0, image.cols, image.rows);

    Mat roiImg = image(roiRect);

    int binsPerChannel = 32;
    Mat histB, histG, histR;
    vector<float> featureVector = extractColorHistFeature(roiImg, binsPerChannel, histB, histG, histR);

    double l2Norm = norm(featureVector, NORM_L2);

    cout << "=========================================================================================" << endl;
    cout << "HAFTA 13 - GOREV 2: ROI RENK HISTOGRAMI OZNITELIK VEKTORU (FEATURE VECTOR)" << endl;
    cout << "=========================================================================================" << endl;
    cout << "Goruntu Boyutu          : " << image.cols << " x " << image.rows << " px" << endl;
    cout << "Secilen ROI (x, y, w, h): (" << roiRect.x << ", " << roiRect.y << ", "
         << roiRect.width << ", " << roiRect.height << ") -> "
         << (roiRect.width * roiRect.height) << " piksel" << endl;
    cout << "Kanal Basina Bin Sayisi : " << binsPerChannel << " (B, G, R kanallari)" << endl;
    cout << "Oznitelik Vektor Boyutu : " << featureVector.size() << " eleman (1 x " << featureVector.size() << ")" << endl;
    cout << fixed << setprecision(4);
    cout << "L2 Norm (Birim Uzunluk) : " << l2Norm << endl;
    cout << "-----------------------------------------------------------------------------------------" << endl;
    cout << "Oznitelik Vektoru Degerleri (L2 Normalize):" << endl;

    const char* chNames[3] = {"B Kanali [0..31] ", "G Kanali [32..63]", "R Kanali [64..95]"};
    for (int c = 0; c < 3; ++c) {
        cout << "  " << chNames[c] << ": [";
        for (int b = 0; b < binsPerChannel; ++b) {
            cout << setprecision(3) << featureVector[c * binsPerChannel + b];
            if (b < binsPerChannel - 1) cout << ", ";
        }
        cout << "]" << endl;
    }
    cout << "=========================================================================================" << endl;

    // Görsel çıktı: Sol tarafta ROI işaretli görüntü, sağ tarafta renk histogramı grafiği
    Mat leftVis = image.clone();
    rectangle(leftVis, roiRect, Scalar(0, 220, 0), 3);
    putText(leftVis, format("ROI (%d,%d,%d,%d)", roiRect.x, roiRect.y, roiRect.width, roiRect.height),
            Point(roiRect.x, max(24, roiRect.y - 10)),
            FONT_HERSHEY_SIMPLEX, 0.58, Scalar(0, 220, 0), 2, LINE_AA);

    Mat rightVis = drawHistogramPlot(histB, histG, histR, leftVis.cols, leftVis.rows, binsPerChannel);

    Mat combined;
    hconcat(vector<Mat>{leftVis, rightVis}, combined);
    imwrite("output_images/1_roi_renk_histogrami.jpg", combined);
    cout << "Gorsel cikti output_images/1_roi_renk_histogrami.jpg olarak kaydedildi." << endl;

    return 0;
}