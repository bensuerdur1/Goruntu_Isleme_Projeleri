#include <iostream>
#include <vector>
#include <string>
#include <chrono>
#include <iomanip>
#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>

using namespace std;
using namespace cv;

// =========================================================================
// 1. KENDİ YAZDIĞIMIZ SSD (Sum of Squared Differences) FONKSİYONU
// =========================================================================
Mat my_ssd(const Mat& image, const Mat& templ) {
    int outRows = image.rows - templ.rows + 1;
    int outCols = image.cols - templ.cols + 1;
    Mat ssdMap(outRows, outCols, CV_32FC1);

    Mat imgF, tmplF;
    image.convertTo(imgF, CV_64F);
    templ.convertTo(tmplF, CV_64F);

    Mat diff, sqDiff;
    for (int y = 0; y < outRows; ++y) {
        for (int x = 0; x < outCols; ++x) {
            Mat roi = imgF(Rect(x, y, templ.cols, templ.rows));
            absdiff(roi, tmplF, diff);
            multiply(diff, diff, sqDiff);
            ssdMap.at<float>(y, x) = static_cast<float>(sum(sqDiff)[0]);
        }
    }
    return ssdMap;
}

// =========================================================================
// 2. KENDİ YAZDIĞIMIZ NCC (Zero-Normalized Cross-Correlation) FONKSİYONU
// =========================================================================
Mat my_ncc(const Mat& image, const Mat& templ) {
    int outRows = image.rows - templ.rows + 1;
    int outCols = image.cols - templ.cols + 1;
    Mat nccMap(outRows, outCols, CV_32FC1);

    Mat imgF, tmplF;
    image.convertTo(imgF, CV_64F);
    templ.convertTo(tmplF, CV_64F);

    Scalar tMean, tStd;
    meanStdDev(tmplF, tMean, tStd);
    Mat tmplZero = tmplF - tMean[0];
    double tmplNorm = norm(tmplZero, NORM_L2);

    Scalar wMean, wStd;
    for (int y = 0; y < outRows; ++y) {
        for (int x = 0; x < outCols; ++x) {
            Mat roi = imgF(Rect(x, y, templ.cols, templ.rows));
            meanStdDev(roi, wMean, wStd);
            Mat roiZero = roi - wMean[0];
            double roiNorm = norm(roiZero, NORM_L2);

            double denom = tmplNorm * roiNorm;
            nccMap.at<float>(y, x) = (denom > 1e-12)
                ? static_cast<float>(tmplZero.dot(roiZero) / denom)
                : 0.0f;
        }
    }
    return nccMap;
}

Mat colorizeScoreMap(const Mat& scoreMap, const string& label, Point bestLoc) {
    Mat norm8U, colored;
    normalize(scoreMap, norm8U, 0, 255, NORM_MINMAX, CV_8UC1);
    applyColorMap(norm8U, colored, COLORMAP_JET);
    circle(colored, bestLoc, 8, Scalar(255, 255, 255), 2, LINE_AA);
    putText(colored, label, Point(10, 26), FONT_HERSHEY_SIMPLEX, 0.62,
            Scalar(255, 255, 255), 2, LINE_AA);
    return colored;
}

vector<Rect> detectWithNMS(const Mat& simMap, Size tmplSize,
                           float scoreThresh, float nmsThresh, vector<float>& outScores) {
    vector<Rect> boxes;
    vector<float> scores;

    for (int r = 0; r < simMap.rows; ++r) {
        const float* rowPtr = simMap.ptr<float>(r);
        for (int c = 0; c < simMap.cols; ++c) {
            if (rowPtr[c] >= scoreThresh) {
                boxes.emplace_back(c, r, tmplSize.width, tmplSize.height);
                scores.push_back(rowPtr[c]);
            }
        }
    }

    vector<int> keepIndices;
    if (!boxes.empty()) {
        dnn::NMSBoxes(boxes, scores, scoreThresh, nmsThresh, keepIndices);
    }

    vector<Rect> finalBoxes;
    outScores.clear();
    for (int idx : keepIndices) {
        finalBoxes.push_back(boxes[idx]);
        outScores.push_back(scores[idx]);
    }
    return finalBoxes;
}

int main() {
    Mat fiksturA = imread("input_images/fikstur_A.png", IMREAD_GRAYSCALE);
    Mat fiksturB = imread("input_images/fikstur_B.png", IMREAD_GRAYSCALE);
    Mat sablon   = imread("input_images/sablon_parca.png", IMREAD_GRAYSCALE);

    if (fiksturA.empty() || fiksturB.empty() || sablon.empty()) {
        cout << "Hata: input_images klasorundeki goruntuler okunamadi!" << endl;
        return -1;
    }

    // =====================================================================
    // BÖLÜM 1: my_ssd & my_ncc vs OpenCV TM_SQDIFF & TM_CCOEFF_NORMED
    // =====================================================================
    auto t1 = chrono::high_resolution_clock::now();
    Mat resMySSD = my_ssd(fiksturA, sablon);
    double msMySSD = chrono::duration<double, milli>(chrono::high_resolution_clock::now() - t1).count();

    t1 = chrono::high_resolution_clock::now();
    Mat resCvSSD;
    matchTemplate(fiksturA, sablon, resCvSSD, TM_SQDIFF);
    double msCvSSD = chrono::duration<double, milli>(chrono::high_resolution_clock::now() - t1).count();

    t1 = chrono::high_resolution_clock::now();
    Mat resMyNCC = my_ncc(fiksturA, sablon);
    double msMyNCC = chrono::duration<double, milli>(chrono::high_resolution_clock::now() - t1).count();

    t1 = chrono::high_resolution_clock::now();
    Mat resCvNCC;
    matchTemplate(fiksturA, sablon, resCvNCC, TM_CCOEFF_NORMED);
    double msCvNCC = chrono::duration<double, milli>(chrono::high_resolution_clock::now() - t1).count();

    // Piksel farkı hesaplamaları
    Mat diffSSD, diffNCC, normMySSD, normCvSSD, diffSSDNorm;
    absdiff(resMySSD, resCvSSD, diffSSD);
    absdiff(resMyNCC, resCvNCC, diffNCC);

    normalize(resMySSD, normMySSD, 0.0, 1.0, NORM_MINMAX, CV_32FC1);
    normalize(resCvSSD, normCvSSD, 0.0, 1.0, NORM_MINMAX, CV_32FC1);
    absdiff(normMySSD, normCvSSD, diffSSDNorm);

    double maxDiffSSD = 0.0, maxDiffNCC = 0.0;
    minMaxLoc(diffSSD, nullptr, &maxDiffSSD);
    minMaxLoc(diffNCC, nullptr, &maxDiffNCC);

    Point minLocMySSD, minLocCvSSD, maxLocMyNCC, maxLocCvNCC;
    minMaxLoc(resMySSD, nullptr, nullptr, &minLocMySSD, nullptr);
    minMaxLoc(resCvSSD, nullptr, nullptr, &minLocCvSSD, nullptr);
    minMaxLoc(resMyNCC, nullptr, nullptr, nullptr, &maxLocMyNCC);
    minMaxLoc(resCvNCC, nullptr, nullptr, nullptr, &maxLocCvNCC);

    cout << "==========================================================================================" << endl;
    cout << "1. my_ssd & my_ncc vs OPENCV (TM_SQDIFF & TM_CCOEFF_NORMED) KARSILASTIRMASI" << endl;
    cout << "==========================================================================================" << endl;
    cout << left << setw(26) << "Fonksiyon"
         << " | " << setw(14) << "Sure (ms)"
         << " | " << setw(16) << "Max Ham Fark"
         << " | " << setw(16) << "Ort. Norm Fark"
         << " | " << "En Iyi Konum" << endl;
    cout << "------------------------------------------------------------------------------------------" << endl;
    cout << left << setw(26) << "my_ssd"
         << " | " << fixed << setprecision(2) << setw(11) << msMySSD << " ms"
         << " | " << setw(16) << "-"
         << " | " << setw(16) << "-"
         << " | (" << minLocMySSD.x << ", " << minLocMySSD.y << ")" << endl;
    cout << left << setw(26) << "cv::TM_SQDIFF"
         << " | " << fixed << setprecision(2) << setw(11) << msCvSSD << " ms"
         << " | " << scientific << setprecision(2) << setw(16) << maxDiffSSD
         << " | " << setw(16) << mean(diffSSDNorm)[0]
         << " | (" << minLocCvSSD.x << ", " << minLocCvSSD.y << ")" << endl;
    cout << "------------------------------------------------------------------------------------------" << endl;
    cout << left << setw(26) << "my_ncc"
         << " | " << fixed << setprecision(2) << setw(11) << msMyNCC << " ms"
         << " | " << setw(16) << "-"
         << " | " << setw(16) << "-"
         << " | (" << maxLocMyNCC.x << ", " << maxLocMyNCC.y << ")" << endl;
    cout << left << setw(26) << "cv::TM_CCOEFF_NORMED"
         << " | " << fixed << setprecision(2) << setw(11) << msCvNCC << " ms"
         << " | " << scientific << setprecision(2) << setw(16) << maxDiffNCC
         << " | " << setw(16) << mean(diffNCC)[0]
         << " | (" << maxLocCvNCC.x << ", " << maxLocCvNCC.y << ")" << endl;
    cout << "==========================================================================================" << endl << endl;

    // 2x2 Skor Haritası Karşılaştırması
    Mat p1 = colorizeScoreMap(resMySSD, format("my_ssd (%.1f ms)", msMySSD), minLocMySSD);
    Mat p2 = colorizeScoreMap(resCvSSD, format("TM_SQDIFF (%.1f ms)", msCvSSD), minLocCvSSD);
    Mat p3 = colorizeScoreMap(resMyNCC, format("my_ncc (%.1f ms)", msMyNCC), maxLocMyNCC);
    Mat p4 = colorizeScoreMap(resCvNCC, format("TM_CCOEFF_NORMED (%.1f ms)", msCvNCC), maxLocCvNCC);

    Mat topRow, botRow, grid2x2;
    hconcat(vector<Mat>{p1, p2}, topRow);
    hconcat(vector<Mat>{p3, p4}, botRow);
    vconcat(vector<Mat>{topRow, botRow}, grid2x2);
    imwrite("output_images/1_my_fonksiyonlar_vs_opencv.jpg", grid2x2);

    // =====================================================================
    // BÖLÜM 2: FIKSTUR_B ÜZERİNDE my_ssd VE my_ncc DENEYİ (EĞİMLİ IŞIK)
    // =====================================================================
    t1 = chrono::high_resolution_clock::now();
    Mat bMySSD = my_ssd(fiksturB, sablon);
    double msBMySSD = chrono::duration<double, milli>(chrono::high_resolution_clock::now() - t1).count();

    t1 = chrono::high_resolution_clock::now();
    Mat bMyNCC = my_ncc(fiksturB, sablon);
    double msBMyNCC = chrono::duration<double, milli>(chrono::high_resolution_clock::now() - t1).count();

    // SSD hata matrisini [0, 1] benzerlik skoruna dönüştür
    Mat bMySSDSim;
    normalize(bMySSD, bMySSDSim, 0.0, 1.0, NORM_MINMAX, CV_32FC1);
    bMySSDSim = Scalar::all(1.0) - bMySSDSim;

    vector<float> scoresSSD, scoresNCC;
    vector<Rect> boxesSSD = detectWithNMS(bMySSDSim, sablon.size(), 0.80f, 0.30f, scoresSSD);
    vector<Rect> boxesNCC = detectWithNMS(bMyNCC,    sablon.size(), 0.80f, 0.30f, scoresNCC);

    cout << "==========================================================================================" << endl;
    cout << "2. FIKSTUR_B UZERINDE my_ssd VE my_ncc DENEYI (EGIMLI ISIK DAYANIKLILIGI)" << endl;
    cout << "==========================================================================================" << endl;
    cout << fixed << setprecision(2);
    cout << "my_ssd Sure : " << msBMySSD << " ms | NMSBoxes Tespit Sayisi (Esik=0.80): " << boxesSSD.size() << endl;
    cout << "my_ncc Sure : " << msBMyNCC << " ms | NMSBoxes Tespit Sayisi (Esik=0.80): " << boxesNCC.size() << endl;
    cout << "==========================================================================================" << endl;

    Mat fiksturBColor = imread("input_images/fikstur_B.png", IMREAD_COLOR);
    Mat visSSD = fiksturBColor.clone();
    for (size_t i = 0; i < boxesSSD.size(); ++i) {
        rectangle(visSSD, boxesSSD[i], Scalar(0, 140, 255), 2);
        putText(visSSD, format("%.2f", scoresSSD[i]), Point(boxesSSD[i].x + 4, boxesSSD[i].y + 18),
                FONT_HERSHEY_SIMPLEX, 0.45, Scalar(0, 140, 255), 2, LINE_AA);
    }
    putText(visSSD, "my_ssd (Esik 0.80) | Tespit: " + to_string(boxesSSD.size()),
            Point(12, 28), FONT_HERSHEY_SIMPLEX, 0.65, Scalar(0, 140, 255), 2, LINE_AA);

    Mat visNCC = fiksturBColor.clone();
    for (size_t i = 0; i < boxesNCC.size(); ++i) {
        rectangle(visNCC, boxesNCC[i], Scalar(0, 220, 0), 2);
        putText(visNCC, format("%.2f", scoresNCC[i]), Point(boxesNCC[i].x + 4, boxesNCC[i].y + 18),
                FONT_HERSHEY_SIMPLEX, 0.45, Scalar(0, 220, 0), 2, LINE_AA);
    }
    putText(visNCC, "my_ncc (Esik 0.80) | Tespit: " + to_string(boxesNCC.size()),
            Point(12, 28), FONT_HERSHEY_SIMPLEX, 0.65, Scalar(0, 220, 0), 2, LINE_AA);

    Mat sideBySide;
    hconcat(vector<Mat>{visSSD, visNCC}, sideBySide);
    imwrite("output_images/2_fikstur_B_my_ssd_vs_my_ncc.jpg", sideBySide);

    return 0;
}