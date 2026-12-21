#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <opencv2/opencv.hpp>
#include <opencv2/ml.hpp>

namespace fs = std::filesystem;
using namespace std;
using namespace cv;

// =========================================================================
// 1. HAFTA 13 GOREV 3'TEKI YAKINLIK OLCUTLERI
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

enum class DistanceMetric {
    EUCLIDEAN,
    COSINE
};

struct EvalResult {
    int k = 1;
    double accCustomEuc = 0.0;
    double accCustomCos = 0.0;
    double accOpenCV = 0.0;
    int correctCustomEuc = 0;
    int correctCustomCos = 0;
    int correctOpenCV = 0;
    int agreeEucVsOpenCV = 0;
    int agreeEucVsCos = 0;
    double timeCustomEucMs = 0.0;
    double timeCustomCosMs = 0.0;
    double timeOpenCVMs = 0.0;
    double maxDistDiffVsOpenCV = 0.0;
    vector<int> predsCustomEuc;
    vector<int> predsCustomCos;
    vector<int> predsOpenCV;
    vector<vector<int>> cmCustomEuc;
    vector<vector<int>> cmOpenCV;
};

// =========================================================================
// 2. PROJE 14.2 BINARY MATRIS VE LABEL MAP OKUYUCULAR
// =========================================================================
bool loadMatrixBinary(const fs::path& path, Mat& mat) {
    ifstream in(path, ios::binary);
    if (!in.is_open()) return false;

    int32_t rows = 0, cols = 0, type = 0;
    in.read(reinterpret_cast<char*>(&rows), sizeof(int32_t));
    in.read(reinterpret_cast<char*>(&cols), sizeof(int32_t));
    in.read(reinterpret_cast<char*>(&type), sizeof(int32_t));
    if (!in.good() || rows <= 0 || cols <= 0) return false;

    mat.create(rows, cols, type);
    size_t totalBytes = static_cast<size_t>(mat.total()) * mat.elemSize();
    in.read(reinterpret_cast<char*>(mat.data), static_cast<streamsize>(totalBytes));
    return in.good();
}

vector<string> loadLabelMap(const fs::path& csvPath) {
    map<int, string> idToName;
    ifstream in(csvPath);
    if (!in.is_open()) return {};

    string line;
    bool isHeader = true;
    while (getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        if (isHeader) {
            isHeader = false;
            continue;
        }
        stringstream ss(line);
        string idStr, name;
        if (!getline(ss, idStr, ',') || !getline(ss, name)) continue;
        idToName[stoi(idStr)] = name;
    }

    vector<string> names;
    for (int id = 0; id < static_cast<int>(idToName.size()); ++id) {
        if (idToName.count(id) == 0) return {};
        names.push_back(idToName[id]);
    }
    return names;
}

vector<vector<float>> matToVectors(const Mat& mat) {
    Mat cont = mat.isContinuous() ? mat : mat.clone();
    vector<vector<float>> rows(cont.rows, vector<float>(cont.cols));
    for (int r = 0; r < cont.rows; ++r) {
        memcpy(rows[r].data(), cont.ptr<float>(r),
               static_cast<size_t>(cont.cols) * sizeof(float));
    }
    return rows;
}

vector<int> matLabelsToVector(const Mat& labels) {
    Mat cont = labels.isContinuous() ? labels : labels.clone();
    vector<int> out(cont.rows);
    for (int r = 0; r < cont.rows; ++r) {
        out[r] = static_cast<int>(cont.at<int32_t>(r, 0));
    }
    return out;
}

// =========================================================================
// 3. OZEL (CUSTOM) EN YAKIN KOMSU SINIFLANDIRICI
// =========================================================================
vector<int> predictCustomKNN(const vector<vector<float>>& trainX,
                             const vector<int>& trainY,
                             const vector<vector<float>>& testX,
                             int k,
                             int numClasses,
                             DistanceMetric metric,
                             vector<vector<double>>* outTopKDists = nullptr) {
    const int nTrain = static_cast<int>(trainX.size());
    const int nTest  = static_cast<int>(testX.size());
    const int kEff   = max(1, min(k, nTrain));

    vector<int> preds(nTest, 0);
    if (outTopKDists != nullptr) {
        outTopKDists->assign(nTest, vector<double>(kEff, 0.0));
    }

    vector<pair<double, int>> distIdx(nTrain);

    for (int i = 0; i < nTest; ++i) {
        for (int j = 0; j < nTrain; ++j) {
            double d = 0.0;
            if (metric == DistanceMetric::EUCLIDEAN) {
                d = euclideanDistance(testX[i], trainX[j]);
            } else {
                // Benzerlik [0, 1] -> kucuk olan daha yakin olsun diye uzakliga cevir
                d = 1.0 - cosineSimilarity(testX[i], trainX[j]);
            }
            distIdx[j] = {d, j};
        }

        // En kucuk k uzakligi basa al (esit uzaklikta indeks sirasini koru)
        partial_sort(distIdx.begin(), distIdx.begin() + kEff, distIdx.end(),
                     [](const pair<double, int>& a, const pair<double, int>& b) {
                         if (a.first != b.first) return a.first < b.first;
                         return a.second < b.second;
                     });

        vector<int> votes(numClasses, 0);
        vector<double> closestDist(numClasses, numeric_limits<double>::max());

        for (int t = 0; t < kEff; ++t) {
            double d = distIdx[t].first;
            int trainIdx = distIdx[t].second;
            int lbl = trainY[trainIdx];

            if (outTopKDists != nullptr) {
                (*outTopKDists)[i][t] = d;
            }
            if (lbl >= 0 && lbl < numClasses) {
                ++votes[lbl];
                if (d < closestDist[lbl]) {
                    closestDist[lbl] = d;
                }
            }
        }

        // Cokluk oylamasi; esitlikte en yakin komsu uzakligi kucuk olan sinifi sec
        int bestLabel = 0;
        int bestVotes = -1;
        double bestMinDist = numeric_limits<double>::max();
        for (int c = 0; c < numClasses; ++c) {
            if (votes[c] > bestVotes ||
                (votes[c] == bestVotes && closestDist[c] < bestMinDist)) {
                bestVotes = votes[c];
                bestMinDist = closestDist[c];
                bestLabel = c;
            }
        }
        preds[i] = bestLabel;
    }

    return preds;
}

// =========================================================================
// 4. DEGERLENDIRME VE GORSELLESTIRME YARDIMCILARI
// =========================================================================
int countCorrect(const vector<int>& yTrue, const vector<int>& yPred) {
    int ok = 0;
    for (size_t i = 0; i < yTrue.size(); ++i) {
        if (yTrue[i] == yPred[i]) ++ok;
    }
    return ok;
}

int countMatches(const vector<int>& a, const vector<int>& b) {
    int m = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] == b[i]) ++m;
    }
    return m;
}

vector<vector<int>> buildConfusionMatrix(const vector<int>& yTrue,
                                         const vector<int>& yPred,
                                         int numClasses) {
    vector<vector<int>> cm(numClasses, vector<int>(numClasses, 0));
    for (size_t i = 0; i < yTrue.size(); ++i) {
        if (yTrue[i] >= 0 && yTrue[i] < numClasses &&
            yPred[i] >= 0 && yPred[i] < numClasses) {
            ++cm[yTrue[i]][yPred[i]];
        }
    }
    return cm;
}

string formatConfusionMatrixText(const string& title,
                                 const vector<vector<int>>& cm,
                                 const vector<string>& classNames) {
    ostringstream oss;
    oss << title << "\n";
    oss << left << setw(13) << "Gercek\\Tahmin";
    for (const auto& name : classNames) {
        string shortName = (name.size() > 9) ? name.substr(0, 9) : name;
        oss << " | " << right << setw(9) << shortName;
    }
    oss << " | Dogruluk\n";
    oss << string(13 + classNames.size() * 12 + 11, '-') << "\n";

    for (size_t r = 0; r < classNames.size(); ++r) {
        int rowSum = 0;
        for (size_t c = 0; c < classNames.size(); ++c) rowSum += cm[r][c];
        double rowAcc = (rowSum > 0) ? (100.0 * cm[r][r] / rowSum) : 0.0;

        oss << left << setw(13) << classNames[r];
        for (size_t c = 0; c < classNames.size(); ++c) {
            oss << " | " << right << setw(9) << cm[r][c];
        }
        oss << " | " << fixed << setprecision(1) << setw(6) << rowAcc << "%\n";
    }
    return oss.str();
}

void saveAccuracyChartImage(const vector<EvalResult>& results,
                            int nTest,
                            const fs::path& outPath) {
    Mat canvas(530, 960, CV_8UC3, Scalar(24, 24, 28));

    putText(canvas,
            format("Hafta 14 Gorev 3: Custom k-NN vs cv::ml::KNearest (Test N=%d)", nTest),
            Point(38, 38), FONT_HERSHEY_SIMPLEX, 0.68, Scalar(240, 240, 240), 1, LINE_AA);

    // Renk aciklamalari (Legend)
    const Scalar colEuc(240, 175, 50);
    const Scalar colCos(95, 210, 105);
    const Scalar colOcv(65, 140, 255);

    rectangle(canvas, Rect(125, 62, 18, 14), colEuc, FILLED);
    putText(canvas, "Custom k-NN (Oklid)", Point(150, 74),
            FONT_HERSHEY_SIMPLEX, 0.45, Scalar(220, 220, 220), 1, LINE_AA);

    rectangle(canvas, Rect(365, 62, 18, 14), colCos, FILLED);
    putText(canvas, "Custom k-NN (Kosinus)", Point(390, 74),
            FONT_HERSHEY_SIMPLEX, 0.45, Scalar(220, 220, 220), 1, LINE_AA);

    rectangle(canvas, Rect(625, 62, 18, 14), colOcv, FILLED);
    putText(canvas, "cv::ml::KNearest", Point(650, 74),
            FONT_HERSHEY_SIMPLEX, 0.45, Scalar(220, 220, 220), 1, LINE_AA);

    const int plotX = 85;
    const int plotY = 120;
    const int plotW = 790;
    const int plotH = 310;

    rectangle(canvas, Rect(plotX, plotY, plotW, plotH), Scalar(34, 34, 42), FILLED);
    rectangle(canvas, Rect(plotX, plotY, plotW, plotH), Scalar(105, 105, 120), 1);

    for (int pct = 0; pct <= 100; pct += 20) {
        int y = plotY + plotH - static_cast<int>(lround((pct / 100.0) * plotH));
        line(canvas, Point(plotX, y), Point(plotX + plotW, y), Scalar(60, 60, 72), 1);
        putText(canvas, format("%d%%", pct), Point(30, y + 5),
                FONT_HERSHEY_SIMPLEX, 0.44, Scalar(190, 190, 190), 1, LINE_AA);
    }

    const int groupW = plotW / static_cast<int>(results.size());
    const int barW = 54;
    const int barGap = 10;
    const int totalGroupBarsW = 3 * barW + 2 * barGap;

    for (size_t g = 0; g < results.size(); ++g) {
        const EvalResult& r = results[g];
        int groupCenterX = plotX + static_cast<int>(g) * groupW + groupW / 2;
        int startX = groupCenterX - totalGroupBarsW / 2;

        double vals[3] = {r.accCustomEuc, r.accCustomCos, r.accOpenCV};
        Scalar cols[3] = {colEuc, colCos, colOcv};

        for (int b = 0; b < 3; ++b) {
            int h = static_cast<int>(lround((vals[b] / 100.0) * plotH));
            int bx = startX + b * (barW + barGap);
            int by = plotY + plotH - h;
            rectangle(canvas, Rect(bx, by, barW, max(1, h)), cols[b], FILLED);
            rectangle(canvas, Rect(bx, by, barW, max(1, h)), Scalar(25, 25, 30), 1);
            putText(canvas, format("%.1f", vals[b]), Point(bx + 7, by - 8),
                    FONT_HERSHEY_SIMPLEX, 0.44, Scalar(235, 235, 235), 1, LINE_AA);
        }

        double agreePct = 100.0 * r.agreeEucVsOpenCV / max(1, nTest);
        putText(canvas, format("k = %d", r.k), Point(groupCenterX - 24, plotY + plotH + 28),
                FONT_HERSHEY_SIMPLEX, 0.56, Scalar(240, 240, 240), 1, LINE_AA);
        putText(canvas, format("Uyum: %.1f%% (%d/%d)", agreePct, r.agreeEucVsOpenCV, nTest),
                Point(groupCenterX - 78, plotY + plotH + 54),
                FONT_HERSHEY_SIMPLEX, 0.42, Scalar(185, 210, 235), 1, LINE_AA);
    }

    imwrite(outPath.string(), canvas);
}

void drawSingleConfusionMatrix(Mat& canvas,
                               int originX,
                               int originY,
                               const string& title,
                               const vector<vector<int>>& cm,
                               const vector<string>& classNames) {
    const int n = static_cast<int>(classNames.size());
    const int labelW = 110;
    const int cell = 72;
    const int gridX = originX + labelW;
    const int gridY = originY;

    putText(canvas, title, Point(gridX, originY - 18),
            FONT_HERSHEY_SIMPLEX, 0.56, Scalar(240, 240, 240), 1, LINE_AA);

    for (int r = 0; r < n; ++r) {
        int rowSum = 0;
        for (int c = 0; c < n; ++c) rowSum += cm[r][c];

        // Gercek sinif etiketi
        putText(canvas, classNames[r],
                Point(originX + 4, gridY + r * cell + cell / 2 + 5),
                FONT_HERSHEY_SIMPLEX, 0.45, Scalar(220, 220, 220), 1, LINE_AA);

        for (int c = 0; c < n; ++c) {
            int count = cm[r][c];
            double ratio = (rowSum > 0) ? (static_cast<double>(count) / rowSum) : 0.0;

            Scalar bg(38, 42, 52);
            if (r == c) {
                bg = Scalar(38 + ratio * 27.0,
                            42 + ratio * 153.0,
                            52 + ratio * 48.0);
            } else if (count > 0) {
                bg = Scalar(48 + ratio * 12.0,
                            48 + ratio * 27.0,
                            65 + ratio * 155.0);
            }

            Rect rect(gridX + c * cell, gridY + r * cell, cell, cell);
            rectangle(canvas, rect, bg, FILLED);
            rectangle(canvas, rect, Scalar(85, 88, 102), 1);

            string txt = to_string(count);
            int baseLine = 0;
            Size ts = getTextSize(txt, FONT_HERSHEY_SIMPLEX, 0.62, 1, &baseLine);
            Point org(rect.x + (cell - ts.width) / 2,
                      rect.y + (cell + ts.height) / 2);
            putText(canvas, txt, org, FONT_HERSHEY_SIMPLEX, 0.62,
                    Scalar(245, 245, 245), 1, LINE_AA);
        }
    }

    // Tahmin edilen sinif etiketleri (alt kisim)
    for (int c = 0; c < n; ++c) {
        string shortName = (classNames[c].size() > 7)
                               ? classNames[c].substr(0, 6) + "."
                               : classNames[c];
        putText(canvas, shortName,
                Point(gridX + c * cell + 6, gridY + n * cell + 22),
                FONT_HERSHEY_SIMPLEX, 0.40, Scalar(215, 215, 215), 1, LINE_AA);
    }

    putText(canvas, "Tahmin Edilen Sinif",
            Point(gridX + (n * cell) / 2 - 68, gridY + n * cell + 50),
            FONT_HERSHEY_SIMPLEX, 0.44, Scalar(180, 180, 195), 1, LINE_AA);
}

void saveConfusionMatrixImage(const EvalResult& bestRes,
                              const vector<string>& classNames,
                              const fs::path& outPath) {
    Mat canvas(540, 1100, CV_8UC3, Scalar(24, 24, 28));

    putText(canvas,
            format("Karisiklik Matrisi Karsilastirmasi (En Iyi k = %d)", bestRes.k),
            Point(40, 36), FONT_HERSHEY_SIMPLEX, 0.68, Scalar(240, 240, 240), 1, LINE_AA);

    drawSingleConfusionMatrix(canvas, 40, 95,
                              format("Custom k-NN (Oklid) | %.2f%%", bestRes.accCustomEuc),
                              bestRes.cmCustomEuc, classNames);

    drawSingleConfusionMatrix(canvas, 585, 95,
                              format("cv::ml::KNearest | %.2f%%", bestRes.accOpenCV),
                              bestRes.cmOpenCV, classNames);

    imwrite(outPath.string(), canvas);
}

// =========================================================================
// 5. ANA PROGRAM
// =========================================================================
int main() {
    const fs::path featDir("../Proje_14.2/features");
    const fs::path resultsDir("results");
    const fs::path outputDir("output_images");

    fs::create_directories(resultsDir);
    fs::create_directories(outputDir);

    Mat X_train, y_train, X_test, y_test;
    if (!loadMatrixBinary(featDir / "X_train.bin", X_train) ||
        !loadMatrixBinary(featDir / "y_train.bin", y_train) ||
        !loadMatrixBinary(featDir / "X_test.bin",  X_test)  ||
        !loadMatrixBinary(featDir / "y_test.bin",  y_test)) {
        cerr << "HATA: Proje_14.2/features/*.bin dosyalari yuklenemedi! Once Proje_14.2 calistirilmalidir." << endl;
        return -1;
    }

    vector<string> classNames = loadLabelMap(featDir / "label_map.csv");
    if (classNames.empty()) {
        cerr << "HATA: Proje_14.2/features/label_map.csv okunamadi!" << endl;
        return -1;
    }

    if (X_train.type() != CV_32F || X_test.type() != CV_32F ||
        y_train.type() != CV_32S || y_test.type() != CV_32S ||
        X_train.cols != X_test.cols ||
        X_train.rows != y_train.rows || X_test.rows != y_test.rows ||
        y_train.cols != 1 || y_test.cols != 1) {
        cerr << "HATA: Matris boyut veya veri tipi uyumsuzlugu!" << endl;
        return -1;
    }

    const int nTrain = X_train.rows;
    const int nTest  = X_test.rows;
    const int numClasses = static_cast<int>(classNames.size());

    vector<vector<float>> trainVecs = matToVectors(X_train);
    vector<vector<float>> testVecs  = matToVectors(X_test);
    vector<int> trainLabels = matLabelsToVector(y_train);
    vector<int> testLabels  = matLabelsToVector(y_test);

    // OpenCV cv::ml::KNearest egitimi (yalnizca train seti kullanilir)
    Ptr<ml::KNearest> cvKnn = ml::KNearest::create();
    cvKnn->setAlgorithmType(ml::KNearest::BRUTE_FORCE);
    cvKnn->setIsClassifier(true);
    if (!cvKnn->train(X_train, ml::ROW_SAMPLE, y_train)) {
        cerr << "HATA: cv::ml::KNearest egitilemedi!" << endl;
        return -1;
    }

    const vector<int> kValues = {1, 3, 5};
    vector<EvalResult> allResults;
    allResults.reserve(kValues.size());

    ofstream reportTxt(resultsDir / "karsilastirma_raporu.txt");
    auto logLine = [&](const string& s) {
        cout << s << '\n';
        if (reportTxt.is_open()) reportTxt << s << '\n';
    };

    logLine("=====================================================================================================");
    logLine("HAFTA 14 - GOREV 3: OZEL k-NN (HAFTA 13 OLCUTLERI) vs cv::ml::KNearest (k = 1, 3, 5)");
    logLine("=====================================================================================================");
    logLine(format("Veri Boyutlari -> X_train: %d x %d (CV_32F) | X_test: %d x %d (CV_32F) | Sinif Sayisi: %d",
                   nTrain, X_train.cols, nTest, X_test.cols, numClasses));
    logLine("-----------------------------------------------------------------------------------------------------");
    logLine("  k | Custom(Oklid) | Custom(Kosinus) | OpenCV KNearest | Uyum(Euc-OCV) | Uyum(Euc-Cos) | Maks Uz.Fark");
    logLine("-----------------------------------------------------------------------------------------------------");

    int bestIdx = 0;
    for (size_t idx = 0; idx < kValues.size(); ++idx) {
        int k = kValues[idx];
        EvalResult res;
        res.k = k;

        // 1) Custom k-NN (Oklid uzakligi - Hafta 13)
        vector<vector<double>> myTopDists;
        auto t0 = chrono::steady_clock::now();
        res.predsCustomEuc = predictCustomKNN(trainVecs, trainLabels, testVecs,
                                              k, numClasses, DistanceMetric::EUCLIDEAN, &myTopDists);
        auto t1 = chrono::steady_clock::now();
        res.timeCustomEucMs = chrono::duration<double, milli>(t1 - t0).count();

        // 2) Custom k-NN (Kosinus benzerligi - Hafta 13)
        auto t2 = chrono::steady_clock::now();
        res.predsCustomCos = predictCustomKNN(trainVecs, trainLabels, testVecs,
                                              k, numClasses, DistanceMetric::COSINE);
        auto t3 = chrono::steady_clock::now();
        res.timeCustomCosMs = chrono::duration<double, milli>(t3 - t2).count();

        // 3) OpenCV cv::ml::KNearest
        cvKnn->setDefaultK(k);
        Mat cvResults, cvNeighbors, cvDists;
        auto t4 = chrono::steady_clock::now();
        cvKnn->findNearest(X_test, k, cvResults, cvNeighbors, cvDists);
        auto t5 = chrono::steady_clock::now();
        res.timeOpenCVMs = chrono::duration<double, milli>(t5 - t4).count();

        res.predsOpenCV.resize(nTest);
        double maxDiff = 0.0;
        for (int i = 0; i < nTest; ++i) {
            res.predsOpenCV[i] = static_cast<int>(lround(cvResults.at<float>(i, 0)));
            int kCheck = min(k, cvDists.cols);
            for (int t = 0; t < kCheck; ++t) {
                double cvDist = sqrt(max(0.0f, cvDists.at<float>(i, t)));
                maxDiff = max(maxDiff, fabs(cvDist - myTopDists[i][t]));
            }
        }
        res.maxDistDiffVsOpenCV = maxDiff;

        res.correctCustomEuc = countCorrect(testLabels, res.predsCustomEuc);
        res.correctCustomCos = countCorrect(testLabels, res.predsCustomCos);
        res.correctOpenCV    = countCorrect(testLabels, res.predsOpenCV);

        res.accCustomEuc = 100.0 * res.correctCustomEuc / nTest;
        res.accCustomCos = 100.0 * res.correctCustomCos / nTest;
        res.accOpenCV    = 100.0 * res.correctOpenCV / nTest;

        res.agreeEucVsOpenCV = countMatches(res.predsCustomEuc, res.predsOpenCV);
        res.agreeEucVsCos    = countMatches(res.predsCustomEuc, res.predsCustomCos);

        res.cmCustomEuc = buildConfusionMatrix(testLabels, res.predsCustomEuc, numClasses);
        res.cmOpenCV    = buildConfusionMatrix(testLabels, res.predsOpenCV, numClasses);

        char rowBuf[256];
        snprintf(rowBuf, sizeof(rowBuf),
                 "%3d | %5.2f%% (%3d) | %7.2f%% (%3d) | %7.2f%% (%3d) | %5.2f%% (%3d) | %5.2f%% (%3d) | %.2e",
                 k,
                 res.accCustomEuc, res.correctCustomEuc,
                 res.accCustomCos, res.correctCustomCos,
                 res.accOpenCV, res.correctOpenCV,
                 100.0 * res.agreeEucVsOpenCV / nTest, res.agreeEucVsOpenCV,
                 100.0 * res.agreeEucVsCos / nTest, res.agreeEucVsCos,
                 res.maxDistDiffVsOpenCV);
        logLine(rowBuf);

        if (res.accCustomEuc > allResults[bestIdx].accCustomEuc || idx == 0) {
            bestIdx = static_cast<int>(idx);
        }
        allResults.push_back(std::move(res));
    }

    logLine("-----------------------------------------------------------------------------------------------------");
    logLine("Sure Karsilastirmasi (Test Kumesi Tahmin Suresi):");
    for (const auto& r : allResults) {
        char tBuf[200];
        snprintf(tBuf, sizeof(tBuf),
                 "  k=%d -> Custom(Oklid): %7.2f ms | Custom(Kosinus): %7.2f ms | cv::ml::KNearest: %7.2f ms",
                 r.k, r.timeCustomEucMs, r.timeCustomCosMs, r.timeOpenCVMs);
        logLine(tBuf);
    }

    // Farkli tahmin orneklerini raporla (esitlik bozma davranisini gormek icin)
    logLine("-----------------------------------------------------------------------------------------------------");
    logLine("Custom(Oklid) vs cv::ml::KNearest Farkli Tahmin Detaylari:");
    for (const auto& r : allResults) {
        int diffCount = nTest - r.agreeEucVsOpenCV;
        if (diffCount == 0) {
            logLine(format("  k=%d -> Tum test orneklerinde birebir ayni tahmin uretildi (0 fark).", r.k));
            continue;
        }
        logLine(format("  k=%d -> %d farkli ornek (ilk en fazla 10 tanesi):", r.k, diffCount));
        int shown = 0;
        for (int i = 0; i < nTest && shown < 10; ++i) {
            if (r.predsCustomEuc[i] != r.predsOpenCV[i]) {
                logLine(format("    Test[%3d] Gercek=%-10s | Custom=%-10s | OpenCV=%-10s",
                               i,
                               classNames[testLabels[i]].c_str(),
                               classNames[r.predsCustomEuc[i]].c_str(),
                               classNames[r.predsOpenCV[i]].c_str()));
                ++shown;
            }
        }
    }

    // Karisiklik matrisleri
    logLine("-----------------------------------------------------------------------------------------------------");
    for (const auto& r : allResults) {
        logLine(formatConfusionMatrixText(
            format("[k = %d] Karisiklik Matrisi - Custom k-NN (Oklid)", r.k),
            r.cmCustomEuc, classNames));
        logLine(formatConfusionMatrixText(
            format("[k = %d] Karisiklik Matrisi - cv::ml::KNearest", r.k),
            r.cmOpenCV, classNames));
    }

    // Tahmin CSV kaydi
    ofstream predCsv(resultsDir / "tahminler_k1_k3_k5.csv");
    if (predCsv.is_open()) {
        predCsv << "sample_idx,true_label,true_class,"
                << "k1_custom_euc,k1_custom_cos,k1_opencv,k1_match,"
                << "k3_custom_euc,k3_custom_cos,k3_opencv,k3_match,"
                << "k5_custom_euc,k5_custom_cos,k5_opencv,k5_match\n";
        for (int i = 0; i < nTest; ++i) {
            predCsv << i << "," << testLabels[i] << "," << classNames[testLabels[i]];
            for (const auto& r : allResults) {
                int matchFlag = (r.predsCustomEuc[i] == r.predsOpenCV[i]) ? 1 : 0;
                predCsv << "," << classNames[r.predsCustomEuc[i]]
                        << "," << classNames[r.predsCustomCos[i]]
                        << "," << classNames[r.predsOpenCV[i]]
                        << "," << matchFlag;
            }
            predCsv << "\n";
        }
    }

    fs::path chartPath = outputDir / "1_knn_karsilastirma_grafigi.jpg";
    fs::path cmPath    = outputDir / "2_confusion_matrix_k_en_iyi.jpg";
    saveAccuracyChartImage(allResults, nTest, chartPath);
    saveConfusionMatrixImage(allResults[bestIdx], classNames, cmPath);

    logLine("=====================================================================================================");
    logLine("Kaydedilen dosyalar:");
    logLine("  Rapor  : results/karsilastirma_raporu.txt");
    logLine("  CSV    : results/tahminler_k1_k3_k5.csv");
    logLine("  Grafik : " + chartPath.generic_string());
    logLine("  Matris : " + cmPath.generic_string());
    logLine("=====================================================================================================");

    return 0;
}