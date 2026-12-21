#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#include <opencv2/opencv.hpp>
#include <opencv2/ml.hpp>

namespace fs = std::filesystem;
using namespace std;
using namespace cv;

// Proje 14.2 oznitelik vektor yerlesimi
constexpr int COLOR_DIM = 96;   // [0..95]
constexpr int LBP_DIM   = 256;  // [96..351]
constexpr int HOG_DIM   = 1764; // [352..2115]
constexpr int TOTAL_DIM = COLOR_DIM + LBP_DIM + HOG_DIM; // 2116

struct TrainMeta {
    double timeLinearTrainMs = 0.0;
    double timeRbfTrainMs = 0.0;
    double timeRTreesTrainMs = 0.0;
    double colorImpPct = 0.0;
    double lbpImpPct = 0.0;
    double hogImpPct = 0.0;
    bool hasVarImp = false;
};

struct ModelEvalResult {
    string name;
    string shortName;
    fs::path modelPath;
    double fileSizeKB = 0.0;
    string hyperParams;
    double trainTimeMs = 0.0;
    double inferTimeMs = 0.0;
    int correct = 0;
    double accuracy = 0.0;
    vector<int> preds;
    vector<vector<int>> cm;
};

// =========================================================================
// 1. PROJE 14.2 BINARY MATRIS VE LABEL MAP OKUYUCULAR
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

vector<int> matLabelsToVector(const Mat& labels) {
    Mat cont = labels.isContinuous() ? labels : labels.clone();
    vector<int> out(cont.rows);
    for (int r = 0; r < cont.rows; ++r) {
        out[r] = static_cast<int>(cont.at<int32_t>(r, 0));
    }
    return out;
}

vector<int> floatPredsToVector(const Mat& preds) {
    Mat cont = preds.isContinuous() ? preds : preds.clone();
    vector<int> out(cont.rows);
    for (int r = 0; r < cont.rows; ++r) {
        out[r] = static_cast<int>(lround(cont.at<float>(r, 0)));
    }
    return out;
}

// =========================================================================
// 2. DEGERLENDIRME YARDIMCILARI
// =========================================================================
int countCorrect(const vector<int>& yTrue, const vector<int>& yPred) {
    int ok = 0;
    for (size_t i = 0; i < yTrue.size(); ++i) {
        if (yTrue[i] == yPred[i]) ++ok;
    }
    return ok;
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

// =========================================================================
// 3. ASAMA A: EGITIM VE DISKE KAYDETME (X_test/y_test bu fonksiyona girmez)
// =========================================================================
bool trainAndSaveModels(const Mat& X_train,
                        const Mat& y_train,
                        const fs::path& modelsDir,
                        TrainMeta& meta) {
    const int kFold = 5;
    Ptr<ml::TrainData> trainData = ml::TrainData::create(X_train, ml::ROW_SAMPLE, y_train);
    if (trainData.empty()) {
        cerr << "HATA: TrainData olusturulamadi!" << endl;
        return false;
    }

    const fs::path linearPath = modelsDir / "svm_linear.yml";
    const fs::path rbfPath    = modelsDir / "svm_rbf.yml";
    const fs::path rtreesPath = modelsDir / "rtrees.yml";

    // --- 1) SVM (LINEAR) + trainAuto ---
    cout << "[1/3] SVM (LINEAR) trainAuto (kFold=" << kFold << ") baslatiliyor..." << flush;
    Ptr<ml::SVM> svmLinear = ml::SVM::create();
    svmLinear->setType(ml::SVM::C_SVC);
    svmLinear->setKernel(ml::SVM::LINEAR);
    svmLinear->setTermCriteria(TermCriteria(TermCriteria::MAX_ITER + TermCriteria::EPS, 1000, 1e-5));

    // C degerleri: 0.1, 0.5, 2.5, 12.5, 62.5, 312.5
    ml::ParamGrid cGridLinear(0.1, 320.0, 5.0);

    auto t0 = chrono::steady_clock::now();
    if (!svmLinear->trainAuto(trainData, kFold, cGridLinear)) {
        cerr << "\nHATA: SVM (LINEAR) egitilemedi!" << endl;
        return false;
    }
    auto t1 = chrono::steady_clock::now();
    meta.timeLinearTrainMs = chrono::duration<double, milli>(t1 - t0).count();

    svmLinear->save(linearPath.string());
    if (!fs::exists(linearPath) || fs::file_size(linearPath) == 0) {
        cerr << "\nHATA: " << linearPath << " kaydedilemedi!" << endl;
        return false;
    }
    cout << format(" tamamlandi (%.1f ms | C=%.4f)\n",
                   meta.timeLinearTrainMs, svmLinear->getC());

    // --- 2) SVM (RBF) + trainAuto ---
    cout << "[2/3] SVM (RBF) trainAuto (kFold=" << kFold << ", C x gamma izgarasi) baslatiliyor..." << flush;
    Ptr<ml::SVM> svmRbf = ml::SVM::create();
    svmRbf->setType(ml::SVM::C_SVC);
    svmRbf->setKernel(ml::SVM::RBF);
    svmRbf->setTermCriteria(TermCriteria(TermCriteria::MAX_ITER + TermCriteria::EPS, 1000, 1e-5));

    // C: ~0.1..312.5 (6 deger), gamma: ~0.01..3.36 (6 deger) -> 36 kombinasyon
    ml::ParamGrid cGridRbf(0.1, 320.0, 5.0);
    ml::ParamGrid gammaGridRbf(0.01, 10.0, 3.2);

    auto t2 = chrono::steady_clock::now();
    if (!svmRbf->trainAuto(trainData, kFold, cGridRbf, gammaGridRbf)) {
        cerr << "\nHATA: SVM (RBF) egitilemedi!" << endl;
        return false;
    }
    auto t3 = chrono::steady_clock::now();
    meta.timeRbfTrainMs = chrono::duration<double, milli>(t3 - t2).count();

    svmRbf->save(rbfPath.string());
    if (!fs::exists(rbfPath) || fs::file_size(rbfPath) == 0) {
        cerr << "\nHATA: " << rbfPath << " kaydedilemedi!" << endl;
        return false;
    }
    cout << format(" tamamlandi (%.1f ms | C=%.4f | gamma=%.4f)\n",
                   meta.timeRbfTrainMs, svmRbf->getC(), svmRbf->getGamma());

    // --- 3) Random Trees (RTrees) ---
    cout << "[3/3] cv::ml::RTrees (200 agac) egitiliyor..." << flush;
    cv::setRNGSeed(42); // Tekrarlanabilir orman yapisi icin sabit tohum
    Ptr<ml::RTrees> rtrees = ml::RTrees::create();
    rtrees->setMaxDepth(15);
    rtrees->setMinSampleCount(4);
    rtrees->setRegressionAccuracy(0.0f);
    rtrees->setUseSurrogates(false);
    rtrees->setMaxCategories(5);
    rtrees->setCalculateVarImportance(true);
    rtrees->setActiveVarCount(0); // 0 -> otomatik sqrt(2116) = 46 oznitelik
    rtrees->setTermCriteria(TermCriteria(TermCriteria::MAX_ITER, 200, 0.0));

    auto t4 = chrono::steady_clock::now();
    if (!rtrees->train(trainData)) {
        cerr << "\nHATA: cv::ml::RTrees egitilemedi!" << endl;
        return false;
    }
    auto t5 = chrono::steady_clock::now();
    meta.timeRTreesTrainMs = chrono::duration<double, milli>(t5 - t4).count();

    // Oznitelik grubu onemlilik oranlari (Renk Hist / LBP / HoG)
    Mat varImp = rtrees->getVarImportance();
    if (!varImp.empty() && static_cast<int>(varImp.total()) == TOTAL_DIM) {
        Mat impF;
        varImp.convertTo(impF, CV_32F);
        if (!impF.isContinuous()) impF = impF.clone();
        const float* ptr = impF.ptr<float>(0);

        double sumColor = 0.0, sumLbp = 0.0, sumHog = 0.0;
        for (int i = 0; i < COLOR_DIM; ++i) sumColor += max(0.0f, ptr[i]);
        for (int i = COLOR_DIM; i < COLOR_DIM + LBP_DIM; ++i) sumLbp += max(0.0f, ptr[i]);
        for (int i = COLOR_DIM + LBP_DIM; i < TOTAL_DIM; ++i) sumHog += max(0.0f, ptr[i]);

        double totalImp = sumColor + sumLbp + sumHog;
        if (totalImp > 1e-12) {
            meta.hasVarImp = true;
            meta.colorImpPct = 100.0 * sumColor / totalImp;
            meta.lbpImpPct   = 100.0 * sumLbp / totalImp;
            meta.hogImpPct   = 100.0 * sumHog / totalImp;
        }
    }

    rtrees->save(rtreesPath.string());
    if (!fs::exists(rtreesPath) || fs::file_size(rtreesPath) == 0) {
        cerr << "\nHATA: " << rtreesPath << " kaydedilemedi!" << endl;
        return false;
    }
    cout << format(" tamamlandi (%.1f ms | Agac=%zu)\n",
                   meta.timeRTreesTrainMs, rtrees->getRoots().size());

    // Egitilen nesneler fonksiyon bitiminde bellekten serbest birakilir
    return true;
}

// =========================================================================
// 4. ASAMA B: DOSYADAN YUKLEME VE TEST DEGERLENDIRMESI
// =========================================================================
bool loadAndEvaluateModels(const Mat& X_test,
                           const vector<int>& testLabels,
                           const vector<string>& classNames,
                           const fs::path& modelsDir,
                           const TrainMeta& meta,
                           vector<ModelEvalResult>& results) {
    const int nTest = X_test.rows;
    const int numClasses = static_cast<int>(classNames.size());
    results.clear();

    const fs::path linearPath = modelsDir / "svm_linear.yml";
    const fs::path rbfPath    = modelsDir / "svm_rbf.yml";
    const fs::path rtreesPath = modelsDir / "rtrees.yml";

    // --- 1) SVM (LINEAR) dosyadan yukle ve test et ---
    Ptr<ml::SVM> loadedLinear = ml::SVM::load(linearPath.string());
    if (loadedLinear.empty() || !loadedLinear->isTrained() ||
        loadedLinear->getKernelType() != ml::SVM::LINEAR) {
        cerr << "HATA: SVM (LINEAR) dosyadan yuklenemedi -> " << linearPath << endl;
        return false;
    }

    ModelEvalResult rLin;
    rLin.name = "cv::ml::SVM (LINEAR)";
    rLin.shortName = "SVM Linear";
    rLin.modelPath = linearPath;
    rLin.fileSizeKB = static_cast<double>(fs::file_size(linearPath)) / 1024.0;
    rLin.trainTimeMs = meta.timeLinearTrainMs;
    rLin.hyperParams = format("C=%.4f | SV(sikistirilmis)=%d",
                              loadedLinear->getC(), loadedLinear->getSupportVectors().rows);

    Mat predsLin;
    auto t0 = chrono::steady_clock::now();
    loadedLinear->predict(X_test, predsLin);
    auto t1 = chrono::steady_clock::now();
    rLin.inferTimeMs = chrono::duration<double, milli>(t1 - t0).count();
    rLin.preds = floatPredsToVector(predsLin);
    rLin.correct = countCorrect(testLabels, rLin.preds);
    rLin.accuracy = 100.0 * rLin.correct / nTest;
    rLin.cm = buildConfusionMatrix(testLabels, rLin.preds, numClasses);
    results.push_back(std::move(rLin));

    // --- 2) SVM (RBF) dosyadan yukle ve test et ---
    Ptr<ml::SVM> loadedRbf = ml::SVM::load(rbfPath.string());
    if (loadedRbf.empty() || !loadedRbf->isTrained() ||
        loadedRbf->getKernelType() != ml::SVM::RBF) {
        cerr << "HATA: SVM (RBF) dosyadan yuklenemedi -> " << rbfPath << endl;
        return false;
    }

    ModelEvalResult rRbf;
    rRbf.name = "cv::ml::SVM (RBF)";
    rRbf.shortName = "SVM RBF";
    rRbf.modelPath = rbfPath;
    rRbf.fileSizeKB = static_cast<double>(fs::file_size(rbfPath)) / 1024.0;
    rRbf.trainTimeMs = meta.timeRbfTrainMs;
    rRbf.hyperParams = format("C=%.4f | gamma=%.4f | SV=%d",
                              loadedRbf->getC(), loadedRbf->getGamma(),
                              loadedRbf->getSupportVectors().rows);

    Mat predsRbf;
    auto t2 = chrono::steady_clock::now();
    loadedRbf->predict(X_test, predsRbf);
    auto t3 = chrono::steady_clock::now();
    rRbf.inferTimeMs = chrono::duration<double, milli>(t3 - t2).count();
    rRbf.preds = floatPredsToVector(predsRbf);
    rRbf.correct = countCorrect(testLabels, rRbf.preds);
    rRbf.accuracy = 100.0 * rRbf.correct / nTest;
    rRbf.cm = buildConfusionMatrix(testLabels, rRbf.preds, numClasses);
    results.push_back(std::move(rRbf));

    // --- 3) RTrees dosyadan yukle ve test et ---
    Ptr<ml::RTrees> loadedRTrees = ml::RTrees::load(rtreesPath.string());
    if (loadedRTrees.empty() || !loadedRTrees->isTrained()) {
        cerr << "HATA: RTrees dosyadan yuklenemedi -> " << rtreesPath << endl;
        return false;
    }

    ModelEvalResult rTree;
    rTree.name = "cv::ml::RTrees";
    rTree.shortName = "RTrees";
    rTree.modelPath = rtreesPath;
    rTree.fileSizeKB = static_cast<double>(fs::file_size(rtreesPath)) / 1024.0;
    rTree.trainTimeMs = meta.timeRTreesTrainMs;
    rTree.hyperParams = format("Agac=%zu | maxDepth=%d | minSample=%d",
                               loadedRTrees->getRoots().size(),
                               loadedRTrees->getMaxDepth(),
                               loadedRTrees->getMinSampleCount());

    Mat predsTree;
    auto t4 = chrono::steady_clock::now();
    loadedRTrees->predict(X_test, predsTree);
    auto t5 = chrono::steady_clock::now();
    rTree.inferTimeMs = chrono::duration<double, milli>(t5 - t4).count();
    rTree.preds = floatPredsToVector(predsTree);
    rTree.correct = countCorrect(testLabels, rTree.preds);
    rTree.accuracy = 100.0 * rTree.correct / nTest;
    rTree.cm = buildConfusionMatrix(testLabels, rTree.preds, numClasses);
    results.push_back(std::move(rTree));

    return true;
}

// =========================================================================
// 5. GORSELLESTIRME
// =========================================================================
void saveComparisonChartImage(const vector<ModelEvalResult>& results,
                              const TrainMeta& meta,
                              int nTest,
                              const fs::path& outPath) {
    Mat canvas(530, 1160, CV_8UC3, Scalar(24, 24, 28));

    putText(canvas,
            format("Hafta 14 Gorev 4: SVM (Linear/RBF) & RTrees Test Sonuclari (N=%d, Yuklenen Modeller)", nTest),
            Point(36, 38), FONT_HERSHEY_SIMPLEX, 0.64, Scalar(240, 240, 240), 1, LINE_AA);

    // Sol Panel: Dogruluk Cubuk Grafigi
    const int plotX = 80;
    const int plotY = 108;
    const int plotW = 540;
    const int plotH = 310;

    putText(canvas, "Test Dogruluk Orani (%)", Point(plotX + 165, plotY - 16),
            FONT_HERSHEY_SIMPLEX, 0.52, Scalar(225, 225, 225), 1, LINE_AA);
    rectangle(canvas, Rect(plotX, plotY, plotW, plotH), Scalar(34, 34, 42), FILLED);
    rectangle(canvas, Rect(plotX, plotY, plotW, plotH), Scalar(105, 105, 120), 1);

    for (int pct = 0; pct <= 100; pct += 20) {
        int y = plotY + plotH - static_cast<int>(lround((pct / 100.0) * plotH));
        line(canvas, Point(plotX, y), Point(plotX + plotW, y), Scalar(60, 60, 72), 1);
        putText(canvas, format("%d%%", pct), Point(26, y + 5),
                FONT_HERSHEY_SIMPLEX, 0.43, Scalar(190, 190, 190), 1, LINE_AA);
    }

    const Scalar barCols[3] = {
        Scalar(240, 175, 50),  // SVM Linear
        Scalar(65, 140, 255),  // SVM RBF
        Scalar(95, 210, 105)   // RTrees
    };

    const int groupW = plotW / static_cast<int>(results.size());
    const int barW = 86;

    for (size_t i = 0; i < results.size(); ++i) {
        const ModelEvalResult& r = results[i];
        int centerX = plotX + static_cast<int>(i) * groupW + groupW / 2;
        int bx = centerX - barW / 2;
        int h = static_cast<int>(lround((r.accuracy / 100.0) * plotH));
        int by = plotY + plotH - h;

        rectangle(canvas, Rect(bx, by, barW, max(1, h)), barCols[i % 3], FILLED);
        rectangle(canvas, Rect(bx, by, barW, max(1, h)), Scalar(25, 25, 30), 1);

        putText(canvas, format("%.1f%%", r.accuracy), Point(bx + 14, by - 10),
                FONT_HERSHEY_SIMPLEX, 0.48, Scalar(240, 240, 240), 1, LINE_AA);
        putText(canvas, r.shortName, Point(centerX - 46, plotY + plotH + 28),
                FONT_HERSHEY_SIMPLEX, 0.50, Scalar(235, 235, 235), 1, LINE_AA);
        putText(canvas, format("%d/%d dogru", r.correct, nTest),
                Point(centerX - 44, plotY + plotH + 52),
                FONT_HERSHEY_SIMPLEX, 0.41, Scalar(190, 200, 215), 1, LINE_AA);
        putText(canvas, format("Test: %.2f ms", r.inferTimeMs),
                Point(centerX - 50, plotY + plotH + 74),
                FONT_HERSHEY_SIMPLEX, 0.40, Scalar(175, 195, 215), 1, LINE_AA);
    }

    // Sag Panel: RTrees Oznitelik Grubu Onemliligi
    const int impX = 695;
    const int impY = 108;
    const int impW = 415;
    const int impH = 310;

    putText(canvas, "RTrees Oznitelik Grubu Onemliligi (%)", Point(impX + 46, impY - 16),
            FONT_HERSHEY_SIMPLEX, 0.52, Scalar(225, 225, 225), 1, LINE_AA);
    rectangle(canvas, Rect(impX, impY, impW, impH), Scalar(34, 34, 42), FILLED);
    rectangle(canvas, Rect(impX, impY, impW, impH), Scalar(105, 105, 120), 1);

    if (meta.hasVarImp) {
        for (int pct = 0; pct <= 100; pct += 20) {
            int y = impY + impH - static_cast<int>(lround((pct / 100.0) * impH));
            line(canvas, Point(impX, y), Point(impX + impW, y), Scalar(60, 60, 72), 1);
            putText(canvas, format("%d%%", pct), Point(impX - 46, y + 5),
                    FONT_HERSHEY_SIMPLEX, 0.41, Scalar(185, 185, 185), 1, LINE_AA);
        }

        const char* grpNames[3] = {"Color Hist", "LBP", "HoG"};
        const char* grpDims[3]  = {"96 boyut", "256 boyut", "1764 boyut"};
        double grpVals[3] = {meta.colorImpPct, meta.lbpImpPct, meta.hogImpPct};
        Scalar grpCols[3] = {
            Scalar(0, 180, 255),
            Scalar(80, 220, 100),
            Scalar(255, 190, 60)
        };

        int gW = impW / 3;
        int bW = 72;
        for (int i = 0; i < 3; ++i) {
            int cx = impX + i * gW + gW / 2;
            int bx = cx - bW / 2;
            int h = static_cast<int>(lround((grpVals[i] / 100.0) * impH));
            int by = impY + impH - h;

            rectangle(canvas, Rect(bx, by, bW, max(1, h)), grpCols[i], FILLED);
            rectangle(canvas, Rect(bx, by, bW, max(1, h)), Scalar(25, 25, 30), 1);

            putText(canvas, format("%.1f%%", grpVals[i]), Point(bx + 10, max(impY + 18, by - 10)),
                    FONT_HERSHEY_SIMPLEX, 0.46, Scalar(240, 240, 240), 1, LINE_AA);
            putText(canvas, grpNames[i], Point(cx - 42, impY + impH + 28),
                    FONT_HERSHEY_SIMPLEX, 0.47, Scalar(235, 235, 235), 1, LINE_AA);
            putText(canvas, grpDims[i], Point(cx - 38, impY + impH + 52),
                    FONT_HERSHEY_SIMPLEX, 0.40, Scalar(185, 195, 210), 1, LINE_AA);
        }
    } else {
        putText(canvas, "varImportance mevcut degil", Point(impX + 95, impY + impH / 2),
                FONT_HERSHEY_SIMPLEX, 0.50, Scalar(190, 190, 200), 1, LINE_AA);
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
    const int labelW = 104;
    const int cell = 68;
    const int gridX = originX + labelW;
    const int gridY = originY;

    putText(canvas, title, Point(gridX, originY - 18),
            FONT_HERSHEY_SIMPLEX, 0.52, Scalar(240, 240, 240), 1, LINE_AA);

    for (int r = 0; r < n; ++r) {
        int rowSum = 0;
        for (int c = 0; c < n; ++c) rowSum += cm[r][c];

        putText(canvas, classNames[r],
                Point(originX + 4, gridY + r * cell + cell / 2 + 5),
                FONT_HERSHEY_SIMPLEX, 0.43, Scalar(220, 220, 220), 1, LINE_AA);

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
            Size ts = getTextSize(txt, FONT_HERSHEY_SIMPLEX, 0.60, 1, &baseLine);
            Point org(rect.x + (cell - ts.width) / 2,
                      rect.y + (cell + ts.height) / 2);
            putText(canvas, txt, org, FONT_HERSHEY_SIMPLEX, 0.60,
                    Scalar(245, 245, 245), 1, LINE_AA);
        }
    }

    for (int c = 0; c < n; ++c) {
        string shortName = (classNames[c].size() > 7)
                               ? classNames[c].substr(0, 6) + "."
                               : classNames[c];
        putText(canvas, shortName,
                Point(gridX + c * cell + 5, gridY + n * cell + 22),
                FONT_HERSHEY_SIMPLEX, 0.39, Scalar(215, 215, 215), 1, LINE_AA);
    }

    putText(canvas, "Tahmin Edilen Sinif",
            Point(gridX + (n * cell) / 2 - 66, gridY + n * cell + 48),
            FONT_HERSHEY_SIMPLEX, 0.42, Scalar(180, 180, 195), 1, LINE_AA);
}

void saveAllConfusionMatricesImage(const vector<ModelEvalResult>& results,
                                   const vector<string>& classNames,
                                   const fs::path& outPath) {
    Mat canvas(525, 1520, CV_8UC3, Scalar(24, 24, 28));

    putText(canvas,
            "Karisiklik Matrisleri - Dosyadan Yuklenen SVM (Linear), SVM (RBF) ve RTrees Modelleri",
            Point(36, 38), FONT_HERSHEY_SIMPLEX, 0.66, Scalar(240, 240, 240), 1, LINE_AA);

    const int originsX[3] = {36, 532, 1028};
    for (size_t i = 0; i < results.size() && i < 3; ++i) {
        string title = format("%s | %.2f%%", results[i].shortName.c_str(), results[i].accuracy);
        drawSingleConfusionMatrix(canvas, originsX[i], 96, title, results[i].cm, classNames);
    }

    imwrite(outPath.string(), canvas);
}

// =========================================================================
// 6. ANA PROGRAM
// =========================================================================
int main() {
    const fs::path featDir("../Proje_14.2/features");
    const fs::path modelsDir("models");
    const fs::path resultsDir("results");
    const fs::path outputDir("output_images");

    fs::create_directories(modelsDir);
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
        X_train.cols != TOTAL_DIM || X_test.cols != TOTAL_DIM ||
        X_train.rows != y_train.rows || X_test.rows != y_test.rows) {
        cerr << "HATA: Matris boyut veya veri tipi uyumsuzlugu!" << endl;
        return -1;
    }

    // 1. ASAMA: Modelleri yalnizca egitim setiyle egit ve diske kaydet
    cout << "=====================================================================================================" << endl;
    cout << "ASAMA 1: MODEL EGITIMI VE DISKE KAYDETME (Sadece X_train / y_train kullanilir)" << endl;
    cout << "=====================================================================================================" << endl;
    TrainMeta trainMeta;
    if (!trainAndSaveModels(X_train, y_train, modelsDir, trainMeta)) {
        return -1;
    }

    // 2. ASAMA: Modelleri dosyadan yukle ve yalnizca test seti uzerinde olc
    vector<int> testLabels = matLabelsToVector(y_test);
    vector<ModelEvalResult> results;
    if (!loadAndEvaluateModels(X_test, testLabels, classNames, modelsDir, trainMeta, results)) {
        return -1;
    }

    ofstream reportTxt(resultsDir / "model_karsilastirma_raporu.txt");
    auto logLine = [&](const string& s) {
        cout << s << '\n';
        if (reportTxt.is_open()) reportTxt << s << '\n';
    };

    logLine("\n=====================================================================================================");
    logLine("HAFTA 14 - GOREV 4: cv::ml::SVM (LINEAR / RBF - trainAuto) VE cv::ml::RTrees SONUCLARI");
    logLine("=====================================================================================================");
    logLine(format("Veri Boyutlari -> X_train: %d x %d (CV_32F) | X_test: %d x %d (CV_32F) | Sinif Sayisi: %d",
                   X_train.rows, X_train.cols, X_test.rows, X_test.cols,
                   static_cast<int>(classNames.size())));
    logLine("-----------------------------------------------------------------------------------------------------");
    logLine("Model                 | Dogruluk (Dogru/N) | Egitim (ms) | Test (ms) | Boyut (KB) | Model Dosyasi");
    logLine("-----------------------------------------------------------------------------------------------------");

    for (const auto& r : results) {
        char buf[256];
        snprintf(buf, sizeof(buf),
                 "%-21s | %6.2f%% (%3d/%3d) | %11.1f | %9.2f | %10.1f | %s",
                 r.name.c_str(), r.accuracy, r.correct, X_test.rows,
                 r.trainTimeMs, r.inferTimeMs, r.fileSizeKB,
                 r.modelPath.generic_string().c_str());
        logLine(buf);
    }

    logLine("-----------------------------------------------------------------------------------------------------");
    logLine("Dosyadan Yuklenen Hiperparametreler:");
    for (const auto& r : results) {
        logLine(format("  %-21s -> %s", r.name.c_str(), r.hyperParams.c_str()));
    }

    if (trainMeta.hasVarImp) {
        logLine("-----------------------------------------------------------------------------------------------------");
        logLine(format("RTrees Oznitelik Grubu Onemliligi -> Color Hist (96): %.2f%% | LBP (256): %.2f%% | HoG (1764): %.2f%%",
                       trainMeta.colorImpPct, trainMeta.lbpImpPct, trainMeta.hogImpPct));
    }

    logLine("-----------------------------------------------------------------------------------------------------");
    for (const auto& r : results) {
        logLine(formatConfusionMatrixText(
            format("Karisiklik Matrisi - %s (Dosyadan Yuklendi)", r.name.c_str()),
            r.cm, classNames));
    }

    // Tahmin CSV kaydi
    ofstream predCsv(resultsDir / "tahminler_svm_rtrees.csv");
    if (predCsv.is_open()) {
        predCsv << "sample_idx,true_label,true_class,"
                << "svm_linear,svm_rbf,rtrees,"
                << "svm_linear_ok,svm_rbf_ok,rtrees_ok\n";
        for (int i = 0; i < X_test.rows; ++i) {
            predCsv << i << "," << testLabels[i] << "," << classNames[testLabels[i]];
            for (const auto& r : results) {
                predCsv << "," << classNames[r.preds[i]];
            }
            for (const auto& r : results) {
                predCsv << "," << (r.preds[i] == testLabels[i] ? 1 : 0);
            }
            predCsv << "\n";
        }
    }

    fs::path chartPath = outputDir / "1_svm_rtrees_karsilastirma.jpg";
    fs::path cmPath    = outputDir / "2_confusion_matrices_svm_rtrees.jpg";
    saveComparisonChartImage(results, trainMeta, X_test.rows, chartPath);
    saveAllConfusionMatricesImage(results, classNames, cmPath);

    logLine("=====================================================================================================");
    logLine("Kaydedilen dosyalar:");
    logLine("  Modeller : models/svm_linear.yml, models/svm_rbf.yml, models/rtrees.yml");
    logLine("  Rapor    : results/model_karsilastirma_raporu.txt");
    logLine("  CSV      : results/tahminler_svm_rtrees.csv");
    logLine("  Grafik   : " + chartPath.generic_string());
    logLine("  Matris   : " + cmPath.generic_string());
    logLine("=====================================================================================================");

    return 0;
}