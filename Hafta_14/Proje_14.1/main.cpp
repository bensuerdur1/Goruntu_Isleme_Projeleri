#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <set>
#include <string>
#include <vector>
#include <opencv2/opencv.hpp>

namespace fs = std::filesystem;
using namespace std;
using namespace cv;

// Desteklenen görüntü uzantıları (büyük/küçük harf duyarsız)
bool hasValidImageExtension(const fs::path& path) {
    string ext = path.extension().string();
    transform(ext.begin(), ext.end(), ext.begin(),
              [](unsigned char c) { return static_cast<char>(tolower(c)); });
    return (ext == ".jpg" || ext == ".jpeg" || ext == ".png" ||
            ext == ".bmp" || ext == ".tif" || ext == ".tiff");
}

// Sınıf adları ve train/test örneklerini tek bir doğrulama görselinde birleştirir
void saveSplitPreview(const vector<string>& classes,
                      const vector<vector<fs::path>>& trainSamples,
                      const vector<vector<fs::path>>& testSamples,
                      uint32_t seed,
                      int totalTrain,
                      int totalTest,
                      const fs::path& outPath) {
    const int labelW = 140;
    const int pad = 10;
    const int gapBetweenSplits = 24;
    const int tileW = 110;
    const int tileH = 90;
    const int headerH = 74;
    const int colsPerSplit = 3;

    const int trainStartX = labelW + pad;
    const int divX = trainStartX + colsPerSplit * tileW + (colsPerSplit - 1) * pad + gapBetweenSplits;
    const int testStartX = divX + gapBetweenSplits;
    const int canvasW = testStartX + colsPerSplit * tileW + (colsPerSplit - 1) * pad + pad;
    const int canvasH = headerH + static_cast<int>(classes.size()) * (tileH + pad) + pad;

    Mat canvas(canvasH, canvasW, CV_8UC3, Scalar(24, 24, 28));

    // Üst başlık ve ayrım çizgisi (OpenCV Hershey font ASCII uyumlu)
    putText(canvas,
            format("Caltech-101 Stratified Split | Seed=%u | Train=%d (%0.1f%%) | Test=%d (%0.1f%%)",
                   seed, totalTrain,
                   100.0 * totalTrain / max(1, totalTrain + totalTest),
                   totalTest,
                   100.0 * totalTest / max(1, totalTrain + totalTest)),
            Point(18, 28), FONT_HERSHEY_SIMPLEX, 0.56, Scalar(240, 240, 240), 1, LINE_AA);

    putText(canvas, "EGITIM (%70) ORNEKLERI", Point(trainStartX + 60, 58),
            FONT_HERSHEY_SIMPLEX, 0.50, Scalar(80, 220, 100), 1, LINE_AA);
    putText(canvas, "TEST (%30) ORNEKLERI", Point(testStartX + 70, 58),
            FONT_HERSHEY_SIMPLEX, 0.50, Scalar(80, 160, 255), 1, LINE_AA);

    line(canvas, Point(divX, 42), Point(divX, canvasH - pad), Scalar(100, 100, 110), 2);

    for (size_t r = 0; r < classes.size(); ++r) {
        int y = headerH + static_cast<int>(r) * (tileH + pad);
        putText(canvas, classes[r], Point(14, y + tileH / 2 + 5),
                FONT_HERSHEY_SIMPLEX, 0.52, Scalar(225, 225, 225), 1, LINE_AA);

        // Eğitim örnekleri (yeşil çerçeve)
        for (int c = 0; c < colsPerSplit && c < static_cast<int>(trainSamples[r].size()); ++c) {
            Mat img = imread(trainSamples[r][c].string(), IMREAD_COLOR);
            if (!img.empty()) {
                Mat thumb;
                resize(img, thumb, Size(tileW, tileH), 0, 0, INTER_AREA);
                int x = trainStartX + c * (tileW + pad);
                thumb.copyTo(canvas(Rect(x, y, tileW, tileH)));
                rectangle(canvas, Rect(x, y, tileW, tileH), Scalar(60, 200, 80), 1);
            }
        }

        // Test örnekleri (mavi/turuncu çerçeve)
        for (int c = 0; c < colsPerSplit && c < static_cast<int>(testSamples[r].size()); ++c) {
            Mat img = imread(testSamples[r][c].string(), IMREAD_COLOR);
            if (!img.empty()) {
                Mat thumb;
                resize(img, thumb, Size(tileW, tileH), 0, 0, INTER_AREA);
                int x = testStartX + c * (tileW + pad);
                thumb.copyTo(canvas(Rect(x, y, tileW, tileH)));
                rectangle(canvas, Rect(x, y, tileW, tileH), Scalar(255, 160, 60), 1);
            }
        }
    }

    imwrite(outPath.string(), canvas);
}

int main() {
    // Sabit parametreler
    const uint32_t SEED = 42;
    const size_t MAX_PER_CLASS = 100;
    const double TRAIN_RATIO = 0.70;
    const vector<string> classes = {"airplanes", "Motorbikes", "watch", "bonsai", "butterfly"};

    const fs::path rawDir("raw_dataset");
    const fs::path splitDir("split_data");
    const fs::path manifestDir("manifests");
    const fs::path outputDir("output_images");

    // Tüm sınıf klasörlerinin mevcut olduğunu önceden doğrula
    for (const auto& cls : classes) {
        if (!fs::exists(rawDir / cls) || !fs::is_directory(rawDir / cls)) {
            cerr << "HATA: Sınıf klasoru bulunamadi -> " << (rawDir / cls) << endl;
            return -1;
        }
    }

    // Eski ayrım çıktılarını temizle ve klasörleri yeniden oluştur
    if (fs::exists(splitDir)) {
        fs::remove_all(splitDir);
    }
    fs::create_directories(manifestDir);
    fs::create_directories(outputDir);

    ofstream trainCsv(manifestDir / "train_manifest.csv");
    ofstream testCsv(manifestDir / "test_manifest.csv");
    ofstream reportTxt(manifestDir / "split_raporu.txt");

    if (!trainCsv.is_open() || !testCsv.is_open() || !reportTxt.is_open()) {
        cerr << "HATA: Manifest veya rapor dosyalari olusturulamadi!" << endl;
        return -1;
    }

    trainCsv << "split,class,filename,relative_path\n";
    testCsv  << "split,class,filename,relative_path\n";

    // Sabit tohumlu rastgele sayı üreteci (tüm çalıştırmalarda deterministik sonuç)
    mt19937 rng(SEED);

    set<string> trainUniqueKeys;
    set<string> testUniqueKeys;
    vector<vector<fs::path>> trainPreview(classes.size());
    vector<vector<fs::path>> testPreview(classes.size());

    int grandTotalAvailable = 0;
    int grandTotalSelected  = 0;
    int grandTotalTrain     = 0;
    int grandTotalTest      = 0;
    int grandSkippedCorrupt = 0;

    auto logLine = [&](const string& line) {
        cout << line << '\n';
        reportTxt << line << '\n';
    };

    logLine("=============================================================================================");
    logLine("HAFTA 14 - GOREV 1: CALTECH-101 STRATIFIED TRAIN / TEST SPLIT (SEED = " + to_string(SEED) + ")");
    logLine("=============================================================================================");
    logLine("Sinif        | Mevcut | Secilen (<=100) | Egitim (%70) | Test (%30) | Egitim Orani | Bozuk Atlanan");
    logLine("---------------------------------------------------------------------------------------------");

    for (size_t i = 0; i < classes.size(); ++i) {
        const string& cls = classes[i];
        fs::path clsRawDir   = rawDir / cls;
        fs::path clsTrainDir = splitDir / "train" / cls;
        fs::path clsTestDir  = splitDir / "test" / cls;

        fs::create_directories(clsTrainDir);
        fs::create_directories(clsTestDir);

        vector<fs::path> validFiles;
        int skippedCorrupt = 0;

        for (const auto& entry : fs::directory_iterator(clsRawDir)) {
            if (!entry.is_regular_file()) continue;

            string fname = entry.path().filename().string();
            if (fname.empty() || fname[0] == '.') continue;
            if (!hasValidImageExtension(entry.path())) continue;

            // Bozuk / okunamayan görüntüleri dışarıda bırak
            Mat checkImg = imread(entry.path().string(), IMREAD_COLOR);
            if (checkImg.empty()) {
                ++skippedCorrupt;
                continue;
            }
            validFiles.push_back(entry.path());
        }

        // Deterministik sıralama (filesystem sırasına bağımlılığı ortadan kaldırır)
        sort(validFiles.begin(), validFiles.end(),
             [](const fs::path& a, const fs::path& b) {
                 return a.filename().string() < b.filename().string();
             });

        // Tüm geçerli dosyaları sabit seed ile karıştırıp ilk <=100 görüntüyü al
        shuffle(validFiles.begin(), validFiles.end(), rng);

        size_t availableCount = validFiles.size();
        size_t selectedCount  = min(MAX_PER_CLASS, availableCount);
        size_t trainCount     = static_cast<size_t>(lround(static_cast<double>(selectedCount) * TRAIN_RATIO));
        if (selectedCount > 1 && trainCount >= selectedCount) {
            trainCount = selectedCount - 1;
        }
        size_t testCount = selectedCount - trainCount;

        for (size_t idx = 0; idx < selectedCount; ++idx) {
            const fs::path& src = validFiles[idx];
            string fname = src.filename().string();
            string uniqueKey = cls + "/" + fname;

            if (idx < trainCount) {
                fs::path dst = clsTrainDir / fname;
                fs::copy_file(src, dst, fs::copy_options::overwrite_existing);
                trainCsv << "train," << cls << "," << fname << "," << dst.generic_string() << "\n";
                trainUniqueKeys.insert(uniqueKey);
                if (trainPreview[i].size() < 3) trainPreview[i].push_back(dst);
            } else {
                fs::path dst = clsTestDir / fname;
                fs::copy_file(src, dst, fs::copy_options::overwrite_existing);
                testCsv << "test," << cls << "," << fname << "," << dst.generic_string() << "\n";
                testUniqueKeys.insert(uniqueKey);
                if (testPreview[i].size() < 3) testPreview[i].push_back(dst);
            }
        }

        double actualTrainPct = (selectedCount > 0)
                                    ? (100.0 * static_cast<double>(trainCount) / static_cast<double>(selectedCount))
                                    : 0.0;

        char rowBuf[256];
        snprintf(rowBuf, sizeof(rowBuf),
                 "%-12s | %6zu | %15zu | %12zu | %10zu | %11.2f%% | %13d",
                 cls.c_str(), availableCount, selectedCount, trainCount, testCount,
                 actualTrainPct, skippedCorrupt);
        logLine(rowBuf);

        grandTotalAvailable += static_cast<int>(availableCount);
        grandTotalSelected  += static_cast<int>(selectedCount);
        grandTotalTrain     += static_cast<int>(trainCount);
        grandTotalTest      += static_cast<int>(testCount);
        grandSkippedCorrupt += skippedCorrupt;
    }

    // Veri sızıntısı (Data Leakage) kontrolü: train ve test kümelerinin kesişimi
    int leakageCount = 0;
    for (const auto& key : trainUniqueKeys) {
        if (testUniqueKeys.count(key) > 0) {
            ++leakageCount;
        }
    }

    double overallTrainPct = (grandTotalSelected > 0)
                                 ? (100.0 * grandTotalTrain / grandTotalSelected)
                                 : 0.0;

    logLine("---------------------------------------------------------------------------------------------");
    char totalBuf[256];
    snprintf(totalBuf, sizeof(totalBuf),
             "%-12s | %6d | %15d | %12d | %10d | %11.2f%% | %13d",
             "TOPLAM", grandTotalAvailable, grandTotalSelected,
             grandTotalTrain, grandTotalTest, overallTrainPct, grandSkippedCorrupt);
    logLine(totalBuf);
    logLine("=============================================================================================");
    logLine("Veri Sizintisi Kontrolu (train n test kesisimi): " + to_string(leakageCount) + " ortak dosya");
    logLine("Olusturulan klasorler  : split_data/train/ ve split_data/test/");
    logLine("Manifest dosyalari     : manifests/train_manifest.csv, manifests/test_manifest.csv");
    logLine("Rapor dosyasi          : manifests/split_raporu.txt");

    fs::path previewPath = outputDir / "1_train_test_ornekleri.jpg";
    saveSplitPreview(classes, trainPreview, testPreview, SEED,
                     grandTotalTrain, grandTotalTest, previewPath);
    logLine("Gorsel dogrulama       : " + previewPath.generic_string());
    logLine("=============================================================================================");

    return (leakageCount == 0) ? 0 : 1;
}