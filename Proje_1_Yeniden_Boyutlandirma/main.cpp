#include <iostream>
#include <filesystem>
#include <opencv2/opencv.hpp>

// C++17 dosya sistemi kütüphanesi için kısaltma
namespace fs = std::filesystem;

int main() {
    // Klasör yolları
    std::string inputFolder = "input_images";
    std::string outputFolder = "output_images";

    // Çıktı klasörü (output_images) yoksa otomatik oluştur
    if (!fs::exists(outputFolder)) {
        fs::create_directory(outputFolder);
        std::cout << "Cikti klasoru olusturuldu: " << outputFolder << std::endl;
    }

    // Girdi klasöründeki tüm dosyaları tek tek gez
    for (const auto& entry : fs::directory_iterator(inputFolder)) {
        std::string filePath = entry.path().string();
        std::string fileName = entry.path().filename().string();

        // Görüntüyü oku
        cv::Mat img = cv::imread(filePath);

        // Eğer dosya bir görüntü değilse veya okunamadıysa es geç
        if (img.empty()) {
            std::cout << "Atlandi (Gecerli bir resim degil): " << fileName << std::endl;
            continue;
        }

        // 1024x768 çözünürlüğünde yeniden boyutlandır
        cv::Mat resizedImg;
        cv::resize(img, resizedImg, cv::Size(1024, 768));

        // Yeni görüntüyü çıktı klasörüne kaydet
        std::string outputPath = outputFolder + "/" + fileName;
        cv::imwrite(outputPath, resizedImg);
        
        std::cout << "Basariyla boyutlandirildi: " << fileName << std::endl;
    }

    std::cout << "Tüm islem tamamlandi!" << std::endl;
    return 0;
}