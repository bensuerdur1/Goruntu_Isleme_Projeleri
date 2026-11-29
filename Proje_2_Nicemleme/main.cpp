#include <iostream>
#include <opencv2/opencv.hpp>

int main() {
    // 1. Görüntüyü doğrudan gri seviye (tek kanal) olarak oku
    cv::Mat img = cv::imread("input_images/g_i_image.jpg", cv::IMREAD_GRAYSCALE);

    if (img.empty()) {
        std::cout << "Görüntü okunamadı! Dosya adını kontrol edin." << std::endl;
        return -1;
    }

    // 2. Üzerinde değişiklik yapmak için orijinal görüntünün bir kopyasını oluştur
    cv::Mat quantizedImg = img.clone();

    // 3. Matristeki tüm pikselleri tek tek gez (Satır ve Sütun)
    for (int y = 0; y < quantizedImg.rows; y++) {
        for (int x = 0; x < quantizedImg.cols; x++) {
            
            // Mevcut 8-bit piksel değerini al
            uchar pixelValue = quantizedImg.at<uchar>(y, x);
            
            // 8-bit'ten 6-bit'e nicemleme işlemi (4'e böl, 4 ile çarp)
            // Bit kaydırma (>> 2 ve << 2) yöntemiyle aynı mantıkta çalışır.
            quantizedImg.at<uchar>(y, x) = (pixelValue / 4) * 4;
        }
    }

    // 4. Çıktı dosyasını diske kaydet
    cv::imwrite("output_images/quantized_6bit.jpg", quantizedImg);
}
    // 5. Orijinal ve işlenmiş görüntü 