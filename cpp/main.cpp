#include <array>
#include <chrono>
#include <iostream>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: ./bottle_infer <chemin_image> [chemin_modele.onnx]\n";
        return 1;
    }

    const std::string image_path = argv[1];
    const std::string model_path = (argc >= 3) ? argv[2] : "models/bottle_model.onnx";

    cv::Mat img = cv::imread(image_path);
    if (img.empty()) {
        std::cerr << "Error : read the image is impossible " << image_path << "\n";
        return 1;
    }

    cv::cvtColor(img, img, cv::COLOR_BGR2RGB);
    cv::resize(img, img, cv::Size(224, 224));
    img.convertTo(img, CV_32F, 1.0f / 255.0f);

    const std::array<float, 3> mean = {0.485f, 0.456f, 0.406f};
    const std::array<float, 3> std  = {0.229f, 0.224f, 0.225f};

    constexpr int H = 224, W = 224, C = 3;
    std::vector<float> input_tensor_values(C * H * W);

    for (int c = 0; c < C; ++c) {
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                float val = img.at<cv::Vec3f>(y, x)[c];
                input_tensor_values[c * H * W + y * W + x] = (val - mean[c]) / std[c];
            }
        }
    }

    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "bottle_infer");
    Ort::SessionOptions session_options;
    Ort::Session session(env, model_path.c_str(), session_options);

    std::array<int64_t, 4> input_shape = {1, C, H, W};
    Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        mem_info,
        input_tensor_values.data(),
        input_tensor_values.size(),
        input_shape.data(),
        input_shape.size()
    );
    session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    session_options.SetIntraOpNumThreads(0);

    const char* input_names[]  = {"input"};
    const char* output_names[] = {"probability"};

    for (int i = 0; i < 10; ++i) {
        session.Run(Ort::RunOptions{nullptr}, input_names, &input_tensor, 1, output_names, 1);
    }

    constexpr int N_RUNS = 100;
    std::vector<Ort::Value> output_tensors;

    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < N_RUNS; ++i) {
        output_tensors = session.Run(Ort::RunOptions{nullptr}, input_names, &input_tensor, 1, output_names, 1);
    }
    auto end = std::chrono::steady_clock::now();

    double total_ms = std::chrono::duration<double, std::milli>(end - start).count();
    double avg_ms   = total_ms / N_RUNS;

    const float prob_good = output_tensors[0].GetTensorMutableData<float>()[0];
    const std::string label = (prob_good >= 0.5f) ? "GOOD" : "DEFECTIVE";

    std::cout << "Image        : " << image_path << "\n";
    std::cout << "Prob (good)  : " << prob_good << "\n";
    std::cout << "Prediction   : " << label << "\n";
    std::cout << "Latence avg. : " << avg_ms << " ms (" << N_RUNS << " runs)\n";

    return 0;
}