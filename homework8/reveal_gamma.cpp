// 用 gamma 矫正找出曝光不足图里隐藏的信息
//
// 课件第 5 页(练习3): 图中有一些字, 由于曝光不足无法观察到, 请使用 gamma 矫正, 并设置合适参数,
// 找出隐藏的信息。
//
// 思路: 这张图 91.5% 的像素灰度低于 32, 字和墙的灰度只差 1-2 个灰度级, 肉眼分不出来。
//       gamma < 1 的幂律曲线会把暗部的灰度间距拉开, 亮部基本不动, 所以多试几个 gamma,
//       看哪个能让字清楚、整张图又不过曝。
// gamma 矫正的写法和 homework6 的查表法相同。
//
// 编译: 调用 vcvars64.bat 后用 cl 编译, 链接 opencv_world4120.lib
// 运行: reveal_gamma.exe [图片路径] [gamma]   默认 image.jpg 0.3

#include <opencv2/opencv.hpp>

#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

const int kMargin = 20;     // 画布四周留白
const int kGap = 20;        // 图片之间的间距
const int kPanelW = 640;    // 多张图并排时每张图缩放到的宽度(原图 1281x720)
const int kZoomScale = 3;   // 第 4 步局部放大的倍数

const cv::Scalar kText(50, 50, 50);   // 说明文字

// 题目只说"设置合适参数", 没给 gamma。下面几个值各试一遍, 默认取 0.3:
// 字和墙的灰度差被拉开到十几个灰度级, 字清楚可读, 整张图也没有过曝
const double kDefaultGamma = 0.3;
const double kGammas[] = {0.6, 0.5, 0.4, 0.3, 0.2};

// 课件这张图里, 隐藏的文字在右侧的墙面上。下面几个矩形是照着矫正后的图手工框出来的:
// kTextBox 是文字本身; kWallBox 是文字正上方的同一面墙, 用来量化"字比墙亮多少";
// kZoomBox 是第 4 步放大查看的区域(文字四周留一点边)
const cv::Rect kTextBox(887, 281, 268, 37);
const cv::Rect kWallBox(887, 232, 268, 37);
const cv::Rect kZoomBox(847, 246, 348, 108);

// 把中间步骤图存到磁盘
static void saveStep(const std::string& outDir, const std::string& name, const cv::Mat& img) {
    const std::string path = outDir + "/" + name;
    cv::imwrite(path, img);
    std::cout << "[保存] " << path << std::endl;
}

// 图里的文字统一用这种字体
static void putText(cv::Mat& img, const std::string& text, cv::Point org, double scale,
                    const cv::Scalar& color) {
    cv::putText(img, text, org, cv::FONT_HERSHEY_SIMPLEX, scale, color, 1, cv::LINE_AA);
}

// 一块区域的平均灰度
static double meanGray(const cv::Mat& gray, const cv::Rect& roi) {
    return roi.area() > 0 ? cv::mean(gray(roi))[0] : 0.0;
}

// 把图缩放到指定宽度(高度按比例)
static cv::Mat resizeToWidth(const cv::Mat& img, int width) {
    cv::Mat out;
    cv::resize(img, out, cv::Size(width, cvRound(img.rows * static_cast<double>(width) / img.cols)), 0,
               0, cv::INTER_AREA);
    return out;
}

// 把几张同样大小的图排成网格, 每张图上方写一行说明
static cv::Mat tileGrid(const std::vector<cv::Mat>& imgs, const std::vector<std::string>& labels,
                        int cols) {
    const int w = imgs[0].cols, h = imgs[0].rows, labelH = 30;
    const int n = static_cast<int>(imgs.size());
    const int rows = (n + cols - 1) / cols;
    cv::Mat canvas(2 * kMargin + rows * (labelH + h + kGap) - kGap,
                   2 * kMargin + cols * (w + kGap) - kGap, CV_8UC3, cv::Scalar(255, 255, 255));
    for (int i = 0; i < n; ++i) {
        const int x = kMargin + (i % cols) * (w + kGap);
        const int y = kMargin + (i / cols) * (labelH + h + kGap);
        imgs[i].copyTo(canvas(cv::Rect(x, y + labelH, w, h)));
        putText(canvas, labels[i], cv::Point(x, y + 21), 0.55, kText);
    }
    return canvas;
}

// gamma 矫正的三步运算, 作用在一个 0-255 的像素值上(homework6 里讲过)
static uchar gammaOf(int value, double gamma) {
    const double input = value / 255.0;               // 1. 像素值归一化到 [0,1] 之间
    const double output = std::pow(input, gamma);     // 2. Output = Input^gamma
    return cv::saturate_cast<uchar>(output * 255.0);  // 3. Intensity = Output*255
}

// 查表法: 先给 0-255 每个值算好结果, 再让每个像素用自己的像素值当下标去表里取
static void buildLut(std::array<uchar, 256>& lut, double gamma) {
    for (int i = 0; i < 256; ++i) lut[static_cast<size_t>(i)] = gammaOf(i, gamma);
}

static cv::Mat gammaCorrect(const cv::Mat& src, const std::array<uchar, 256>& lut) {
    cv::Mat dst(src.size(), src.type());
    for (int y = 0; y < src.rows; ++y) {
        const uchar* ps = src.ptr<uchar>(y);
        uchar* pd = dst.ptr<uchar>(y);
        for (int x = 0; x < src.cols * src.channels(); ++x) pd[x] = lut[ps[x]];
    }
    return dst;
}

int main(int argc, char** argv) {
    const std::string imgPath = (argc > 1) ? argv[1] : "image.jpg";
    const double gamma = (argc > 2) ? std::atof(argv[2]) : kDefaultGamma;

    std::string outDir = ".";
    const size_t slash = imgPath.find_last_of("/\\");
    if (slash != std::string::npos) outDir = imgPath.substr(0, slash);

    // ---------- 步骤 1: 读入原图 ----------
    cv::Mat src = cv::imread(imgPath, cv::IMREAD_COLOR);
    if (src.empty()) {
        std::cerr << "无法读取图片: " << imgPath << std::endl;
        return -1;
    }
    cv::Mat srcGray;
    cv::cvtColor(src, srcGray, cv::COLOR_BGR2GRAY);
    std::cout << "原图尺寸 = " << src.cols << " x " << src.rows << ", 平均灰度 "
              << cv::format("%.1f", meanGray(srcGray, cv::Rect(0, 0, src.cols, src.rows)))
              << ", 灰度 < 32 的像素占 "
              << cv::format("%.1f%%", 100.0 * cv::countNonZero(srcGray < 32) / srcGray.total())
              << std::endl;
    // 文字位置的几个矩形只对课件这张图有效, 换了别的图就只做 gamma 矫正, 不做文字相关的统计
    const cv::Rect frame(0, 0, src.cols, src.rows);
    const bool hasTextBoxes = (kZoomBox & frame) == kZoomBox;
    if (hasTextBoxes)
        std::cout << "文字区域平均灰度 " << cv::format("%.1f", meanGray(srcGray, kTextBox))
                  << ", 文字上方的墙面 " << cv::format("%.1f", meanGray(srcGray, kWallBox))
                  << ", 只相差 " << cv::format("%.1f", meanGray(srcGray, kTextBox) - meanGray(srcGray, kWallBox))
                  << " 个灰度级, 肉眼看不出字" << std::endl;
    saveStep(outDir, "step1_src.png", src);

    // ---------- 步骤 2: 不同 gamma 的结果对比 ----------
    // 一行说明文字: 整张图的平均灰度, 以及"文字比墙面亮多少"
    const auto describe = [&](const cv::Mat& bgr) {
        cv::Mat gray;
        cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
        std::string s = cv::format("mean gray=%.0f", meanGray(gray, cv::Rect(0, 0, gray.cols, gray.rows)));
        if (hasTextBoxes)
            s += cv::format(", text-wall gap %.0f", meanGray(gray, kTextBox) - meanGray(gray, kWallBox));
        return s;
    };
    std::vector<cv::Mat> panels;
    std::vector<std::string> labels;
    panels.push_back(resizeToWidth(src, kPanelW));
    labels.push_back("original: " + describe(src));
    std::cout << "---- 不同 gamma 的效果 ----" << std::endl;
    std::cout << "  " << labels.front() << std::endl;
    for (double g : kGammas) {
        std::array<uchar, 256> lut;
        buildLut(lut, g);
        const cv::Mat out = gammaCorrect(src, lut);
        panels.push_back(resizeToWidth(out, kPanelW));
        labels.push_back(cv::format("gamma=%g: ", g) + describe(out));
        std::cout << "  " << labels.back() << std::endl;
    }
    saveStep(outDir, "step2_series.png", tileGrid(panels, labels, 3));

    // ---------- 步骤 3: 选定的 gamma, 全分辨率结果 ----------
    std::array<uchar, 256> lut;
    buildLut(lut, gamma);
    const cv::Mat result = gammaCorrect(src, lut);
    std::cout << "---- 选定 gamma = " << gamma << " ----" << std::endl;
    std::cout << "  " << describe(result) << ": 字已经清楚可读" << std::endl;
    saveStep(outDir, "step3_gamma.png", result);

    // ---------- 步骤 4: 放大看隐藏的文字 ----------
    if (hasTextBoxes) {
        cv::Mat zoomSrc, zoomResult;
        cv::resize(src(kZoomBox), zoomSrc, cv::Size(), kZoomScale, kZoomScale, cv::INTER_CUBIC);
        cv::resize(result(kZoomBox), zoomResult, cv::Size(), kZoomScale, kZoomScale, cv::INTER_CUBIC);
        saveStep(outDir, "step4_zoom.png",
                 tileGrid({zoomSrc, zoomResult},
                          {"original (zoom x3)", cv::format("gamma=%g (zoom x3)", gamma)}, 1));
    } else {
        std::cout << "这张图不是课件那张, 文字位置的矩形不适用, 跳过放大这一步" << std::endl;
    }
    return 0;
}
