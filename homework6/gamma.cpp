// gamma 矫正 —— 逐像素法 与 查表法
//
// 课件第 3 页(练习1): 实现 gamma 矫正。对像素值做三步运算:
//   1. 像素值归一化到 [0,1] 之间
//   2. Output = Input^gamma
//   3. Intensity = Output*255
// 题目给了两种写法, 这里两种都实现并对比:
//   方法一 遍历所有像素: 每个像素都算一遍上面三步(每个像素都要调用一次 pow, 慢)
//   方法二 查表法      : 8 位图像的像素值只有 0-255 这 256 种, 先把这 256 个结果算好存进
//                        查询表 Lut(大小 256), 再让每个像素用自己的像素值当下标去表里取(快)
// 最后把两种结果相减验证完全一致、比较耗时, 并换几个 gamma 看效果。
//
// 编译: 调用 vcvars64.bat 后用 cl 编译, 链接 opencv_world4120.lib
// 运行: gamma.exe [图片路径] [gamma]   默认 image.png 0.45

#include <opencv2/opencv.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

const int kMargin = 20;    // 画布四周留白
const int kGap = 20;       // 图片之间的间距
const int kRepeats = 100;  // 计时刻每种方法重复的次数

const cv::Scalar kText(50, 50, 50);      // 说明文字
const cv::Scalar kTitle(0, 0, 0);        // 标题
const cv::Scalar kGrid(225, 225, 225);   // 网格线
const cv::Scalar kAxis(120, 120, 120);   // 坐标轴

// 题目没有给 gamma 的值, 默认取 0.45: 输入图是课件第 2 页人脸图里偏暗的左图, 而 homework5 量过,
// 左图到中图正好是一条 gamma = 0.45 的幂律曲线。
// 另外再试几个值, 看清 gamma 大小的效果: gamma < 1 提亮, gamma > 1 压暗, gamma = 1 不变
const double kDefaultGamma = 0.45;
const double kGammas[] = {0.3, 0.45, 0.7, 1.0, 1.5, 2.5};
const cv::Scalar kCurveColor[] = {
    {0, 165, 255}, {255, 128, 0}, {0, 200, 0}, {110, 110, 110}, {200, 0, 200}, {0, 0, 255}};

// 把中间步骤图存到磁盘
static void saveStep(const std::string& outDir, const std::string& name, const cv::Mat& img) {
    const std::string path = outDir + "/" + name;
    cv::imwrite(path, img);
    std::cout << "[保存] " << path << std::endl;
}

// 图里的文字统一用这种字体
static int textWidth(const std::string& text, double scale) {
    return cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, scale, 1, nullptr).width;
}

static void putText(cv::Mat& img, const std::string& text, cv::Point org, double scale,
                    const cv::Scalar& color) {
    cv::putText(img, text, org, cv::FONT_HERSHEY_SIMPLEX, scale, color, 1, cv::LINE_AA);
}

static double meanGray(const cv::Mat& bgr) {
    cv::Mat gray;
    cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
    return cv::mean(gray)[0];
}

// 连续调用 repeats 次, 返回平均每次的耗时(毫秒)
template <class F>
static double timeMs(F&& fn, int repeats) {
    const int64 t0 = cv::getTickCount();
    for (int i = 0; i < repeats; ++i) fn();
    return (cv::getTickCount() - t0) * 1000.0 / cv::getTickFrequency() / repeats;
}

// 题目的三步运算, 作用在一个 0-255 的像素值上, 返回矫正后的像素值
static uchar gammaOf(int value, double gamma) {
    const double input = value / 255.0;                  // 1. 像素值归一化到 [0,1] 之间
    const double output = std::pow(input, gamma);        // 2. Output = Input^gamma
    return cv::saturate_cast<uchar>(output * 255.0);     // 3. Intensity = Output*255 (四舍五入成整数)
}

// 方法一: 遍历所有像素, 每个像素都做一遍三步运算
static cv::Mat gammaByPixel(const cv::Mat& src, double gamma) {
    cv::Mat dst(src.size(), src.type());
    for (int y = 0; y < src.rows; ++y) {
        const uchar* ps = src.ptr<uchar>(y);
        uchar* pd = dst.ptr<uchar>(y);
        for (int x = 0; x < src.cols * src.channels(); ++x) pd[x] = gammaOf(ps[x], gamma);
    }
    return dst;
}

// 方法二(上半部分): 建立查询表。遍历 0-255, 对每个下标值做一遍三步运算, 结果存进 Lut
static void buildLut(std::array<uchar, 256>& lut, double gamma) {
    for (int i = 0; i < 256; ++i) lut[static_cast<size_t>(i)] = gammaOf(i, gamma);
}

// 方法二(下半部分): 遍历所有像素, 像素值作为下标, 直接从 Lut 中读出变化后的像素值
static cv::Mat gammaByLut(const cv::Mat& src, const std::array<uchar, 256>& lut) {
    cv::Mat dst(src.size(), src.type());
    for (int y = 0; y < src.rows; ++y) {
        const uchar* ps = src.ptr<uchar>(y);
        uchar* pd = dst.ptr<uchar>(y);
        for (int x = 0; x < src.cols * src.channels(); ++x)
            pd[x] = lut[ps[x]];    // 不再调用 pow, 只是一次数组读取
    }
    return dst;
}

// 画 gamma 曲线用的坐标系: 横轴是 Input 灰度级, 纵轴是 Output 灰度级, 都是 0-255
struct Axes {
    cv::Rect box;

    cv::Point at(double x, double y) const {
        return cv::Point(box.x + cvRound(x * (box.width - 1) / 255.0),
                         box.y + box.height - 1 - cvRound(y * (box.height - 1) / 255.0));
    }
};

static void drawAxes(cv::Mat& img, const Axes& ax) {
    const int left = ax.box.x, right = ax.box.x + ax.box.width - 1;
    const int top = ax.box.y, bottom = ax.box.y + ax.box.height - 1;

    const int ticks[] = {0, 64, 128, 192, 255};
    for (int g : ticks) {
        // 竖线 + 横轴刻度
        const int x = ax.at(g, 0).x;
        cv::line(img, cv::Point(x, top), cv::Point(x, bottom), kGrid, 1);
        const std::string t = std::to_string(g);
        putText(img, t, cv::Point(x - textWidth(t, 0.4) / 2, bottom + 15), 0.4, kText);
        // 横线 + 纵轴刻度
        const int y = ax.at(0, g).y;
        cv::line(img, cv::Point(left, y), cv::Point(right, y), kGrid, 1);
        putText(img, t, cv::Point(left - textWidth(t, 0.4) - 6, y + 4), 0.4, kText);
    }
    cv::rectangle(img, ax.box, kAxis, 1);

    // 横轴下方的灰度条(黑到白, 对应灰度级 0-255)
    const int barY = bottom + 22;
    for (int x = 0; x < ax.box.width; ++x) {
        const int v = cvRound(x * 255.0 / (ax.box.width - 1));
        cv::line(img, cv::Point(left + x, barY), cv::Point(left + x, barY + 13), cv::Scalar(v, v, v));
    }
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

// 画 gamma 曲线(横轴 Input, 纵轴 Output)。gamma < 1 的曲线在对角线上方: 灰度被抬高, 图像提亮;
// gamma > 1 的在下方: 灰度被压低, 图像变暗; gamma = 1 就是对角线本身, 灰度不变。
// 当前使用的 gamma 画粗一点, 其它几个画细一点作对照。
static cv::Mat drawGammaCurves(double gamma) {
    std::vector<double> gammas(std::begin(kGammas), std::end(kGammas));
    std::vector<cv::Scalar> colors(std::begin(kCurveColor), std::end(kCurveColor));
    if (std::find(gammas.begin(), gammas.end(), gamma) == gammas.end()) {
        gammas.push_back(gamma);    // 命令行传了列表以外的 gamma: 也画出来
        colors.push_back(cv::Scalar(0, 0, 0));
    }

    const Axes ax{cv::Rect(64, 72, 340, 340)};
    cv::Mat fig(ax.box.y + ax.box.height + 66, ax.box.x + ax.box.width + 250, CV_8UC3,
                cv::Scalar(255, 255, 255));
    putText(fig, "gamma curve:  Input (x)  ->  Output (y)", cv::Point(kMargin, 26), 0.6, kTitle);
    putText(fig, "Output = Input^gamma", cv::Point(kMargin, 46), 0.45, kText);
    drawAxes(fig, ax);

    for (size_t k = 0; k < gammas.size(); ++k) {
        std::vector<cv::Point> pts;
        for (int i = 0; i < 256; ++i) pts.push_back(ax.at(i, gammaOf(i, gammas[k])));
        const bool current = gammas[k] == gamma;
        cv::polylines(fig, pts, false, colors[k], current ? 3 : 2, cv::LINE_AA);

        // 图例
        const cv::Point p(ax.box.x + ax.box.width + 24, ax.box.y + 24 + static_cast<int>(k) * 30);
        cv::line(fig, p, p + cv::Point(34, 0), colors[k], 3, cv::LINE_AA);
        putText(fig, cv::format("gamma=%g", gammas[k]) + (current ? " (used)" : ""),
                p + cv::Point(44, 6), 0.5, kText);
    }
    return fig;
}

int main(int argc, char** argv) {
    const std::string imgPath = (argc > 1) ? argv[1] : "image.png";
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
    std::cout << "原图尺寸 = " << src.cols << " x " << src.rows << " (" << src.channels()
              << " 通道), gamma = " << gamma << std::endl;
    saveStep(outDir, "step1_src.png", src);

    // ---------- 步骤 2: 画出 gamma 曲线(就是题目三步运算的 Input -> Output 关系) ----------
    saveStep(outDir, "step2_curve.png", drawGammaCurves(gamma));

    // ---------- 步骤 3: 方法一, 遍历所有像素 ----------
    const cv::Mat byPixel = gammaByPixel(src, gamma);
    const double pixelMs = timeMs([&] { gammaByPixel(src, gamma); }, kRepeats);
    std::cout << "---- 方法一: 遍历所有像素 ----" << std::endl;
    std::cout << "平均灰度 " << cv::format("%.1f", meanGray(src)) << " -> "
              << cv::format("%.1f", meanGray(byPixel)) << ", 耗时 " << cv::format("%.2f", pixelMs)
              << " ms/次 (重复 " << kRepeats << " 次取平均)" << std::endl;
    saveStep(outDir, "step3_pixel.png",
             tileGrid({src, byPixel},
                      {"original", cv::format("per-pixel method: gamma=%g", gamma)}, 2));

    // ---------- 步骤 4: 方法二, 查表法 ----------
    std::array<uchar, 256> lut;
    buildLut(lut, gamma);
    const cv::Mat byLut = gammaByLut(src, lut);
    const double lutMs = timeMs([&] { gammaByLut(src, lut); }, kRepeats);
    std::cout << "---- 方法二: 查表法 ----" << std::endl;
    std::cout << "Lut[0..7] =";
    for (int i = 0; i < 8; ++i) std::cout << " " << static_cast<int>(lut[static_cast<size_t>(i)]);
    std::cout << " ..., Lut[128] = " << static_cast<int>(lut[128])
              << ", Lut[255] = " << static_cast<int>(lut[255]) << std::endl;
    std::cout << "平均灰度 " << cv::format("%.1f", meanGray(byLut)) << ", 耗时 "
              << cv::format("%.2f", lutMs) << " ms/次 (重复 " << kRepeats << " 次取平均)"
              << std::endl;
    {
        // 结果图下面把 Lut 的 256 项画成一条灰度带: 位置 = 下标(原像素值), 明暗 = 从表里读出的值
        const int stripH = 24;
        const cv::Mat base = tileGrid({byLut}, {cv::format("LUT method: gamma=%g", gamma)}, 1);
        cv::Mat fig(base.rows + stripH + 76, base.cols, CV_8UC3, cv::Scalar(255, 255, 255));
        base.copyTo(fig(cv::Rect(0, 0, base.cols, base.rows)));
        const int x0 = kMargin, y0 = base.rows + 10, w = src.cols;
        for (int x = 0; x < w; ++x) {
            const int v = lut[static_cast<size_t>(x * 255 / (w - 1))];
            cv::line(fig, cv::Point(x0 + x, y0), cv::Point(x0 + x, y0 + stripH - 1),
                     cv::Scalar(v, v, v));
        }
        cv::rectangle(fig, cv::Rect(x0, y0, w, stripH), kAxis, 1);
        putText(fig, "Lut[0..255]:  position = pixel value,", cv::Point(x0, y0 + stripH + 24),
                0.45, kText);
        putText(fig, "shade = value read from the table", cv::Point(x0, y0 + stripH + 46), 0.45,
                kText);
        saveStep(outDir, "step4_lut.png", fig);
    }

    // ---------- 步骤 5: 两种方法的结果相减, 验证完全一致 ----------
    // 两种方法用的是同一个 gammaOf(), 区别只是"每个像素算一次"还是"先算好 256 个再查表",
    // 所以结果应该逐像素相同: 差值图应该是全黑的
    cv::Mat diff;
    cv::absdiff(byPixel, byLut, diff);
    const double maxDiff = cv::norm(diff, cv::NORM_INF);
    std::cout << "---- 验证 ----" << std::endl;
    std::cout << "两种方法结果逐像素相减: 最大差值 = " << maxDiff
              << ", 查表法耗时约为逐像素法的 " << cv::format("%.0f%%", 100.0 * lutMs / pixelMs)
              << std::endl;
    cv::putText(diff, cv::format("max |per-pixel - LUT| = %.0f", maxDiff), cv::Point(14, 42),
                cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255, 255, 255), 2, cv::LINE_AA);
    saveStep(outDir, "step5_diff.png", diff);

    // ---------- 步骤 6: 换几个 gamma 看效果 ----------
    std::vector<cv::Mat> results;
    std::vector<std::string> labels;
    for (double g : kGammas) {
        std::array<uchar, 256> lutG;
        buildLut(lutG, g);
        results.push_back(gammaByLut(src, lutG));
        labels.push_back(cv::format("gamma=%g%s: mean gray=%.0f", g, g == 1.0 ? " (original)" : "",
                                    meanGray(results.back())));
    }
    std::cout << "---- 不同 gamma 的平均灰度 ----" << std::endl;
    for (const std::string& l : labels) std::cout << "  " << l << std::endl;
    saveStep(outDir, "step6_series.png", tileGrid(results, labels, 3));
    return 0;
}
