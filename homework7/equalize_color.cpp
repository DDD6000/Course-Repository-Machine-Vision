// 3 通道彩色图像的直方图均衡
//
// 课件第 4 页(练习2): 调用直方图均衡函数, 进行直方图均衡处理。opencv 原函数只能对单通道图像
// 进行直方图均衡, 要求实现可以对 3 通道图像进行直方图均衡。
//
// 做法: 把彩色图拆成 B、G、R 三个单通道图, 每个通道各调用一次 equalizeHist, 再合并回彩色图。
//       equalizeHist(输入图像: 8 位单通道, 输出图像: 与输入同样尺寸同样类型)
// 补充: 逐通道均衡会改变三个通道各自的比例, 颜色会偏;
//       只均衡亮度(YCrCb 空间的 Y 通道)、色度不动, 可以保持原来的色彩。
//
// 编译: 调用 vcvars64.bat 后用 cl 编译, 链接 opencv_world4120.lib
// 运行: equalize_color.exe [图片路径]   默认 image.jpg

#include <opencv2/opencv.hpp>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

const int kMargin = 20;    // 画布四周留白
const int kGap = 20;       // 图片之间的间距
const int kPanelH = 560;   // 多张图并排时, 每张图缩放到的高度(原图 960x1280, 按原尺寸拼图太大看不了)

const cv::Scalar kText(50, 50, 50);      // 说明文字
const cv::Scalar kTitle(0, 0, 0);        // 标题
const cv::Scalar kGrid(225, 225, 225);   // 网格线
const cv::Scalar kAxis(120, 120, 120);   // 坐标轴

// split 拆出来的通道顺序是 B、G、R
const char* const kChannelName[] = {"B", "G", "R"};
const cv::Scalar kChannelColor[] = {{255, 0, 0}, {0, 180, 0}, {0, 0, 255}};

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

// 一张图的平均灰度、灰度标准差
static std::string grayStats(const cv::Mat& gray) {
    cv::Scalar mean, dev;
    cv::meanStdDev(gray, mean, dev);
    return cv::format("mean %.1f, std %.1f", mean[0], dev[0]);
}

// 把图缩放到指定高度(宽度按比例)
static cv::Mat resizeToHeight(const cv::Mat& img, int height) {
    cv::Mat out;
    cv::resize(img, out, cv::Size(cvRound(img.cols * static_cast<double>(height) / img.rows), height),
               0, 0, cv::INTER_AREA);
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

// 把一组单通道图逐个做直方图均衡
// equalizeHist 的两个参数: 0 是输入图像(8 位单通道), 1 是输出图像(与输入同样尺寸同样类型)
static std::vector<cv::Mat> equalizeEach(const std::vector<cv::Mat>& channels) {
    std::vector<cv::Mat> out(channels.size());
    for (size_t i = 0; i < channels.size(); ++i) cv::equalizeHist(channels[i], out[i]);
    return out;
}

// 题目要求的函数: 对图像做直方图均衡, 单通道图和 3 通道彩色图都可以。
// equalizeHist 只接受单通道图, 所以彩色图要先拆成 B、G、R 三个通道, 各均衡一次, 再合并回彩色图
static cv::Mat equalizeHistColor(const cv::Mat& src) {
    if (src.channels() == 1) {
        cv::Mat dst;
        cv::equalizeHist(src, dst);    // 单通道: 原函数直接能用
        return dst;
    }
    std::vector<cv::Mat> channels;
    cv::split(src, channels);          // 3 通道: 拆开
    cv::Mat dst;
    cv::merge(equalizeEach(channels), dst);    // 每个通道各均衡一次, 再合并
    return dst;
}

// 补充写法: 转到 YCrCb 空间, 只均衡亮度通道 Y, 色度(Cr、Cb)不动, 再转回 BGR
static cv::Mat equalizeLuma(const cv::Mat& src) {
    cv::Mat ycrcb;
    cv::cvtColor(src, ycrcb, cv::COLOR_BGR2YCrCb);
    std::vector<cv::Mat> ch;
    cv::split(ycrcb, ch);
    cv::equalizeHist(ch[0], ch[0]);
    cv::merge(ch, ycrcb);
    cv::Mat dst;
    cv::cvtColor(ycrcb, dst, cv::COLOR_YCrCb2BGR);
    return dst;
}

// 单通道图的直方图: 256 个灰度级各自占全部像素的比例
static std::vector<double> histogram(const cv::Mat& channel) {
    const int channels[] = {0};
    const int histSize[] = {256};
    const float range[] = {0.0f, 256.0f};
    const float* ranges[] = {range};
    cv::Mat hist;
    cv::calcHist(&channel, 1, channels, cv::noArray(), hist, 1, histSize, ranges);

    std::vector<double> h(256);
    for (int r = 0; r < 256; ++r) h[r] = hist.at<float>(r) / channel.total();
    return h;
}

// 画一个通道均衡前后的直方图: 横轴是灰度级, 纵轴是像素占比(%), 前后两条画在同一个坐标系里
static cv::Mat drawChannelHistogram(const std::vector<double>& before,
                                    const std::vector<double>& after,
                                    const cv::Scalar& color, const std::string& title) {
    // 纵轴上限取成"好看"的数, 且能装下两条直方图的最高点
    static const double yMaxList[] = {2.0, 5.0, 10.0, 15.0, 20.0, 30.0, 50.0, 100.0};
    double peak = 0;
    for (int r = 0; r < 256; ++r) peak = std::max(peak, std::max(before[r], after[r]) * 100.0);
    double yMax = yMaxList[7];
    for (double m : yMaxList)
        if (peak <= m) {
            yMax = m;
            break;
        }

    const cv::Rect box(56, 44, 330, 200);
    // 取值 (灰度级, 占比%) -> 画布上的像素坐标
    const auto at = [&](double gray, double percent) {
        return cv::Point(box.x + cvRound(gray * (box.width - 1) / 255.0),
                         box.y + box.height - 1 - cvRound(percent / yMax * (box.height - 1)));
    };

    cv::Mat fig(box.y + box.height + 54, box.x + box.width + kMargin, CV_8UC3,
                cv::Scalar(255, 255, 255));
    putText(fig, title, cv::Point(kMargin, 26), 0.6, kTitle);

    // 坐标轴: 横轴灰度级
    const int left = box.x, right = box.x + box.width - 1;
    const int top = box.y, bottom = box.y + box.height - 1;
    for (int g : {0, 64, 128, 192, 255}) {
        const int x = at(g, 0).x;
        cv::line(fig, cv::Point(x, top), cv::Point(x, bottom), kGrid, 1);
        const std::string t = std::to_string(g);
        putText(fig, t, cv::Point(x - textWidth(t, 0.4) / 2, bottom + 15), 0.4, kText);
    }
    // 坐标轴: 纵轴像素占比
    for (int i = 0; i <= 5; ++i) {
        const double v = yMax * i / 5;
        const int y = at(0, v).y;
        cv::line(fig, cv::Point(left, y), cv::Point(right, y), kGrid, 1);
        const std::string t = cv::format("%.1f%%", v);
        putText(fig, t, cv::Point(left - textWidth(t, 0.4) - 6, y + 4), 0.4, kText);
    }
    cv::rectangle(fig, box, kAxis, 1);

    std::vector<cv::Point> pb, pa;
    for (int r = 0; r < 256; ++r) {
        pb.push_back(at(r, before[r] * 100.0));
        pa.push_back(at(r, after[r] * 100.0));
    }
    // 均衡后: 通道颜色, 下方填满浅色(形状更宽, 先画)
    std::vector<cv::Point> poly = pa;
    poly.push_back(cv::Point(pa.back().x, bottom));
    poly.push_back(cv::Point(pa.front().x, bottom));
    cv::fillPoly(fig, std::vector<std::vector<cv::Point>>(1, poly),
                 color * 0.15 + cv::Scalar(215, 215, 215), cv::LINE_AA);
    cv::polylines(fig, pa, false, color, 1, cv::LINE_AA);
    // 均衡前: 灰色线, 画在上面
    cv::polylines(fig, pb, false, cv::Scalar(90, 90, 90), 2, cv::LINE_AA);

    // 图例(左上角是空的)
    const cv::Point p(box.x + 16, top + 22);
    cv::line(fig, p, p + cv::Point(30, 0), cv::Scalar(90, 90, 90), 2);
    putText(fig, "before", p + cv::Point(38, 5), 0.45, kText);
    cv::line(fig, p + cv::Point(0, 22), p + cv::Point(30, 22), color, 3);
    putText(fig, "after", p + cv::Point(38, 27), 0.45, kText);
    return fig;
}

int main(int argc, char** argv) {
    const std::string imgPath = (argc > 1) ? argv[1] : "image.jpg";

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
    std::cout << "原图尺寸 = " << src.cols << " x " << src.rows << " (" << src.channels()
              << " 通道), 灰度 " << grayStats(srcGray) << std::endl;
    saveStep(outDir, "step1_src.png", src);

    // OpenCV 的原函数只接受单通道图: 直接把 3 通道图交给它, 它会报错(抛出异常), 所以要先拆通道
    try {
        cv::Mat bad;
        cv::equalizeHist(src, bad);
        std::cout << "直接对 3 通道图调用 equalizeHist: 没有报错" << std::endl;
    } catch (const cv::Exception& e) {
        std::cout << "直接对 3 通道图调用 equalizeHist 会报错:" << std::endl << "  " << e.what() << std::endl;
    }

    // ---------- 步骤 2: 拆成 B、G、R 三个单通道图 ----------
    std::vector<cv::Mat> channels;
    cv::split(src, channels);
    std::vector<cv::Mat> panels;
    std::vector<std::string> labels;
    for (size_t i = 0; i < channels.size(); ++i) {
        cv::Mat bgr;
        cv::cvtColor(channels[i], bgr, cv::COLOR_GRAY2BGR);
        panels.push_back(resizeToHeight(bgr, kPanelH));
        labels.push_back(std::string(kChannelName[i]) + " channel");
    }
    saveStep(outDir, "step2_channels.png", tileGrid(panels, labels, 3));

    // ---------- 步骤 3: 每个通道各做一次直方图均衡 ----------
    const std::vector<cv::Mat> equalized = equalizeEach(channels);
    panels.clear();
    labels.clear();
    std::cout << "---- 各通道均衡前后 ----" << std::endl;
    for (size_t i = 0; i < equalized.size(); ++i) {
        std::cout << kChannelName[i] << " 通道: " << grayStats(channels[i]) << "  ->  "
                  << grayStats(equalized[i]) << std::endl;
        cv::Mat bgr;
        cv::cvtColor(equalized[i], bgr, cv::COLOR_GRAY2BGR);
        panels.push_back(resizeToHeight(bgr, kPanelH));
        labels.push_back(std::string(kChannelName[i]) + " channel after equalizeHist");
    }
    saveStep(outDir, "step3_equalized.png", tileGrid(panels, labels, 3));

    // ---------- 步骤 4: 合并回彩色图 ----------
    // equalizeHistColor() 就是题目要求的"可以对 3 通道图像做直方图均衡"的函数
    const cv::Mat dst = equalizeHistColor(src);
    cv::Mat dstGray;
    cv::cvtColor(dst, dstGray, cv::COLOR_BGR2GRAY);
    const std::string path = outDir + "/step4_result.png";
    cv::imwrite(path, dst);    // 输出图像: 与输入同样尺寸同样类型
    std::cout << "[保存] " << path << " (" << dst.cols << " x " << dst.rows << ", " << dst.channels()
              << " 通道)" << std::endl;
    saveStep(outDir, "step4_compare.png",
             tileGrid({resizeToHeight(src, kPanelH), resizeToHeight(dst, kPanelH)},
                      {"original: " + grayStats(srcGray), "equalized: " + grayStats(dstGray)}, 2));

    // ---------- 步骤 5: 各通道均衡前后的直方图 ----------
    std::vector<cv::Mat> plots;
    for (size_t i = 0; i < channels.size(); ++i)
        plots.push_back(drawChannelHistogram(histogram(channels[i]), histogram(equalized[i]),
                                             kChannelColor[i],
                                             std::string(kChannelName[i]) + " channel: before / after"));
    cv::Mat histFig;
    cv::hconcat(plots, histFig);
    saveStep(outDir, "step5_histogram.png", histFig);

    // ---------- 步骤 6: 补充对比, 只均衡亮度通道 ----------
    const cv::Mat luma = equalizeLuma(src);
    cv::Mat lumaGray;
    cv::cvtColor(luma, lumaGray, cv::COLOR_BGR2GRAY);
    saveStep(outDir, "step6_luma.png",
             tileGrid({resizeToHeight(dst, kPanelH), resizeToHeight(luma, kPanelH)},
                      {"B, G, R equalized separately", "only Y equalized (YCrCb)"}, 2));
    std::cout << "---- 平均 B、G、R(颜色倾向) ----" << std::endl;
    const char* const names[] = {"原图", "逐通道均衡", "只均衡 Y 通道"};
    const cv::Mat imgs[] = {src, dst, luma};
    for (int i = 0; i < 3; ++i) {
        const cv::Scalar m = cv::mean(imgs[i]);
        std::cout << names[i] << ": B " << cv::format("%.1f", m[0]) << ", G " << cv::format("%.1f", m[1])
                  << ", R " << cv::format("%.1f", m[2]) << std::endl;
    }
    return 0;
}
