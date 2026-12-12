// 三张人脸图像的直方图可视化 —— 直方图增强的本质
//
// 课件第 2 页(讲解)只有一张图: 同一张人脸照片的三种明暗版本(左/中/右)拼在浅绿色底上,
// 标题是"直方图增强的本质"。这里把它当成一道练习来做:
//   1. 按背景色把三张人脸图拆开
//   2. 统计并画出三张图各自的灰度直方图(单张 + 三条叠加对比)
//   3. 画出三张图之间的灰度映射曲线, 直观看到"三张图之间只差一条映射曲线"
// 由此说明: 直方图增强的本质就是灰度映射 s = T(r) —— 不改变像素的位置, 只按一条曲线
// 重新分配灰度值; 直方图(灰度分布)变了, 图像的明暗和层次感也就变了。
//
// 编译: 调用 vcvars64.bat 后用 cl 编译, 链接 opencv_world4120.lib
// 运行: face_histogram.exe [图片路径]   默认 image.png

#include <opencv2/opencv.hpp>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

// 版面尺寸
const int kMargin = 20;     // 画布四周留白
const int kGap = 24;        // 三列之间的间距
const int kLabelH = 34;     // 图片上方放标题文字的高度
const int kAxisLeft = 44;   // 直方图左侧放纵轴刻度文字的宽度
const int kPlotH = 230;     // 直方图绘图区高度
const int kMapPlot = 300;   // 灰度映射曲线绘图区边长
const int kBarH = 14;       // 横轴下方灰度条的高度

// 三张直方图共用同一个纵轴上限(%), 高低可以直接比较。
// 不取"能装下最高点"的 50%, 是因为右图在灰度 0 处有一个 40% 的尖峰:
// 按它定上限的话, 另外两张图的形状会被压成贴底的一条线。
// 超出上限的尖峰截断到顶边画出, 并在图上标出实际数值。
const double kHistYMax = 15.0;

// 统计灰度映射时, 像素数少于它的灰度级不用(样本太少, 算出的平均值抖动大)
const long long kMinCount = 200;

const cv::Scalar kText(50, 50, 50);      // 刻度/说明文字
const cv::Scalar kTitle(0, 0, 0);        // 标题
const cv::Scalar kGrid(225, 225, 225);   // 网格线
const cv::Scalar kAxis(120, 120, 120);   // 坐标轴

// 三张图的名字和各自直方图用的颜色(BGR): 蓝色、绿色、红色
const char* const kNameCn[] = {"左图", "中图", "右图"};
const std::string kNameEn[] = {"Left", "Middle", "Right"};
const cv::Scalar kColor[] = {{255, 128, 0}, {60, 170, 60}, {0, 0, 255}};

const cv::Scalar kCurveColor(255, 128, 0);   // 实测的灰度映射曲线: 蓝色
const cv::Scalar kFitColor(0, 0, 255);       // 幂律拟合曲线: 红色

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

// 画曲线用的坐标系: 横轴是灰度级 0-255, 纵轴取值 0-yMax, box 是绘图区(不含刻度文字)
struct Axes {
    cv::Rect box;
    double yMax = 1.0;
    std::string yUnit;             // 纵轴刻度文字的后缀
    std::vector<double> yTicks;    // 纵轴刻度的取值

    // 把取值 (x, y) 换算成画布上的像素坐标
    cv::Point at(double x, double y) const {
        return cv::Point(box.x + cvRound(x * (box.width - 1) / 255.0),
                         box.y + box.height - 1 - cvRound(y / yMax * (box.height - 1)));
    }
};

// 直方图的坐标系: 纵轴是像素占比(%)
static Axes histogramAxes(const cv::Rect& box) {
    return Axes{box, kHistYMax, "%", {0, 5, 10, 15}};
}

// 灰度映射曲线的坐标系: 横轴、纵轴都是灰度级 0-255
static Axes mappingAxes(const cv::Rect& box) {
    return Axes{box, 255.0, "", {0, 64, 128, 192, 255}};
}

// 画坐标轴: 边框、网格、刻度文字, 以及横轴下方的灰度条(黑到白, 对应灰度级 0-255)
static void drawAxes(cv::Mat& img, const Axes& ax) {
    const int left = ax.box.x, right = ax.box.x + ax.box.width - 1;
    const int top = ax.box.y, bottom = ax.box.y + ax.box.height - 1;

    // 横轴: 灰度级
    const int xTicks[] = {0, 64, 128, 192, 255};
    for (int g : xTicks) {
        const int x = ax.at(g, 0).x;
        cv::line(img, cv::Point(x, top), cv::Point(x, bottom), kGrid, 1);
        const std::string t = std::to_string(g);
        putText(img, t, cv::Point(x - textWidth(t, 0.4) / 2, bottom + 15), 0.4, kText);
    }

    // 纵轴
    for (double v : ax.yTicks) {
        const int y = ax.at(0, v).y;
        cv::line(img, cv::Point(left, y), cv::Point(right, y), kGrid, 1);
        const std::string t = cv::format("%.0f%s", v, ax.yUnit.c_str());
        putText(img, t, cv::Point(left - textWidth(t, 0.4) - 6, y + 4), 0.4, kText);
    }
    cv::rectangle(img, ax.box, kAxis, 1);

    // 灰度条
    const int barY = bottom + 22;
    for (int x = 0; x < ax.box.width; ++x) {
        const int v = cvRound(x * 255.0 / (ax.box.width - 1));
        cv::line(img, cv::Point(left + x, barY), cv::Point(left + x, barY + kBarH - 1),
                 cv::Scalar(v, v, v));
    }
}

// 直方图上的一个点: 超出纵轴上限的尖峰截断到顶边
static cv::Point histogramPoint(const Axes& ax, int gray, double percent) {
    cv::Point p = ax.at(gray, percent);
    p.y = std::max(p.y, ax.box.y + 1);
    return p;
}

// 画一条曲线。fill = true 时把曲线下方填满(baselineY 是基线的 y 坐标), 否则只画线
static void drawCurve(cv::Mat& img, const std::vector<cv::Point>& pts, const cv::Scalar& color,
                      bool fill, int baselineY) {
    if (pts.size() < 2) return;
    std::vector<cv::Point> poly = pts;
    if (fill) {
        poly.push_back(cv::Point(pts.back().x, baselineY));
        poly.push_back(cv::Point(pts.front().x, baselineY));
        cv::fillPoly(img, std::vector<std::vector<cv::Point>>(1, poly), color, cv::LINE_AA);
    } else {
        cv::polylines(img, poly, false, color, 2, cv::LINE_AA);
    }
}

// 画虚线(参考线用)
static void dashedLine(cv::Mat& img, cv::Point p1, cv::Point p2, const cv::Scalar& color) {
    const double len = std::hypot(p2.x - p1.x, p2.y - p1.y);
    for (double t = 0.0; t < len; t += 14.0) {
        const double a = t / len, b = std::min(t + 8.0, len) / len;
        const cv::Point q1(cvRound(p1.x + (p2.x - p1.x) * a), cvRound(p1.y + (p2.y - p1.y) * a));
        const cv::Point q2(cvRound(p1.x + (p2.x - p1.x) * b), cvRound(p1.y + (p2.y - p1.y) * b));
        cv::line(img, q1, q2, color, 1, cv::LINE_AA);
    }
}

// 把拼在一起的人脸图拆开:
// 背景色取左上角像素; 整列都是背景色的列是分隔条, 其余连续的列(够宽的)就是一张人脸图
static std::vector<cv::Rect> splitPanels(const cv::Mat& bgr, const cv::Vec3b& bg, int minPanelWidth) {
    std::vector<bool> isBg(bgr.cols, true);
    for (int x = 0; x < bgr.cols; ++x) {
        for (int y = 0; y < bgr.rows; ++y) {
            const cv::Vec3b p = bgr.at<cv::Vec3b>(y, x);
            if (std::abs(p[0] - bg[0]) + std::abs(p[1] - bg[1]) + std::abs(p[2] - bg[2]) > 30) {
                isBg[x] = false;
                break;
            }
        }
    }

    std::vector<cv::Rect> rects;
    int start = -1;
    for (int x = 0; x <= bgr.cols; ++x) {
        const bool bgCol = (x == bgr.cols) || isBg[x];
        if (!bgCol && start < 0) {
            start = x;
        } else if (bgCol && start >= 0) {
            if (x - start >= minPanelWidth) rects.push_back(cv::Rect(start, 0, x - start, bgr.rows));
            start = -1;
        }
    }
    return rects;
}

// 灰度直方图: 256 个灰度级各自占全部像素的比例(加起来等于 1)
static std::vector<double> grayHistogram(const cv::Mat& gray) {
    const int channels[] = {0};
    const int histSize[] = {256};
    const float range[] = {0.0f, 256.0f};
    const float* ranges[] = {range};
    cv::Mat hist;
    cv::calcHist(&gray, 1, channels, cv::noArray(), hist, 1, histSize, ranges);

    std::vector<double> h(256);
    for (int r = 0; r < 256; ++r) h[r] = hist.at<float>(r) / gray.total();
    return h;
}

// 把几张等宽的图从左到右排成一行, 每张图上方写上名字
static cv::Mat labeledRow(const std::vector<cv::Mat>& imgs, const std::string* labels) {
    const int w = imgs[0].cols;
    const int n = static_cast<int>(imgs.size());
    cv::Mat row(kLabelH + imgs[0].rows, 2 * kMargin + n * w + (n - 1) * kGap, CV_8UC3,
                cv::Scalar(255, 255, 255));
    for (int i = 0; i < n; ++i) {
        const int x = kMargin + i * (w + kGap);
        cv::Mat bgr;
        cv::cvtColor(imgs[i], bgr, cv::COLOR_GRAY2BGR);
        bgr.copyTo(row(cv::Rect(x, kLabelH, w, imgs[i].rows)));
        putText(row, labels[i], cv::Point(x, 24), 0.7, kTitle);
    }
    return row;
}

// 灰度映射曲线: 图 a 中灰度为 r 的所有像素, 在图 b 同一位置上的平均灰度 s[r] = T(r);
// n[r] 是图 a 中灰度为 r 的像素个数(两图必须逐像素对齐)
static void grayMapping(const cv::Mat& a, const cv::Mat& b, std::vector<double>& s,
                        std::vector<long long>& n) {
    s.assign(256, 0.0);
    n.assign(256, 0);
    for (int y = 0; y < a.rows; ++y) {
        const uchar* pa = a.ptr<uchar>(y);
        const uchar* pb = b.ptr<uchar>(y);
        for (int x = 0; x < a.cols; ++x) {
            s[pa[x]] += pb[x];
            ++n[pa[x]];
        }
    }
    for (int r = 0; r < 256; ++r)
        if (n[r] > 0) s[r] /= n[r];
}

struct PowerFit {
    double gamma = 0.0;    // 幂律指数
    double scale = 0.0;    // 系数, 拟合式 s = scale * r^gamma
    double rmse = 0.0;     // 拟合误差(灰度级)
};

// 用加权最小二乘在双对数坐标下拟合幂律 s + 0.5 = scale * (r + 0.5)^gamma。
// 权重取该灰度级的像素数, 只用像素数不少于 kMinCount 的灰度级。
static PowerFit fitPowerLaw(const std::vector<double>& s, const std::vector<long long>& n) {
    // 令 X = ln(r + 0.5), Y = ln(s + 0.5), 即解加权线性回归 Y = gamma * X + c
    double sw = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (int r = 0; r < 256; ++r) {
        if (n[r] < kMinCount) continue;
        const double w = static_cast<double>(n[r]);
        const double x = std::log(r + 0.5), y = std::log(s[r] + 0.5);
        sw += w;
        sx += w * x;
        sy += w * y;
        sxx += w * x * x;
        sxy += w * x * y;
    }
    PowerFit f;
    if (sw == 0) return f;
    const double d = sw * sxx - sx * sx;
    f.gamma = (sw * sxy - sx * sy) / d;
    f.scale = std::exp((sxx * sy - sx * sxy) / d);

    double err = 0;
    for (int r = 0; r < 256; ++r) {
        if (n[r] < kMinCount) continue;
        const double diff = f.scale * std::pow(r + 0.5, f.gamma) - 0.5 - s[r];
        err += n[r] * diff * diff;
    }
    f.rmse = std::sqrt(err / sw);
    return f;
}

// 直方图里超出纵轴上限的尖峰被截断了, 在截断处旁边标出实际数值
static void labelClippedPeak(cv::Mat& img, const Axes& ax, const std::vector<double>& hist,
                             const cv::Scalar& color, const std::string& tag) {
    int level = 0;
    for (int r = 1; r < 256; ++r)
        if (hist[r] > hist[level]) level = r;
    const double peak = hist[level] * 100.0;
    if (peak > ax.yMax)
        putText(img, tag + cv::format("%.0f%%", peak),
                cv::Point(ax.at(level, 0).x + 8, ax.box.y + 18), 0.55, color);
}

int main(int argc, char** argv) {
    const std::string imgPath = (argc > 1) ? argv[1] : "image.png";

    std::string outDir = ".";
    const size_t slash = imgPath.find_last_of("/\\");
    if (slash != std::string::npos) outDir = imgPath.substr(0, slash);

    // ---------- 步骤 1: 读入课件原图 ----------
    cv::Mat src = cv::imread(imgPath, cv::IMREAD_COLOR);
    if (src.empty()) {
        std::cerr << "无法读取图片: " << imgPath << std::endl;
        return -1;
    }
    std::cout << "原图尺寸 = " << src.cols << " x " << src.rows << std::endl;
    saveStep(outDir, "step1_src.png", src);

    // ---------- 步骤 2: 按背景色拆成三张人脸图 ----------
    std::vector<cv::Mat> panels;
    const std::vector<cv::Rect> rects = splitPanels(src, src.at<cv::Vec3b>(0, 0), 40);
    std::cout << "拆分出 " << rects.size() << " 张人脸图:";   // 拆错了在这里就能看出来
    for (const cv::Rect& r : rects) {
        cv::Mat gray;
        cv::cvtColor(src(r), gray, cv::COLOR_BGR2GRAY);
        panels.push_back(gray);
        std::cout << "  x=[" << r.x << "," << r.x + r.width << ")";
    }
    std::cout << std::endl;
    if (panels.size() != 3) {
        std::cerr << "预期拆出 3 张人脸图, 实际得到 " << panels.size() << " 张" << std::endl;
        return -1;
    }
    saveStep(outDir, "step2_panels.png", labeledRow(panels, kNameEn));

    // ---------- 步骤 3: 统计并画出每张图的灰度直方图 ----------
    std::vector<std::vector<double>> hists;
    for (const cv::Mat& g : panels) hists.push_back(grayHistogram(g));

    const cv::Mat row = labeledRow(panels, kNameEn);
    const int colW = panels[0].cols;
    const int plotTop = row.rows + 60;    // 图片下方留两行: 统计值、直方图标题
    cv::Mat fig(plotTop + kPlotH + 60, row.cols, CV_8UC3, cv::Scalar(255, 255, 255));
    row.copyTo(fig(cv::Rect(0, 0, row.cols, row.rows)));
    const std::string note = "vertical axis: share of pixels in each gray level (upper limit 15%)";
    putText(fig, note, cv::Point(fig.cols - kMargin - textWidth(note, 0.45), fig.rows - 8), 0.45, kText);

    std::cout << "---- 直方图统计 ----" << std::endl;
    for (int i = 0; i < 3; ++i) {
        double mean = 0, below32 = 0;
        int peakLevel = 0;
        for (int r = 0; r < 256; ++r) {
            mean += r * hists[i][r];
            if (r < 32) below32 += hists[i][r];
            if (hists[i][r] > hists[i][peakLevel]) peakLevel = r;
        }
        std::cout << kNameCn[i] << ": 平均灰度 " << cv::format("%5.1f", mean)
                  << " | 灰度 < 32 的像素占 " << cv::format("%4.1f%%", below32 * 100)
                  << " | 最高点在灰度 " << cv::format("%3d", peakLevel)
                  << " (" << cv::format("%.1f%%", hists[i][peakLevel] * 100) << ")" << std::endl;

        const int x = kMargin + i * (colW + kGap);
        putText(fig, cv::format("mean gray=%.0f   pixels <32: %.0f%%", mean, below32 * 100),
                cv::Point(x, row.rows + 20), 0.5, kText);
        putText(fig, kNameEn[i] + " histogram", cv::Point(x, row.rows + 48), 0.6, kTitle);

        const Axes ax = histogramAxes(cv::Rect(x + kAxisLeft, plotTop, colW - kAxisLeft, kPlotH));
        drawAxes(fig, ax);
        std::vector<cv::Point> pts;
        for (int r = 0; r < 256; ++r) pts.push_back(histogramPoint(ax, r, hists[i][r] * 100.0));
        const int baselineY = ax.box.y + ax.box.height - 1;
        drawCurve(fig, pts, kColor[i] * 0.25 + cv::Scalar(190, 190, 190), true, baselineY);
        drawCurve(fig, pts, kColor[i], false, baselineY);
        labelClippedPeak(fig, ax, hists[i], kColor[i], "");
    }
    saveStep(outDir, "step3_histograms.png", fig);

    // ---------- 步骤 4: 三条直方图叠加在一起对比 ----------
    {
        const Axes ax = histogramAxes(cv::Rect(80, 56, 640, 320));
        cv::Mat ov(ax.box.y + ax.box.height + 64, ax.box.x + ax.box.width + kMargin, CV_8UC3,
                   cv::Scalar(255, 255, 255));
        putText(ov, "Three histograms overlaid", cv::Point(kMargin, 30), 0.6, kTitle);
        drawAxes(ov, ax);
        const int order[] = {2, 0, 1};    // 右图大部分贴着横轴, 先画, 免得盖住另外两条
        for (int i : order) {
            std::vector<cv::Point> pts;
            for (int r = 0; r < 256; ++r) pts.push_back(histogramPoint(ax, r, hists[i][r] * 100.0));
            drawCurve(ov, pts, kColor[i], false, 0);
            labelClippedPeak(ov, ax, hists[i], kColor[i], kNameEn[i] + " ");
        }
        // 图例(右上角是空的: 三张图在亮端的像素都很少)
        for (int i = 0; i < 3; ++i) {
            const cv::Point p(ax.box.x + ax.box.width - 130, ax.box.y + 26 + i * 24);
            cv::line(ov, p, p + cv::Point(34, 0), kColor[i], 3, cv::LINE_AA);
            putText(ov, kNameEn[i], p + cv::Point(44, 6), 0.55, kText);
        }
        saveStep(outDir, "step4_overlay.png", ov);
    }

    // ---------- 步骤 5: 灰度映射曲线 ----------
    // 三张图的像素是一一对应的(同一张照片), 可以逐像素比较:
    // 对左图的每个灰度级 r, 统计另一张图在同一位置上的平均灰度 s,
    // 把 (r, s) 连成曲线, 就是两张图之间的灰度映射 s = T(r)。
    // 如果三张图真的只差一条灰度映射曲线, 同一个 r 对应的 s 应该几乎不变, 曲线会很细。
    {
        const int target[] = {1, 2};    // 左 -> 中, 左 -> 右
        const int cell = 590;           // 每张小图占的宽度(要放得下一整行图例)
        const int boxTop = 88;          // 上面放三行: 标题、拟合结果、图例
        cv::Mat mapFig(boxTop + kMapPlot + 64, 2 * cell, CV_8UC3, cv::Scalar(255, 255, 255));

        std::cout << "---- 灰度映射曲线 (对左图每个灰度级 r, 统计另一张图同一位置的平均灰度 s) ----"
                  << std::endl;
        for (int k = 0; k < 2; ++k) {
            std::vector<double> s;
            std::vector<long long> n;
            grayMapping(panels[0], panels[target[k]], s, n);
            const PowerFit f = fitPowerLaw(s, n);

            const Axes ax = mappingAxes(cv::Rect(k * cell + 56, boxTop, kMapPlot, kMapPlot));
            drawAxes(mapFig, ax);

            const int x0 = k * cell + kMargin;
            const std::string name = kNameEn[0] + " (x)  ->  " + kNameEn[target[k]] + " (y)";
            putText(mapFig, name, cv::Point(x0, 26), 0.6, kTitle);
            putText(mapFig, cv::format("power-law fit: gamma=%.2f   rmse=%.1f gray levels", f.gamma, f.rmse),
                    cv::Point(x0, 46), 0.5, kText);
            putText(mapFig, "x: " + kNameEn[0] + " gray level",
                    cv::Point(ax.box.x + (ax.box.width - textWidth("x: Left gray level", 0.45)) / 2,
                              ax.box.y + ax.box.height + 56), 0.45, kText);

            // 图例
            // 图例从左往右排, 位置按文字宽度算, 免得超出这张小图
            const char* const legend[] = {"measured mapping", "power-law fit", "s = r (unchanged)"};
            int lx = x0;
            for (int i = 0; i < 3; ++i) {
                const cv::Point p(lx, 72);
                if (i == 0) cv::line(mapFig, p, p + cv::Point(34, 0), kCurveColor, 3, cv::LINE_AA);
                else dashedLine(mapFig, p, p + cv::Point(34, 0), i == 1 ? kFitColor : kAxis);
                putText(mapFig, legend[i], p + cv::Point(42, 6), 0.45, kText);
                lx += 42 + textWidth(legend[i], 0.45) + 24;
            }

            // 参考线 s = r(灰度不变), 以及幂律拟合曲线(红色虚线)
            dashedLine(mapFig, ax.at(0, 0), ax.at(255, 255), kAxis);
            std::vector<cv::Point> fit;
            for (int r = 0; r < 256; ++r) {
                const double v = f.scale * std::pow(r + 0.5, f.gamma) - 0.5;
                if (v >= 0 && v <= 255) fit.push_back(ax.at(r, v));
            }
            for (size_t j = 1; j < fit.size(); ++j)
                if ((j / 5) % 2 == 0)
                    cv::line(mapFig, fit[j - 1], fit[j], kFitColor, 2, cv::LINE_AA);

            // 实测映射曲线(画在最上面: 和拟合曲线重合的地方被它盖住, 分开的地方露出红色)
            std::vector<cv::Point> pts;
            for (int r = 0; r < 256; ++r)
                if (n[r] >= kMinCount) pts.push_back(ax.at(r, s[r]));
            drawCurve(mapFig, pts, kCurveColor, false, 0);

            std::cout << kNameCn[0] << " -> " << kNameCn[target[k]] << ": 幂律拟合 gamma = "
                      << cv::format("%.2f", f.gamma) << ", 拟合误差(rmse) = "
                      << cv::format("%.1f", f.rmse) << " 个灰度级" << std::endl;
        }
        saveStep(outDir, "step5_mapping.png", mapFig);
    }
    return 0;
}
