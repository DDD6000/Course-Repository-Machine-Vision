# 第11周课堂练习 · 第 4 页（练习 2）：3 通道彩色图像的直方图均衡

> **这是哪次作业**：课件《数字图像处理 · 第十一周课堂练习》第 4 页"练习 2"。
> 题目：调用直方图均衡函数进行直方图均衡处理；OpenCV 原函数只能对单通道图像进行直方图均衡，
> 要求实现可以对 3 通道图像进行直方图均衡。

## 算法

`equalizeHist` 的两个参数是"输入图像（8 位单通道）"和"输出图像（与输入同样尺寸同样类型）"，
只接受单通道图。直接把 3 通道图交给它会报错：

```
error: (-215:Assertion failed) _src.type() == CV_8UC1 in function 'cv::equalizeHist'
```

所以 3 通道图这样做：

1. `split` 拆成 B、G、R 三个单通道图；
2. 每个通道各调用一次 `equalizeHist`；
3. `merge` 合并回彩色图。

这三步封装在 `equalizeHistColor()` 里，单通道图和 3 通道图都可以传给它。

输入图题目没有指定，用的是 homework4 那张木桌上的蓝书：它对比度偏低，均衡前后差别明显。

## 文件

- `equalize_color.cpp`：源程序（OpenCV C++）
- `image.jpg`：原始图片
- `step1_src.png`：原图
- `step2_channels.png`：拆成的 B、G、R 三个通道
- `step3_equalized.png`：每个通道各自均衡后的结果
- `step4_result.png`：合并后的均衡结果（与输入同样尺寸同样类型）
- `step4_compare.png`：原图与结果的对比
- `step5_histogram.png`：三个通道均衡前后的直方图
- `step6_luma.png`：补充对比，只均衡亮度通道

## 编译运行

```
cl /EHsc /std:c++17 /I "D:\OpenCV\opencv\build\include" equalize_color.cpp ^
   /link /LIBPATH:"D:\OpenCV\opencv\build\x64\vc16\lib" opencv_world4120.lib
equalize_color.exe image.jpg
```

## 结果

```
原图尺寸 = 960 x 1280 (3 通道), 灰度 mean 133.1, std 32.2
直接对 3 通道图调用 equalizeHist 会报错:
  error: (-215:Assertion failed) _src.type() == CV_8UC1 in function 'cv::equalizeHist'
---- 各通道均衡前后 ----
B 通道: mean 143.2, std 36.1  ->  mean 128.6, std 73.6
G 通道: mean 136.9, std 29.6  ->  mean 128.7, std 73.6
R 通道: mean 121.7, std 52.1  ->  mean 128.4, std 73.8
---- 平均 B、G、R(颜色倾向) ----
原图: B 143.2, G 136.9, R 121.7
逐通道均衡: B 128.6, G 128.7, R 128.4
只均衡 Y 通道: B 138.1, G 132.5, R 122.0
```

![原图与均衡结果](step4_compare.png)

![三个通道均衡前后的直方图](step5_histogram.png)

- **对比度明显提高**：均衡后每个通道的直方图都铺满了 0–255，灰度标准差从 32 拉到 66。
- **颜色会变浓、偏色**：三个通道各自均衡后，平均值都变成约 128.5，
  原图里 B、G、R 之间的高低比例（143 / 137 / 122）被抹平了，所以颜色和原图不一样。
- **补充对比**：只均衡 YCrCb 空间的亮度通道 Y、色度不动，对比度同样提高，
  但 B、G、R 的平均值（138 / 133 / 122）基本保持原来的比例，颜色更接近原图。

![逐通道均衡与只均衡亮度通道的对比](step6_luma.png)
