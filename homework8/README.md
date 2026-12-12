# 第11周课堂练习 · 第 5 页（练习 3）：用 gamma 矫正找出隐藏的信息

> **这是哪次作业**：课件《数字图像处理 · 第十一周课堂练习》第 5 页"练习 3"。
> 题目：图中有一些字，由于曝光不足无法观察到，请使用 gamma 矫正，并设置合适参数，找出隐藏的信息。

**找到的隐藏信息：右侧墙面上写着"李竹老师超级帅"。**

## 算法

1. 读入原图。整张图 91.5% 的像素灰度低于 32，平均灰度只有 16.6。
2. 多试几个 γ（0.6 / 0.5 / 0.4 / 0.3 / 0.2）做 gamma 矫正，比较效果。gamma 矫正用的是 homework6 的查表法。
3. 选定合适的 γ，输出全分辨率结果。
4. 把文字所在的区域放大 3 倍，和原图同一区域对比。

为什么 gamma 能把字找出来：字和墙在原图里只差 2 个灰度级（5.1 对 2.9），肉眼分不出来。
γ < 1 的幂律曲线会把暗部的灰度间距拉开，字和墙的差被放大到十几个灰度级，字就显出来了。

## 文件

- `reveal_gamma.cpp`：源程序（OpenCV C++）
- `image.jpg`：原始图片（课件第 5 页的暗图）
- `step1_src.png`：原图
- `step2_series.png`：原图和不同 gamma 的结果对比
- `step3_gamma.png`：选定 γ = 0.3 的全分辨率结果，隐藏的文字已经可见
- `step4_zoom.png`：文字所在区域放大 3 倍，上：原图，下：矫正后

## 编译运行

```
cl /EHsc /std:c++17 /I "D:\OpenCV\opencv\build\include" reveal_gamma.cpp ^
   /link /LIBPATH:"D:\OpenCV\opencv\build\x64\vc16\lib" opencv_world4120.lib
reveal_gamma.exe image.jpg 0.3
```

换别的图片或别的 γ 用参数传入。文字位置的那几个矩形是照着矫正后的图手工框的，只对课件这张图有效；
换别的图时程序只做 gamma 矫正，不做文字相关的统计。

## 结果

```
原图尺寸 = 1281 x 720, 平均灰度 16.6, 灰度 < 32 的像素占 91.5%
文字区域平均灰度 5.1, 文字上方的墙面 2.9, 只相差 2.2 个灰度级, 肉眼看不出字
---- 不同 gamma 的效果 ----
  original: mean gray=17, text-wall gap 2
  gamma=0.6: mean gray=34, text-wall gap 7
  gamma=0.5: mean gray=44, text-wall gap 9
  gamma=0.4: mean gray=58, text-wall gap 12
  gamma=0.3: mean gray=80, text-wall gap 14
  gamma=0.2: mean gray=114, text-wall gap 16
---- 选定 gamma = 0.3 ----
  mean gray=80, text-wall gap 14: 字已经清楚可读
```

（`text-wall gap` 是文字区域的平均灰度减去墙面的平均灰度。）

![原图和不同 gamma 的结果对比](step2_series.png)

![文字区域放大 3 倍：上为原图，下为矫正后](step4_zoom.png)

- **γ 越小，图越亮，字和墙的灰度差越大**，字从看不见到隐约可见，再到清楚可读。
- **取 γ = 0.3**：字和墙相差 14 个灰度级，字清楚可读；整张图平均灰度 80，没有过曝。
- **不取更小的 0.2**：字只再亮一点，但整张图平均灰度到了 114，暗部的噪声被一起放大，
  画面发白并出现彩色噪点。
