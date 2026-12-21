# FontSimilarity4j

Java library to calculate font image similarity.

用 yuzu 字体识别 ONNX 模型（`yuzu_font_detector.onnx`，ResNet-50）计算文字裁图之间的字体相似度。
给定一张查询图和一组预先定义的字体样式示例图，返回相似度得分。

- 输入：query `Mat` + 一组参考 `Mat[]`（某个字体样式的示例图）
- 输出：余弦相似度得分（0~1）；多张参考图取最大相似度

## 原理

每张图经过与 Python `style_gallery.py`（`YuzuEmbedder`）相同的流程得到 6150 维字体概率向量：

```
BGR/gray Mat -> 转灰度 -> 拉伸缩放到 512x512 (bicubic) -> /255 -> NCHW float32
-> ONNX yuzu_font_detector.onnx (输入 [N,3,512,512] -> 输出 [N,6162] logits)
-> logits[:6150] 做 softmax -> L2 归一化
```

两张图的相似度 = 两个向量的点积（即余弦相似度）。

## 用法

```java
FontSimilarity fs = new FontSimilarity("yuzu_font_detector.onnx");

Mat query = FontSimilarity.readImage("test-images/wiggled.jpg");
Mat[] refs = new Mat[] {
        FontSimilarity.readImage("test-images/wiggled-2.jpg"),
        FontSimilarity.readImage("test-images/rectangle.jpg"),
};
double score = fs.score(query, refs);      // max similarity over refs
double[] all = fs.scoreAll(query, refs);   // one score per ref
float[] vec = fs.embed(query);             // 6150-dim normalized font vector

fs.close();
```

`new FontSimilarity(path, gray, batchSize)` 可关闭转灰度（`gray=false`，用彩色输入）或调整 batch。

## 测试

测试图在 `test-images/`。用 `wiggled.jpg` 和其他三张比较：

| 比较 | Java (OpenCV) | Python (style_gallery) |
| --- | --- | --- |
| wiggled vs wiggled-2 | 0.9804 | 0.9673 |
| wiggled vs rectangle | 0.0000 | 0.0000 |
| wiggled vs round | 0.0001 | 0.0002 |

两者都使用同一流程，差异来自图像缩放插值：OpenCV `INTER_CUBIC` 与 PIL `BICUBIC`
（带 antialias）略有不同，排序和结论一致。

本机需要 **JDK 26**（ORT 1.30 需要 CRT ≥ 14.44，JDK 11 自带的 `msvcp140.dll` 太旧会崩溃）：

```powershell
mvn test
```

## 目录结构（与 lama4j 相同）

```
FontSimilarity4j/
├── pom.xml                     # ORT 1.30.0 + OpenCV 4.9.0
├── yuzu_font_detector.onnx     # fp32 ONNX 模型（144 MB，未提交）
├── lib/                        # opencv_java490.dll（未提交）
├── dist-deps/                  # onnxruntime-1.30.0-nodll.jar, opencv-490.jar（未提交）
├── src/main/java/com/xulihang/FontSimilarity.java
├── src/main/resources/native/  # ORT 1.30.0 DLL + CRT 14.52 运行库（未提交）
├── src/assembly/dist.xml       # mvn package 生成 dist zip/dir
└── src/test/java/              # FontSimilarityTest (JUnit 5), Main (demo)
```

`mvn package` 之后，`target/FontSimilarity4j-dist/` 可直接运行：

```powershell
java -cp "FontSimilarity4j-dist/*;FontSimilarity4j-dist/FontSimilarity4j.jar;target/test-classes" `
     -Djava.library.path=FontSimilarity4j-dist/native --enable-native-access=ALL-UNNAMED Main
```
