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

## 预计算并缓存参考图 embedding

`score(Mat query, Mat[] refs)` / `scoreAll` 每次都会把 query 和所有参考图一起送进模型，即每个 query
要做 1+R 次推理（R 为参考图数量）。参考图（预定义样式示例）通常固定，可以提前算好 embedding 存盘，
之后每个 query 只需推理 1 次，其余用点积比较（6150 维向量约 24.6 KB，加载毫秒级）：

```java
FontSimilarity fs = new FontSimilarity("yuzu_font_detector.onnx");
String[] refs = {"refs/style3/a.jpg", "refs/style3/b.jpg"};

// 离线或首次运行：计算缺少的参考向量并写入缓存文件（已存在且有效则直接加载）
ReferenceEmbeddings cache = ReferenceEmbeddings.loadOrBuild(
        Paths.get("style_refs.emb"), fs, refs);

// 在线查询：只对 query 推理一次，然后用缓存的参考向量打分（纯点积）
Mat query = FontSimilarity.readImage("query.jpg");
float[] q = fs.embed(query);
double best = fs.score(q, cache.getMany(refs));       // = fs.score(query, refs)
double[] all = fs.scoreAll(q, cache.getMany(refs));   // 每个参考图的分数
```

- 索引缓存按 key 存向量，key 常用参考图路径（也可自行 `embedOrGet(key, path)` / `put(key, vector)`）。
- 缓存文件是二进制 `.emb`（magic `FSIM`、版本、模型指纹、gray 标志、维度 6150、条目数，
  每条：key + float32[6150]），写入用临时文件 + 原子替换。
- **自动失效**：header 记录模型文件指纹（大小 + mtime）、`gray` 和 embedding 维度；用不同模型/
  `gray` 配置 `load()` 会抛 `IOException`，`loadOrBuild()` 会自动重建并覆盖。参考图列表新增条目时
  只计算缺少的那几张并保存。
- `loadOrBuild` 适用于固定参考图；如果某张参考图被替换但路径没变，请用新的 key（或内容 hash），
  或删除缓存文件后重建。
- 新增 API：`FontSimilarity.embed(Mat)`、`score(float[] queryVec, float[][] refVecs)`、
  `score(Mat query, float[][] refVecs)`、`scoreAll(...)` 重载、`cosine(float[], float[])`、
  `getEmbeddingDim()`、`isGray()`、`getModelFingerprint()`；以及 `ReferenceEmbeddings` 类。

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
├── src/main/java/com/xulihang/ReferenceEmbeddings.java  # 参考图 embedding 磁盘缓存
├── src/main/resources/native/  # ORT 1.30.0 DLL + CRT 14.52 运行库（未提交）
├── src/assembly/dist.xml       # mvn package 生成 dist zip/dir
└── src/test/java/              # FontSimilarityTest (JUnit 5), ReferenceEmbeddingsTest, Main (demo)
```

`mvn package` 之后，`target/FontSimilarity4j-dist/` 可直接运行：

```powershell
java -cp "FontSimilarity4j-dist/*;FontSimilarity4j-dist/FontSimilarity4j.jar;target/test-classes" `
     -Djava.library.path=FontSimilarity4j-dist/native --enable-native-access=ALL-UNNAMED Main
```
