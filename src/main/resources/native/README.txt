native/ 目录存放 Windows 原生库（不提交到 git）：
  onnxruntime.dll, onnxruntime4j_jni.dll, onnxruntime_providers_shared.dll  - ORT 1.30.0
  msvcp140*.dll, vcruntime140*.dll, concrt140.dll                           - VC++ 14.52 运行库
  onnxruntime_providers_webgpu.dll, dxcompiler.dll                         - ORT WebGPU 插件 EP

FontSimilarity 使用 CPU 推理，需要 onnxruntime*.dll 和 CRT 运行库。
运行需要 JDK 26（ORT 1.30 需要 CRT >= 14.44，JDK 11 自带 msvcp140.dll 太旧会崩溃）。

lib/opencv_java490.dll                      - OpenCV 4.9.0 原生库（-Djava.library.path）
dist-deps/onnxruntime-1.30.0-nodll.jar,
dist-deps/opencv-490.jar                    - 发布包用的 jar（不含重复 DLL）
yuzu_font_detector.onnx                     - 字体识别模型
