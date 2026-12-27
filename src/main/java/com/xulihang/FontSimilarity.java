package com.xulihang;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import org.opencv.core.Core;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.core.Size;
import org.opencv.imgcodecs.Imgcodecs;
import org.opencv.imgproc.Imgproc;

import java.io.IOException;
import java.nio.FloatBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/**
 * Font similarity with the yuzu ResNet-50 font detector (yuzu_font_detector.onnx).
 *
 * <p>Each image is converted to a 6150-dim font-probability vector:
 * <pre>
 *   RGB (or gray) -> stretch resize 512x512 -> /255 -> NCHW float32
 *   -> ONNX ([[1,3,512,512]] -> [1,6162] logits) -> softmax on logits[0:6150] -> L2 normalize
 * </pre>
 * The similarity between a query image and a single reference image is the cosine
 * similarity of their vectors (== dot product of the L2-normalised vectors).
 * With multiple references (one style), the score is the maximum similarity over them.
 */
public class FontSimilarity {

    /** Dimension of the L2-normalised font probability vector. */
    public static final int EMBEDDING_DIM = 6150;
    private static final int NUM_FONTS = EMBEDDING_DIM;
    private static final int INPUT_SIZE = 512;
    private static final int CHANNELS = 3;

    private final OrtEnvironment env;
    private final OrtSession session;
    private final String inputName;
    private final boolean gray;
    private final int batchSize;
    private final String modelPath;
    private final String modelFingerprint;
    private double lastRunMs = -1;

    static {
        // OpenCV native library (opencv_java490.dll) is loaded once per JVM.
        System.loadLibrary(Core.NATIVE_LIBRARY_NAME);
    }

    /**
     * @param modelPath ONNX model path (yuzu_font_detector.onnx)
     */
    public FontSimilarity(String modelPath) throws OrtException {
        this(modelPath, true, 8);
    }

    /**
     * @param modelPath ONNX model path
     * @param gray      convert images to gray (matches the Python style_gallery default)
     * @param batchSize batch size used by embedBatch()
     */
    public FontSimilarity(String modelPath, boolean gray, int batchSize) throws OrtException {
        this.env = OrtEnvironment.getEnvironment();
        this.session = env.createSession(modelPath, new OrtSession.SessionOptions());
        this.inputName = session.getInputNames().iterator().next();
        this.gray = gray;
        this.batchSize = Math.max(1, batchSize);
        this.modelPath = modelPath;
        this.modelFingerprint = computeModelFingerprint(modelPath);
    }

    /** Last inference time in ms (pure session.run(), no preprocessing). */
    public double getLastRunMs() {
        return lastRunMs;
    }

    /** Dimension of the embedding vector (6150). */
    public int getEmbeddingDim() {
        return NUM_FONTS;
    }

    /** Whether images are converted to grayscale during preprocessing. */
    public boolean isGray() {
        return gray;
    }

    /** Fingerprint of the loaded ONNX model (file size + last-modified time) used to validate disk caches. */
    public String getModelFingerprint() {
        return modelFingerprint;
    }

    private static String computeModelFingerprint(String modelPath) {
        try {
            Path path = Paths.get(modelPath);
            if (Files.isRegularFile(path)) {
                return Files.size(path) + ":" + Files.getLastModifiedTime(path).toMillis();
            }
        } catch (Exception ignored) {
            // Fall through to the path-only fingerprint.
        }
        return "path:" + modelPath;
    }

    public void close() throws OrtException {
        session.close();
    }

    // ------------------------------------------------------------------
    // Public API
    // ------------------------------------------------------------------

    /**
     * Similarity score of {@code query} against reference images of one font style.
     *
     * @param query query text crop (BGR or gray Mat, 8-bit)
     * @param refs  example images of a font style (may be empty)
     * @return score in [0, 1]: max cosine similarity between the query's and the
     *         references' 6150-dim font-probability vectors; 0 if refs is empty
     */
    public double score(Mat query, Mat[] refs) throws OrtException {
        if (refs == null || refs.length == 0) return 0.0;
        List<Mat> all = new ArrayList<>(refs.length + 1);
        all.add(query);
        for (Mat r : refs) all.add(r);
        float[][] vectors = embedBatch(all.toArray(new Mat[0]));
        float[] q = vectors[0];
        double best = 0.0;
        for (int i = 1; i < vectors.length; i++) {
            double sim = dot(q, vectors[i]);
            if (sim > best) best = sim;
        }
        return best;
    }

    /**
     * All reference scores, one per reference image (in input order).
     */
    public double[] scoreAll(Mat query, Mat[] refs) throws OrtException {
        if (refs == null || refs.length == 0) return new double[0];
        List<Mat> all = new ArrayList<>(refs.length + 1);
        all.add(query);
        for (Mat r : refs) all.add(r);
        float[][] vectors = embedBatch(all.toArray(new Mat[0]));
        double[] scores = new double[refs.length];
        for (int i = 0; i < refs.length; i++) {
            scores[i] = dot(vectors[0], vectors[i + 1]);
        }
        return scores;
    }

    /** L2-normalised 6150-dim font probability vector of a single image. */
    public float[] embed(Mat image) throws OrtException {
        return embedBatch(new Mat[]{image})[0];
    }

    /**
     * Score a precomputed query embedding against precomputed reference embeddings.
     * No ONNX inference is done here: only dot products.
     *
     * @return max cosine similarity, or 0 if refVectors is null/empty
     */
    public double score(float[] queryVector, float[][] refVectors) {
        if (refVectors == null || refVectors.length == 0) return 0.0;
        double best = 0.0;
        for (float[] ref : refVectors) {
            double sim = cosine(queryVector, ref);
            if (sim > best) best = sim;
        }
        return best;
    }

    /** Like {@link #score(float[], float[][])} but embeds only the query image. */
    public double score(Mat query, float[][] refVectors) throws OrtException {
        if (refVectors == null || refVectors.length == 0) return 0.0;
        return score(embed(query), refVectors);
    }

    /** One cosine score per precomputed reference vector (in input order). */
    public double[] scoreAll(float[] queryVector, float[][] refVectors) {
        if (refVectors == null || refVectors.length == 0) return new double[0];
        double[] scores = new double[refVectors.length];
        for (int i = 0; i < refVectors.length; i++) {
            scores[i] = cosine(queryVector, refVectors[i]);
        }
        return scores;
    }

    /** Like {@link #scoreAll(float[], float[][])} but embeds only the query image. */
    public double[] scoreAll(Mat query, float[][] refVectors) throws OrtException {
        if (refVectors == null || refVectors.length == 0) return new double[0];
        return scoreAll(embed(query), refVectors);
    }

    /** L2-normalised 6150-dim font probability vectors for a batch of images. */
    public float[][] embedBatch(Mat[] images) throws OrtException {
        float[][] out = new float[images.length][];
        for (int start = 0; start < images.length; start += batchSize) {
            int end = Math.min(images.length, start + batchSize);
            int n = end - start;
            float[] input = new float[n * CHANNELS * INPUT_SIZE * INPUT_SIZE];
            for (int i = 0; i < n; i++) {
                preprocess(images[start + i], input, i * CHANNELS * INPUT_SIZE * INPUT_SIZE);
            }
            OnnxTensor tensor = OnnxTensor.createTensor(
                    env, FloatBuffer.wrap(input), new long[]{n, CHANNELS, INPUT_SIZE, INPUT_SIZE});
            try {
                long t = System.nanoTime();
                OrtSession.Result result = session.run(Map.of(inputName, tensor));
                lastRunMs = (System.nanoTime() - t) / 1e6;
                try {
                    float[][] logits = (float[][]) result.get(0).getValue();
                    for (int i = 0; i < n; i++) {
                        out[start + i] = toEmbedding(logits[i]);
                    }
                } finally {
                    result.close();
                }
            } finally {
                tensor.close();
            }
        }
        return out;
    }

    // ------------------------------------------------------------------
    // Full model output (font classes + direction + colours / geometry regression)
    // ------------------------------------------------------------------

    /**
     * Full yuzu font detector output for one text crop: top font classes, direction,
     * text/stroke colour, text size, stroke width, line spacing and angle.
     *
     * <p>Unlike {@link #embed(Mat)} this always feeds the colour image (gray=false) so the
     * colour regression values are meaningful.
     */
    public FontDetectionResult detect(Mat image, int topK) throws OrtException {
        float[][] out = runRaw(new Mat[]{image}, false);
        return new FontDetectionResult(out[0], topK, image.cols(), image.rows());
    }

    /** Like {@link #detect(Mat, int)} with topK = 5. */
    public FontDetectionResult detect(Mat image) throws OrtException {
        return detect(image, 5);
    }

    /** Full model output as a Map (see {@link FontDetectionResult#toMap()}), handy for dynamic callers. */
    public Map<String, Object> detectToMap(Mat image, int topK) throws OrtException {
        return detect(image, topK).toMap();
    }

    // ------------------------------------------------------------------
    // Helpers
    // ------------------------------------------------------------------

    /** Runs the model and returns the raw logits for each image (boolean controls gray preprocessing). */
    private float[][] runRaw(Mat[] images, boolean preprocessGray) throws OrtException {
        float[][] out = new float[images.length][];
        int batch = Math.max(1, batchSize);
        for (int start = 0; start < images.length; start += batch) {
            int end = Math.min(images.length, start + batch);
            int n = end - start;
            float[] input = new float[n * CHANNELS * INPUT_SIZE * INPUT_SIZE];
            for (int i = 0; i < n; i++) {
                preprocess(images[start + i], input, i * CHANNELS * INPUT_SIZE * INPUT_SIZE, preprocessGray);
            }
            OnnxTensor tensor = OnnxTensor.createTensor(
                    env, FloatBuffer.wrap(input), new long[]{n, CHANNELS, INPUT_SIZE, INPUT_SIZE});
            try {
                long t = System.nanoTime();
                OrtSession.Result result = session.run(Map.of(inputName, tensor));
                lastRunMs = (System.nanoTime() - t) / 1e6;
                try {
                    float[][] logits = (float[][]) result.get(0).getValue();
                    for (int i = 0; i < n; i++) {
                        out[start + i] = logits[i];
                    }
                } finally {
                    result.close();
                }
            } finally {
                tensor.close();
            }
        }
        return out;
    }

    /**
     * Writes BGR/gray image as CHW float32 (0..1) into {@code dst}.
     *
     * <p>Matches the Python reference (style_gallery.YuzuEmbedder):
     * convert("RGB") -> convert("L").convert("RGB") -> Resize(512,512, bicubic) -> /255.
     */
    private void preprocess(Mat image, float[] dst, int offset) {
        preprocess(image, dst, offset, gray);
    }

    private void preprocess(Mat image, float[] dst, int offset, boolean grayEnabled) {
        Mat rgb = image;
        Mat owned = null;
        if (image.channels() == 1) {
            owned = new Mat();
            Imgproc.cvtColor(image, owned, Imgproc.COLOR_GRAY2BGR);
            rgb = owned;
        } else if (image.channels() == 4) {
            owned = new Mat();
            Imgproc.cvtColor(image, owned, Imgproc.COLOR_BGRA2BGR);
            rgb = owned;
        }
        if (grayEnabled) {
            Mat g = new Mat();
            Imgproc.cvtColor(rgb, g, Imgproc.COLOR_BGR2GRAY);
            if (owned != null) owned.release();
            owned = g;
            rgb = g;
        }

        // Ensure CV_8UC3 or CV_8UC1 (8-bit) before resize.
        Mat src8 = rgb;
        if (rgb.depth() != CvType.CV_8U) {
            Mat conv = new Mat();
            rgb.convertTo(conv, CvType.CV_8U);
            if (owned != null) owned.release();
            owned = conv;
            src8 = conv;
        }
        // Stretch resize (aspect ratio not kept), bicubic like torchvision.
        Mat resized = new Mat();
        Imgproc.resize(src8, resized, new Size(INPUT_SIZE, INPUT_SIZE), 0, 0, Imgproc.INTER_CUBIC);
        if (owned != null) owned.release();

        Mat rgbResized = resized;
        Mat resizedOwned = null;
        if (resized.channels() == 1) {
            resizedOwned = new Mat();
            Imgproc.cvtColor(resized, resizedOwned, Imgproc.COLOR_GRAY2BGR);
            resized.release();
            rgbResized = resizedOwned;
        }
        // OpenCV loads BGR -> reverse to RGB.
        Mat rMat = new Mat();
        Imgproc.cvtColor(rgbResized, rMat, Imgproc.COLOR_BGR2RGB);
        if (resizedOwned != null) resizedOwned.release(); else rgbResized.release();

        int hw = INPUT_SIZE * INPUT_SIZE;
        byte[] data = new byte[CHANNELS * hw];
        rMat.get(0, 0, data);
        rMat.release();

        for (int c = 0; c < CHANNELS; c++) {
            for (int p = 0; p < hw; p++) {
                dst[offset + c * hw + p] = (data[p * CHANNELS + c] & 0xFF) / 255.0f;
            }
        }
    }

    /** softmax(logits[0:6150]) then L2 normalize. */
    private static float[] toEmbedding(float[] logits) {
        if (logits.length < NUM_FONTS) {
            throw new IllegalStateException("model output has " + logits.length + " classes, expected >= " + NUM_FONTS);
        }
        float max = Float.NEGATIVE_INFINITY;
        for (int i = 0; i < NUM_FONTS; i++) {
            if (logits[i] > max) max = logits[i];
        }
        float[] probs = new float[NUM_FONTS];
        double sum = 0.0;
        for (int i = 0; i < NUM_FONTS; i++) {
            float e = (float) Math.exp(logits[i] - max);
            probs[i] = e;
            sum += e;
        }
        double norm = 0.0;
        for (int i = 0; i < NUM_FONTS; i++) {
            probs[i] /= (float) sum;
            norm += (double) probs[i] * probs[i];
        }
        norm = Math.sqrt(norm);
        if (norm == 0.0) return probs;
        for (int i = 0; i < NUM_FONTS; i++) probs[i] /= (float) norm;
        return probs;
    }

    private static double dot(float[] a, float[] b) {
        double s = 0.0;
        for (int i = 0; i < a.length; i++) s += (double) a[i] * b[i];
        return s;
    }

    /** Cosine similarity of two embeddings (both are expected to be L2-normalised). */
    public static double cosine(float[] a, float[] b) {
        if (a == null || b == null || a.length != b.length) {
            throw new IllegalArgumentException(
                    "Embedding vectors must be non-null and have the same length: "
                            + (a == null ? "null" : a.length) + " vs " + (b == null ? "null" : b.length));
        }
        return dot(a, b);
    }

    /**
     * Convenience: read an image as OpenCV Mat (BGR, IMREAD_COLOR).
     * Reads via java.nio instead of Imgcodecs.imread so non-ASCII (e.g. Chinese) paths work on Windows.
     */
    public static Mat readImage(String path) {
        byte[] bytes;
        try {
            bytes = Files.readAllBytes(Paths.get(path));
        } catch (IOException e) {
            throw new IllegalArgumentException("Cannot read image: " + path, e);
        }
        Mat buf = new Mat(1, bytes.length, CvType.CV_8UC1);
        try {
            buf.put(0, 0, bytes);
            Mat m = Imgcodecs.imdecode(buf, Imgcodecs.IMREAD_COLOR);
            if (m == null || m.empty()) throw new IllegalArgumentException("Cannot decode image: " + path);
            return m;
        } finally {
            buf.release();
        }
    }
}
