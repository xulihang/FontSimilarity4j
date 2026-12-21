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

import java.nio.FloatBuffer;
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

    private static final int NUM_FONTS = 6150;
    private static final int INPUT_SIZE = 512;
    private static final int CHANNELS = 3;

    private final OrtEnvironment env;
    private final OrtSession session;
    private final String inputName;
    private final boolean gray;
    private final int batchSize;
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
    }

    /** Last inference time in ms (pure session.run(), no preprocessing). */
    public double getLastRunMs() {
        return lastRunMs;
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
    // Helpers
    // ------------------------------------------------------------------

    /**
     * Writes BGR/gray image as CHW float32 (0..1) into {@code dst}.
     *
     * <p>Matches the Python reference (style_gallery.YuzuEmbedder):
     * convert("RGB") -> convert("L").convert("RGB") -> Resize(512,512, bicubic) -> /255.
     */
    private void preprocess(Mat image, float[] dst, int offset) {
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
        if (gray) {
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

    /** Convenience: read an image as OpenCV Mat (BGR, IMREAD_COLOR). */
    public static Mat readImage(String path) {
        Mat m = Imgcodecs.imread(path, Imgcodecs.IMREAD_COLOR);
        if (m == null || m.empty()) throw new IllegalArgumentException("Cannot read image: " + path);
        return m;
    }
}
