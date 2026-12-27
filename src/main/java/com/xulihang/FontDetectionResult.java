package com.xulihang;

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Full yuzu font detector inference result of one text crop.
 *
 * <p>The model outputs {@code [N, 6162]} logits with the following layout:
 * <pre>
 *   [0, 6150)     font classes (softmax)     -> {@link #topFonts}, {@link #fontProbs}
 *   [6150, 6152)  text direction (softmax)   -> {@link #directionLtr}, {@link #directionTtb}
 *   [6152, 6162)  regression values (sigmoid) -> colours, size, stroke width, line spacing, angle
 * </pre>
 */
public final class FontDetectionResult {

    /** One entry of the top-k font predictions. */
    public static final class FontPrediction {
        public final int index;
        public final double probability;

        FontPrediction(int index, double probability) {
            this.index = index;
            this.probability = probability;
        }
    }

    /** Softmax font class probabilities, length 6150 (same order as the logits). */
    public final float[] fontProbs;

    /** Top font predictions sorted by probability descending (length = requested topK). */
    public final FontPrediction[] topFonts;

    /** Text direction: left-to-right probability and top-to-bottom probability. */
    public final double directionLtr;
    public final double directionTtb;

    /** Text colour estimated by the model as RGB, each channel 0..255. */
    public final int[] textColorRgb;

    /** Stroke (outline) colour estimated by the model as RGB, each channel 0..255. */
    public final int[] strokeColorRgb;

    /** Text size / crop width ratio. */
    public final double textSizeOverWidth;

    /** Stroke width / crop width ratio. */
    public final double strokeWidthOverWidth;

    /** Line spacing / crop width ratio. */
    public final double lineSpacingOverWidth;

    /** Text angle in degrees (model regression mapped from [0,1] to [-90, 90]). */
    public final double angleDeg;

    /** Crop width in pixels used to convert the ratios to pixels. */
    public final int imageWidth;
    public final int imageHeight;

    FontDetectionResult(float[] logits, int topK, int imageWidth, int imageHeight) {
        if (logits.length < 6162) {
            throw new IllegalStateException("model output has " + logits.length
                    + " values, expected 6162 (6150 fonts + 2 direction + 10 regression)");
        }
        this.imageWidth = imageWidth;
        this.imageHeight = imageHeight;

        double[] font = softmax(logits, 0, FontSimilarity.EMBEDDING_DIM);
        this.fontProbs = new float[FontSimilarity.EMBEDDING_DIM];
        for (int i = 0; i < fontProbs.length; i++) fontProbs[i] = (float) font[i];

        int k = Math.max(1, Math.min(topK, FontSimilarity.EMBEDDING_DIM));
        this.topFonts = topK(font, k);

        double[] dir = softmax(logits, 6150, 2);
        this.directionLtr = dir[0];
        this.directionTtb = dir[1];

        double r = sigmoid(logits[6152]);
        double g = sigmoid(logits[6153]);
        double b = sigmoid(logits[6154]);
        this.textColorRgb = new int[]{to255(r), to255(g), to255(b)};
        this.textSizeOverWidth = sigmoid(logits[6155]);
        this.strokeWidthOverWidth = sigmoid(logits[6156]);
        double sr = sigmoid(logits[6157]);
        double sg = sigmoid(logits[6158]);
        double sb = sigmoid(logits[6159]);
        this.strokeColorRgb = new int[]{to255(sr), to255(sg), to255(sb)};
        this.lineSpacingOverWidth = sigmoid(logits[6160]);
        this.angleDeg = sigmoid(logits[6161]) * 180.0 - 90.0;
    }

    public double getTextSizePx() {
        return textSizeOverWidth * imageWidth;
    }

    public double getStrokeWidthPx() {
        return strokeWidthOverWidth * imageWidth;
    }

    public double getLineSpacingPx() {
        return lineSpacingOverWidth * imageWidth;
    }

    /** Text colour as "r,g,b" (same format ImageTrans uses for textColor). */
    public String getTextColor() {
        return textColorRgb[0] + "," + textColorRgb[1] + "," + textColorRgb[2];
    }

    /** Stroke colour as "r,g,b". */
    public String getStrokeColor() {
        return strokeColorRgb[0] + "," + strokeColorRgb[1] + "," + strokeColorRgb[2];
    }

    /** Keys of the map returned by {@link #toMap()}. */
    public static final String KEY_FONT_PROBS = "fontProbs";
    public static final String KEY_TOP_INDICES = "topFontIndices";
    public static final String KEY_TOP_PROBABILITIES = "topFontProbabilities";
    public static final String KEY_DIRECTION_LTR = "directionLtr";
    public static final String KEY_DIRECTION_TTB = "directionTtb";
    public static final String KEY_TEXT_COLOR = "textColor";
    public static final String KEY_STROKE_COLOR = "strokeColor";
    public static final String KEY_TEXT_SIZE = "textSizeOverWidth";
    public static final String KEY_STROKE_WIDTH = "strokeWidthOverWidth";
    public static final String KEY_LINE_SPACING = "lineSpacingOverWidth";
    public static final String KEY_ANGLE = "angleDeg";
    public static final String KEY_IMAGE_WIDTH = "imageWidth";
    public static final String KEY_IMAGE_HEIGHT = "imageHeight";

    /**
     * Result as a plain map for list/dict based callers (e.g. a B4J Map).
     * Arrays are boxed (Float[], Integer[], Double[]) so they can be read through JavaObject.
     */
    public Map<String, Object> toMap() {
        Map<String, Object> m = new LinkedHashMap<>();
        Float[] fp = new Float[fontProbs.length];
        for (int i = 0; i < fp.length; i++) fp[i] = fontProbs[i];
        int[] indices = new int[topFonts.length];
        double[] probs = new double[topFonts.length];
        for (int i = 0; i < topFonts.length; i++) {
            indices[i] = topFonts[i].index;
            probs[i] = topFonts[i].probability;
        }
        m.put(KEY_FONT_PROBS, fp);
        m.put(KEY_TOP_INDICES, indices);
        m.put(KEY_TOP_PROBABILITIES, probs);

        m.put(KEY_DIRECTION_LTR, directionLtr);
        m.put(KEY_DIRECTION_TTB, directionTtb);
        m.put(KEY_TEXT_COLOR, getTextColor());
        m.put(KEY_STROKE_COLOR, getStrokeColor());
        m.put(KEY_TEXT_SIZE, textSizeOverWidth);
        m.put(KEY_STROKE_WIDTH, strokeWidthOverWidth);
        m.put(KEY_LINE_SPACING, lineSpacingOverWidth);
        m.put(KEY_ANGLE, angleDeg);
        m.put(KEY_IMAGE_WIDTH, imageWidth);
        m.put(KEY_IMAGE_HEIGHT, imageHeight);
        return m;
    }

    private static double[] softmax(float[] logits, int offset, int n) {
        double max = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < n; i++) {
            if (logits[offset + i] > max) max = logits[offset + i];
        }
        double[] out = new double[n];
        double sum = 0.0;
        for (int i = 0; i < n; i++) {
            out[i] = Math.exp(logits[offset + i] - max);
            sum += out[i];
        }
        for (int i = 0; i < n; i++) out[i] /= sum;
        return out;
    }

    private static FontPrediction[] topK(double[] probs, int k) {
        int[] idx = new int[0];
        for (int i = 0; i < probs.length; i++) {
            double p = probs[i];
            if (idx.length == k && p <= probs[idx[k - 1]]) continue;
            // insert i into idx (sorted by probability descending)
            int len = idx.length;
            int newLen = Math.min(k, len + 1);
            int[] next = new int[newLen];
            int pos = 0;
            while (pos < len && probs[idx[pos]] >= p) {
                next[pos] = idx[pos];
                pos++;
            }
            if (pos < newLen) {
                next[pos++] = i;
            }
            for (int j = pos; j < newLen; j++) {
                next[j] = idx[j - 1];
            }
            idx = next;
        }
        FontPrediction[] out = new FontPrediction[idx.length];
        for (int i = 0; i < idx.length; i++) out[i] = new FontPrediction(idx[i], probs[idx[i]]);
        return out;
    }

    private static double sigmoid(double x) {
        return 1.0 / (1.0 + Math.exp(-x));
    }

    private static int to255(double v) {
        return (int) Math.round(Math.max(0.0, Math.min(1.0, v)) * 255.0);
    }
}
