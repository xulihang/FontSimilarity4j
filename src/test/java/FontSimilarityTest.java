import com.xulihang.FontSimilarity;
import org.junit.jupiter.api.Test;
import org.opencv.core.Mat;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Reproduces the Python style_gallery similarity matrix on the four test images:
 * wiggled.jpg vs wiggled-2.jpg ~0.967, vs rectangle.jpg ~0.000, vs round.jpg ~0.000.
 */
public class FontSimilarityTest {

    private static final String MODEL = "yuzu_font_detector.onnx";
    private static final String DIR = "test-images/";

    @Test
    void wiggledMatchesWiggled2() throws Exception {
        FontSimilarity fs = new FontSimilarity(MODEL);
        try {
            Mat wiggled = FontSimilarity.readImage(DIR + "wiggled.jpg");
            Mat wiggled2 = FontSimilarity.readImage(DIR + "wiggled-2.jpg");
            Mat rectangle = FontSimilarity.readImage(DIR + "rectangle.jpg");
            Mat round = FontSimilarity.readImage(DIR + "round.jpg");

            double sW2 = fs.score(wiggled, new Mat[]{wiggled2});
            double sRect = fs.score(wiggled, new Mat[]{rectangle});
            double sRound = fs.score(wiggled, new Mat[]{round});
            double sSelf = fs.score(wiggled, new Mat[]{wiggled});
            double sMulti = fs.score(wiggled, new Mat[]{rectangle, wiggled2, round});

            System.out.printf("wiggled vs wiggled-2: %.4f%n", sW2);
            System.out.printf("wiggled vs rectangle: %.4f%n", sRect);
            System.out.printf("wiggled vs round    : %.4f%n", sRound);
            System.out.printf("wiggled vs self     : %.4f%n", sSelf);
            System.out.printf("wiggled vs [rect, wiggled-2, round] max: %.4f%n", sMulti);

            assertEquals(1.0, sSelf, 1e-3);
            // Same pipeline as Python style_gallery.YuzuEmbedder (gray -> resize -> model), but
            // OpenCV INTER_CUBIC vs PIL BICUBIC differ slightly: Python gives 0.9673, OpenCV 0.9804.
            assertEquals(0.9804, sW2, 5e-3);
            assertEquals(0.0000, sRect, 5e-3);
            assertEquals(0.0001, sRound, 5e-3);
            assertEquals(sW2, sMulti, 1e-6);
            assertTrue(sW2 > sRect && sW2 > sRound);

            double[] all = fs.scoreAll(wiggled, new Mat[]{wiggled2, rectangle, round});
            assertEquals(3, all.length);
            assertEquals(sW2, all[0], 1e-6);
        } finally {
            fs.close();
        }
    }
}
