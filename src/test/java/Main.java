import com.xulihang.FontSimilarity;
import org.opencv.core.Mat;

/** Demo: similarity of wiggled.jpg against the other test images. */
public class Main {
    public static void main(String[] args) throws Exception {
        String model = args.length > 0 ? args[0] : "yuzu_font_detector.onnx";
        String[] names = {"wiggled.jpg", "wiggled-2.jpg", "rectangle.jpg", "round.jpg"};
        FontSimilarity fs = new FontSimilarity(model);
        try {
            Mat[] mats = new Mat[names.length];
            for (int i = 0; i < names.length; i++) mats[i] = FontSimilarity.readImage("test-images/" + names[i]);

            System.out.println("Cosine similarity matrix (6150-dim font prob, L2-normalized):");
            for (int i = 0; i < names.length; i++) {
                for (int j = 0; j < names.length; j++) {
                    double s = fs.score(mats[i], new Mat[]{mats[j]});
                    System.out.printf("  %-15s vs %-15s %.4f%n", names[i], names[j], s);
                }
            }
            System.out.println();
            Mat wiggled = mats[0];
            System.out.printf("wiggled.jpg vs [wiggled-2, rectangle, round] score (max) = %.4f%n",
                    fs.score(wiggled, new Mat[]{mats[1], mats[2], mats[3]}));
            double[] all = fs.scoreAll(wiggled, new Mat[]{mats[1], mats[2], mats[3]});
            System.out.printf("wiggled.jpg vs each: wiggled-2=%.4f rectangle=%.4f round=%.4f%n", all[0], all[1], all[2]);
            System.out.printf("last inference ms: %.1f%n", fs.getLastRunMs());
        } finally {
            fs.close();
        }
    }
}
