import com.xulihang.FontSimilarity;
import com.xulihang.ReferenceEmbeddings;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.opencv.core.Mat;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Tests for disk-cached reference embeddings (only the query is run through the model). */
public class ReferenceEmbeddingsTest {

    private static final String MODEL = "yuzu_font_detector.onnx";
    private static final String DIR = "test-images/";
    private static final List<String> REF_PATHS = Arrays.asList(
            DIR + "wiggled-2.jpg", DIR + "rectangle.jpg", DIR + "round.jpg");

    @Test
    void cacheRoundTripMatchesDirectScoring(@TempDir Path tempDir) throws Exception {
        Path cacheFile = tempDir.resolve("nested/style_refs.emb");
        FontSimilarity fs = new FontSimilarity(MODEL);
        try {
            ReferenceEmbeddings cache = ReferenceEmbeddings.loadOrBuild(cacheFile, fs, REF_PATHS);
            assertEquals(REF_PATHS.size(), cache.size());
            assertTrue(Files.isRegularFile(cacheFile));

            ReferenceEmbeddings loaded = ReferenceEmbeddings.load(cacheFile, fs);
            assertEquals(cache.size(), loaded.size());
            for (String key : REF_PATHS) {
                assertArrayEquals(cache.get(key), loaded.get(key), 0f);
            }

            Mat wiggled = FontSimilarity.readImage(DIR + "wiggled.jpg");
            Mat wiggled2 = FontSimilarity.readImage(DIR + "wiggled-2.jpg");
            Mat rectangle = FontSimilarity.readImage(DIR + "rectangle.jpg");
            Mat round = FontSimilarity.readImage(DIR + "round.jpg");
            Mat[] refMats = new Mat[]{wiggled2, rectangle, round};

            double direct = fs.score(wiggled, refMats);
            float[] q = fs.embed(wiggled);
            double capped = fs.score(q, loaded.getMany(REF_PATHS.toArray(new String[0])));
            double cappedQueryMat = fs.score(wiggled, loaded.getMany(REF_PATHS.toArray(new String[0])));
            assertEquals(direct, capped, 1e-5);
            assertEquals(direct, cappedQueryMat, 1e-5);

            double[] allCached = fs.scoreAll(q, loaded.getMany(REF_PATHS.toArray(new String[0])));
            double[] allDirect = fs.scoreAll(wiggled, refMats);
            assertEquals(allDirect.length, allCached.length);
            for (int i = 0; i < allDirect.length; i++) {
                assertEquals(allDirect[i], allCached[i], 1e-5);
            }
        } finally {
            fs.close();
        }
    }

    @Test
    void staleCacheIsRejectedAndRebuilt(@TempDir Path tempDir) throws Exception {
        Path cacheFile = tempDir.resolve("style_refs.emb");
        FontSimilarity gray = new FontSimilarity(MODEL, true, 8);
        FontSimilarity color = new FontSimilarity(MODEL, false, 8);
        try {
            ReferenceEmbeddings.loadOrBuild(cacheFile, gray, REF_PATHS);

            // Cache built with gray=true must not be silently used with gray=false.
            assertThrows(IOException.class, () -> ReferenceEmbeddings.load(cacheFile, color));

            // loadOrBuild detects the mismatch, rebuilds and overwrites the cache.
            ReferenceEmbeddings rebuilt = ReferenceEmbeddings.loadOrBuild(cacheFile, color, REF_PATHS);
            assertEquals(REF_PATHS.size(), rebuilt.size());
            ReferenceEmbeddings reloaded = ReferenceEmbeddings.load(cacheFile, color);
            for (String key : REF_PATHS) {
                assertArrayEquals(rebuilt.get(key), reloaded.get(key), 0f);
            }
            // The old gray=true model can no longer load the rebuilt cache.
            assertThrows(IOException.class, () -> ReferenceEmbeddings.load(cacheFile, gray));
        } finally {
            gray.close();
            color.close();
        }
    }

    @Test
    void corruptCacheIsRebuilt(@TempDir Path tempDir) throws Exception {
        Path cacheFile = tempDir.resolve("corrupt.emb");
        Files.write(cacheFile, "not a cache".getBytes());
        FontSimilarity fs = new FontSimilarity(MODEL);
        try {
            assertThrows(IOException.class, () -> ReferenceEmbeddings.load(cacheFile, fs));
            ReferenceEmbeddings rebuilt = ReferenceEmbeddings.loadOrBuild(cacheFile, fs, REF_PATHS);
            assertEquals(REF_PATHS.size(), rebuilt.size());
            ReferenceEmbeddings loaded = ReferenceEmbeddings.load(cacheFile, fs);
            assertEquals(REF_PATHS.size(), loaded.size());
        } finally {
            fs.close();
        }
    }
}
