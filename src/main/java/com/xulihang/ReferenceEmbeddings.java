package com.xulihang;

import ai.onnxruntime.OrtException;
import org.opencv.core.Mat;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.EOFException;
import java.io.IOException;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collection;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Disk-cached reference image embeddings for {@link FontSimilarity}.
 *
 * <p>Reference images (predefined font style examples) are usually fixed while queries change.
 * {@link FontSimilarity#score(Mat, Mat[])} re-runs the ONNX model on every reference image for
 * each call; this class lets you embed each reference once and persist the vectors to disk.
 * At query time only the query image needs an inference pass:
 * <pre>
 *   FontSimilarity fs = new FontSimilarity("yuzu_font_detector.onnx");
 *
 *   // once (offline or first run): computes missing vectors and writes the cache file
 *   ReferenceEmbeddings refs = ReferenceEmbeddings.loadOrBuild(
 *           Paths.get("style_refs.emb"), fs, Arrays.asList("refs/a.jpg", "refs/b.jpg"));
 *
 *   // per query: only embed the query, then compare against cached vectors
 *   float[] q = fs.embed(FontSimilarity.readImage("query.jpg"));
 *   double score = fs.score(q, refs.getMany("refs/a.jpg", "refs/b.jpg"));
 * </pre>
 *
 * <p>The cache header stores the model fingerprint (file size + mtime), gray flag and embedding
 * dimension. Loading a cache built with a different model or preprocessing fails with an
 * {@link IOException} so stale vectors are never silently used.
 *
 * <p>File format (big-endian):
 * <pre>
 *   int    magic "FSIM"
 *   int    version (1)
 *   UTF    model fingerprint
 *   bool   gray
 *   int    embedding dim (6150)
 *   int    entry count
 *   repeat entry count times:
 *     UTF    key (e.g. reference image path)
 *     float[dim]  L2-normalised embedding
 * </pre>
 */
public final class ReferenceEmbeddings {

    private static final int MAGIC = 0x4653494D; // "FSIM"
    private static final int VERSION = 1;
    private static final int MAX_ENTRIES = 1_000_000;

    private final FontSimilarity fontSimilarity;
    private final String modelFingerprint;
    private final boolean gray;
    private final int dim;
    private final Map<String, float[]> entries = new LinkedHashMap<>();

    /** Creates an empty in-memory cache bound to {@code fontSimilarity}'s model/preprocessing settings. */
    public ReferenceEmbeddings(FontSimilarity fontSimilarity) {
        if (fontSimilarity == null) throw new IllegalArgumentException("fontSimilarity must not be null");
        this.fontSimilarity = fontSimilarity;
        this.modelFingerprint = fontSimilarity.getModelFingerprint();
        this.gray = fontSimilarity.isGray();
        this.dim = fontSimilarity.getEmbeddingDim();
    }

    private ReferenceEmbeddings(FontSimilarity fontSimilarity, String modelFingerprint, boolean gray,
                                int dim, Map<String, float[]> entries) {
        this.fontSimilarity = fontSimilarity;
        this.modelFingerprint = modelFingerprint;
        this.gray = gray;
        this.dim = dim;
        this.entries.putAll(entries);
    }

    // ------------------------------------------------------------------
    // Cache creation / persistence
    // ------------------------------------------------------------------

    /** Embeds every path that is not already in the cache and returns the in-memory cache. */
    public static ReferenceEmbeddings build(FontSimilarity fontSimilarity, Collection<String> imagePaths)
            throws OrtException, IOException {
        ReferenceEmbeddings cache = new ReferenceEmbeddings(fontSimilarity);
        if (imagePaths != null) {
            for (String path : imagePaths) {
                if (path != null && !cache.containsKey(path)) {
                    cache.embedOrGet(path, path);
                }
            }
        }
        return cache;
    }

    /**
     * Loads the cache file when it is valid for {@code fontSimilarity}; otherwise (missing, corrupt,
     * or built with a different model / gray setting) rebuilds it from {@code imagePaths}.
     * Missing entries are computed; if anything was rebuilt or added, the cache file is saved.
     */
    public static ReferenceEmbeddings loadOrBuild(Path cacheFile, FontSimilarity fontSimilarity,
                                                  Collection<String> imagePaths)
            throws OrtException, IOException {
        ReferenceEmbeddings cache = null;
        if (cacheFile != null && Files.isRegularFile(cacheFile)) {
            try {
                cache = load(cacheFile, fontSimilarity);
            } catch (IOException e) {
                System.err.println("Rebuilding reference embedding cache " + cacheFile + ": " + e.getMessage());
            }
        }
        boolean rebuilt = cache == null;
        if (cache == null) {
            cache = new ReferenceEmbeddings(fontSimilarity);
        }
        boolean added = false;
        if (imagePaths != null) {
            for (String path : imagePaths) {
                if (path != null && !cache.containsKey(path)) {
                    cache.embedOrGet(path, path);
                    added = true;
                }
            }
        }
        if (cacheFile != null && (rebuilt || added)) {
            cache.save(cacheFile);
        }
        return cache;
    }

    /** Varargs convenience overload of {@link #loadOrBuild(Path, FontSimilarity, Collection)}. */
    public static ReferenceEmbeddings loadOrBuild(Path cacheFile, FontSimilarity fontSimilarity,
                                                  String... imagePaths)
            throws OrtException, IOException {
        return loadOrBuild(cacheFile, fontSimilarity,
                imagePaths == null ? Collections.emptyList() : Arrays.asList(imagePaths));
    }

    /**
     * Loads and validates a cache file.
     *
     * @throws IOException if the file is corrupt or was built with a different model, gray setting
     *                     or embedding dimension
     */
    public static ReferenceEmbeddings load(Path cacheFile, FontSimilarity fontSimilarity) throws IOException {
        if (cacheFile == null) throw new IllegalArgumentException("cacheFile must not be null");
        if (fontSimilarity == null) throw new IllegalArgumentException("fontSimilarity must not be null");
        try (DataInputStream in = new DataInputStream(new BufferedInputStream(Files.newInputStream(cacheFile)))) {
            int magic = in.readInt();
            int version = in.readInt();
            if (magic != MAGIC || version != VERSION) {
                throw new IOException("Not a supported FontSimilarity reference embedding cache: " + cacheFile);
            }
            String fingerprint = in.readUTF();
            boolean cachedGray = in.readBoolean();
            int cachedDim = in.readInt();
            if (cachedDim != fontSimilarity.getEmbeddingDim()) {
                throw new IOException("Cache embedding dim " + cachedDim + " does not match current model dim "
                        + fontSimilarity.getEmbeddingDim() + "; rebuild the cache.");
            }
            if (cachedGray != fontSimilarity.isGray()) {
                throw new IOException("Cache was built with gray=" + cachedGray + " but FontSimilarity uses gray="
                        + fontSimilarity.isGray() + "; rebuild the cache.");
            }
            if (!fingerprint.equals(fontSimilarity.getModelFingerprint())) {
                throw new IOException("Cache was built for a different ONNX model (" + fingerprint
                        + " vs " + fontSimilarity.getModelFingerprint() + "); rebuild the cache.");
            }
            int count = in.readInt();
            if (count < 0 || count > MAX_ENTRIES) {
                throw new IOException("Corrupt cache: invalid entry count " + count);
            }
            Map<String, float[]> loaded = new LinkedHashMap<>(count * 2);
            try {
                for (int i = 0; i < count; i++) {
                    String key = in.readUTF();
                    float[] vector = new float[cachedDim];
                    for (int j = 0; j < cachedDim; j++) {
                        vector[j] = in.readFloat();
                    }
                    loaded.put(key, vector);
                }
            } catch (EOFException e) {
                throw new IOException("Truncated reference embedding cache: " + cacheFile, e);
            }
            return new ReferenceEmbeddings(fontSimilarity, fingerprint, cachedGray, cachedDim, loaded);
        }
    }

    /** Writes the cache atomically (temporary file + move) so a crash cannot leave a half-written file. */
    public void save(Path cacheFile) throws IOException {
        if (cacheFile == null) throw new IllegalArgumentException("cacheFile must not be null");
        Path parent = cacheFile.toAbsolutePath().getParent();
        if (parent != null) Files.createDirectories(parent);
        Path tmp = cacheFile.resolveSibling(cacheFile.getFileName().toString() + ".tmp");
        List<String> keys = new ArrayList<>(entries.keySet());
        Collections.sort(keys);
        try (DataOutputStream out = new DataOutputStream(new BufferedOutputStream(Files.newOutputStream(tmp)))) {
            out.writeInt(MAGIC);
            out.writeInt(VERSION);
            out.writeUTF(modelFingerprint);
            out.writeBoolean(gray);
            out.writeInt(dim);
            out.writeInt(keys.size());
            for (String key : keys) {
                float[] vector = entries.get(key);
                if (vector == null || vector.length != dim) {
                    throw new IOException("Invalid embedding for key '" + key + "': expected dim " + dim);
                }
                out.writeUTF(key);
                for (float v : vector) out.writeFloat(v);
            }
        }
        try {
            Files.move(tmp, cacheFile, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
        } catch (AtomicMoveNotSupportedException e) {
            Files.move(tmp, cacheFile, StandardCopyOption.REPLACE_EXISTING);
        }
    }

    // ------------------------------------------------------------------
    // In-memory operations
    // ------------------------------------------------------------------

    /** Returns the cached vector for {@code key}, embedding {@code image} first if missing. */
    public float[] embedOrGet(String key, Mat image) throws OrtException {
        if (key == null) throw new IllegalArgumentException("key must not be null");
        float[] cached = entries.get(key);
        if (cached != null) return cached;
        float[] vector = fontSimilarity.embed(image);
        entries.put(key, vector);
        return vector;
    }

    /** Reads {@code imagePath}, returns its cached vector, or embeds it first if missing. */
    public float[] embedOrGet(String key, String imagePath) throws OrtException {
        if (key == null) throw new IllegalArgumentException("key must not be null");
        float[] cached = entries.get(key);
        if (cached != null) return cached;
        Mat image = FontSimilarity.readImage(imagePath);
        try {
            return embedOrGet(key, image);
        } finally {
            image.release();
        }
    }

    public boolean containsKey(String key) {
        return entries.containsKey(key);
    }

    public float[] get(String key) {
        float[] vector = entries.get(key);
        if (vector == null) {
            throw new IllegalArgumentException("No reference embedding for key '" + key + "'.");
        }
        return vector;
    }

    /** Returns the embedding vectors for the given keys, e.g. to pass to {@link FontSimilarity#score(float[], float[][])}. */
    public float[][] getMany(String... keys) {
        if (keys == null) return new float[0][];
        float[][] out = new float[keys.length][];
        for (int i = 0; i < keys.length; i++) out[i] = get(keys[i]);
        return out;
    }

    /** Stores a precomputed vector under {@code key} (defensive copy, dimension checked). */
    public void put(String key, float[] vector) {
        if (key == null) throw new IllegalArgumentException("key must not be null");
        if (vector == null || vector.length != dim) {
            throw new IllegalArgumentException("Embedding must have length " + dim);
        }
        entries.put(key, Arrays.copyOf(vector, vector.length));
    }

    public int size() {
        return entries.size();
    }

    public Set<String> keys() {
        return Collections.unmodifiableSet(entries.keySet());
    }

    /** Unmodifiable snapshot of the cached key -> vector map. */
    public Map<String, float[]> asMap() {
        return Collections.unmodifiableMap(new LinkedHashMap<>(entries));
    }
}
