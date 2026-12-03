package com.example.waq3ly.ml

import android.content.Context
import org.json.JSONObject

/**
 * Preprocessing parameters exported by the notebook (`preprocessing_params` in config.json).
 * Defaults are the v2/v3 values, so configs written before v4 keep their exact behaviour.
 */
data class PreprocessingParams(
    val maxSide: Int = 800,
    val bgMinKsize: Int = 51,
    val bgKsizeDiv: Int = 8,
    val otsuFloor: Double = 45.0,
    val minCcArea: Int = 15,
    val cropKernelH: Int = 25,
    val cropKernelW: Int = 45,
    val cropKeepRatio: Double = 0.15,
    /** v4: 3x3 median filter after the size cap (0 = off). */
    val medianKsize: Int = 0,
    /** v4: margin in pixels between the ink and the canvas border. */
    val canvasPad: Int = 0,
    /** v4: the canvas is the binary ink mask (255) instead of the inverted gray ink intensity. */
    val binaryInk: Boolean = false,
    /** v2/v3: drop ink blobs far from the main signature (dilation + component size). */
    val smartCrop: Boolean = true,
    /**
     * App, camera photos: ink is read from the darkest colour channel instead of luminance. Blue ink is bright in
     * luminance but dark in red, so on a bluish photo its luminance barely differs from the paper. Same as luminance on
     * gray images, so scans (the training data) are unchanged.
     */
    val darkestChannel: Boolean = false,
    /**
     * App, camera photos: the Otsu floor scales with the ink's own contrast, `otsuFloor * min(1, inkLevel / inkFloorRef)`
     * but at least [inkFloorMin]. inkLevel is the [inkFloorPercentile]-th rank value of the candidate ink pixels
     * (inverted value >= max(Otsu, [inkFloorCandidate])), used once there are [inkFloorMinPixels] of them. Training scans
     * have inkLevel >= 90 almost always, so they keep the fixed floor; faint blue ballpoint (30-80) no longer loses its
     * thin strokes. An inkLevel below [inkFloorMinLevel] is noise (grain/texture of blank paper measures ~25), so the
     * fixed floor is kept. 0 = off (fixed floor). Mirrored by tools/app_pipeline.py.
     */
    val inkFloorRef: Double = 0.0,
    val inkFloorMin: Double = 15.0,
    val inkFloorCandidate: Int = 20,
    val inkFloorMinPixels: Int = 50,
    val inkFloorPercentile: Int = 90,
    val inkFloorMinLevel: Int = 35
) {
    init {
        require(medianKsize == 0 || medianKsize == 3) { "only a 3x3 median filter is supported" }
        require(inkFloorPercentile in 0..100) { "ink_floor_percentile must be 0..100" }
    }

    companion object {
        fun fromJson(p: JSONObject?): PreprocessingParams {
            val d = PreprocessingParams()
            if (p == null) return d
            val kernel = p.optJSONArray("crop_kernel_hw")
            return PreprocessingParams(
                maxSide = p.optInt("max_side", d.maxSide),
                bgMinKsize = p.optInt("bg_min_ksize", d.bgMinKsize),
                bgKsizeDiv = p.optInt("bg_ksize_div", d.bgKsizeDiv),
                otsuFloor = p.optDouble("otsu_floor", d.otsuFloor),
                minCcArea = p.optInt("min_cc_area", d.minCcArea),
                cropKernelH = kernel?.optInt(0, d.cropKernelH) ?: d.cropKernelH,
                cropKernelW = kernel?.optInt(1, d.cropKernelW) ?: d.cropKernelW,
                cropKeepRatio = p.optDouble("crop_keep_ratio", d.cropKeepRatio),
                medianKsize = p.optInt("median_ksize", d.medianKsize),
                canvasPad = p.optInt("canvas_pad", d.canvasPad),
                binaryInk = p.optBoolean("binary_ink", d.binaryInk),
                smartCrop = p.optBoolean("smart_crop", d.smartCrop),
                darkestChannel = p.optBoolean("darkest_channel", d.darkestChannel),
                inkFloorRef = p.optDouble("ink_floor_ref", d.inkFloorRef),
                inkFloorMin = p.optDouble("ink_floor_min", d.inkFloorMin),
                inkFloorCandidate = p.optInt("ink_floor_candidate", d.inkFloorCandidate),
                inkFloorMinPixels = p.optInt("ink_floor_min_pixels", d.inkFloorMinPixels),
                inkFloorPercentile = p.optInt("ink_floor_percentile", d.inkFloorPercentile),
                inkFloorMinLevel = p.optInt("ink_floor_min_level", d.inkFloorMinLevel)
            )
        }
    }
}

/**
 * Everything the app needs to reproduce the notebook's decision. Loaded from assets/config.json,
 * so a retrained model only needs a new .tflite + config.json; no code change.
 */
data class ModelConfig(
    val modelVersion: String,
    val inputHeight: Int,
    val inputWidth: Int,
    val embeddingDim: Int,
    /** ACCEPT if score <= threshold. */
    val threshold: Float,
    /** Steepness of the similarity curve (50 % exactly at the threshold). */
    val similarityK: Float,
    /** score = d_centroid - scoreLambda * reference_spread (0 = plain centroid distance). */
    val scoreLambda: Float,
    val preprocessing: PreprocessingParams,
    /** Bank policy: max share of skilled forgeries accepted (null for configs from before v3). */
    val targetFar: Float? = null,
    /** Measured on the notebook's held-out test writers (null for older configs): share of skilled forgeries accepted. */
    val testForgeriesAccepted: Float? = null,
    /** Measured on the held-out test writers: share of genuine signatures rejected. */
    val testGenuineRejected: Float? = null,
    /** Number of held-out test writers those two rates come from. */
    val testWriters: Int? = null,
    val modelFilename: String = "signature_embedding.tflite"
) {
    companion object {
        const val CONFIG_ASSET = "config.json"

        fun fromJson(text: String): ModelConfig {
            val o = JSONObject(text)
            val params = PreprocessingParams.fromJson(o.optJSONObject("preprocessing_params"))
            return ModelConfig(
                modelVersion = o.optString("model_version", "v1"),
                inputHeight = o.getInt("input_height"),
                inputWidth = o.getInt("input_width"),
                embeddingDim = o.getInt("embedding_dim"),
                threshold = o.getDouble("threshold").toFloat(),
                similarityK = o.getDouble("similarity_k").toFloat(),
                scoreLambda = o.optDouble("score_lambda", 0.0).toFloat(),
                preprocessing = params,
                targetFar = if (o.has("target_far") && !o.isNull("target_far")) o.getDouble("target_far").toFloat() else null,
                testForgeriesAccepted = testMacro(o, "FAR_skilled"),
                testGenuineRejected = testMacro(o, "FRR"),
                testWriters = o.optJSONObject("splits")?.optJSONObject("test")?.let { t ->
                    t.keys().asSequence().sumOf { t.optJSONArray(it)?.length() ?: 0 }.takeIf { it > 0 }
                }
            )
        }

        /** metrics.test.macro.<key> written by the v4 notebook, or null. */
        private fun testMacro(o: JSONObject, key: String): Float? {
            val m = o.optJSONObject("metrics")?.optJSONObject("test")?.optJSONObject("macro") ?: return null
            return if (m.has(key) && !m.isNull(key)) m.getDouble(key).toFloat() else null
        }

        fun load(context: Context): ModelConfig =
            context.assets.open(CONFIG_ASSET).bufferedReader().use { fromJson(it.readText()) }
    }
}
