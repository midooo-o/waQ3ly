package com.example.waq3ly

import com.example.waq3ly.ml.ModelConfig
import com.example.waq3ly.ml.PreprocessingParams
import org.junit.Assert.assertEquals
import org.junit.Test
import java.io.File

class ModelConfigTest {

    @Test
    fun parsesTheBundledConfig() {
        val c = ModelConfig.fromJson(File("src/main/assets/config.json").readText())
        assertEquals("v4", c.modelVersion)
        assertEquals(128, c.inputHeight)
        assertEquals(256, c.inputWidth)
        assertEquals(512, c.embeddingDim)
        assert(c.threshold > 0f && c.similarityK > 0f)
        assertEquals(null, c.targetFar)                       // balanced threshold, no bank FAR target
        val p = c.preprocessing                               // v4: binary ink, median, margin, no smart crop
        assertEquals(3, p.medianKsize)
        assertEquals(4, p.canvasPad)
        assertEquals(true, p.binaryInk)
        assertEquals(false, p.smartCrop)
        // app camera-photo adaptations (tools/app_pipeline.py APP_PREPROC, merged by install_model.py)
        assertEquals(true, p.darkestChannel)
        assertEquals(90.0, p.inkFloorRef, 0.0)
        assertEquals(15.0, p.inkFloorMin, 0.0)
        assertEquals(20, p.inkFloorCandidate)
        assertEquals(50, p.inkFloorMinPixels)
        assertEquals(90, p.inkFloorPercentile)
        assertEquals(35, p.inkFloorMinLevel)
        // tested reliability shown on the results screen (notebook: metrics.test.macro, splits.test)
        assertEquals(50, c.testWriters)
        assert(c.testForgeriesAccepted!! in 0f..1f && c.testGenuineRejected!! in 0f..1f)
    }

    @Test
    fun readsLambdaAndPreprocessingParams() {
        val json = """
            {"model_version": "v2.1", "input_height": 128, "input_width": 256, "embedding_dim": 64,
             "threshold": 0.3609, "similarity_k": 11.291, "score_lambda": 0.5, "target_far": 0.1,
             "preprocessing_params": {"max_side": 800, "bg_min_ksize": 51, "bg_ksize_div": 8, "otsu_floor": 45.0,
               "min_cc_area": 15, "crop_kernel_hw": [25, 45], "crop_keep_ratio": 0.15}}
        """.trimIndent()
        val c = ModelConfig.fromJson(json)
        assertEquals("v2.1", c.modelVersion)
        assertEquals(0.3609f, c.threshold, 1e-6f)
        assertEquals(11.291f, c.similarityK, 1e-6f)
        assertEquals(0.5f, c.scoreLambda, 1e-6f)
        assertEquals(PreprocessingParams(), c.preprocessing)
        assertEquals(0.1f, c.targetFar!!, 1e-6f)
    }

    @Test
    fun olderConfigsDefaultToPlainDistance() {
        val json = """{"input_height": 128, "input_width": 256, "embedding_dim": 64, "threshold": 0.52, "similarity_k": 6.0}"""
        val c = ModelConfig.fromJson(json)
        assertEquals(0f, c.scoreLambda, 0f)
        assertEquals("v1", c.modelVersion)
        assertEquals(null, c.targetFar)
    }
}
