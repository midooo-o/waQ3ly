package com.example.waq3ly

import com.example.waq3ly.ml.ModelConfig
import com.example.waq3ly.ml.PreprocessingParams
import com.example.waq3ly.ml.SignatureScoring
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/** Decision math vs values computed in Python by the notebook (v1 golden vectors, see v1_scoring_vectors.json). */
class ScoringTest {

    private val v = JSONObject(javaClass.classLoader!!.getResourceAsStream("v1_scoring_vectors.json")!!
        .bufferedReader().readText())

    private fun vec(key: String): FloatArray {
        val a: JSONArray = v.getJSONArray(key)
        return FloatArray(a.length()) { a.getDouble(it).toFloat() }
    }

    private fun config(lambda: Float = 0f) = ModelConfig(
        modelVersion = "test", inputHeight = 128, inputWidth = 256, embeddingDim = 64,
        threshold = 0.5f, similarityK = 10f, scoreLambda = lambda, preprocessing = PreprocessingParams()
    )

    @Test
    fun centroidAndDistancesMatchPython() {
        val refs = listOf(vec("r1"), vec("r2"), vec("r3"))
        val c = SignatureScoring.centroid(refs)
        val expected = vec("centroid")
        for (i in c.indices) assertEquals(expected[i], c[i], 1e-5f)

        assertEquals(v.getDouble("d_gen").toFloat(), SignatureScoring.distance(c, vec("q_gen")), 1e-5f)
        assertEquals(v.getDouble("d_forg").toFloat(), SignatureScoring.distance(c, vec("q_forg")), 1e-5f)
        val each = v.getJSONArray("d_each_gen")
        refs.forEachIndexed { i, r -> assertEquals(each.getDouble(i).toFloat(), SignatureScoring.distance(r, vec("q_gen")), 1e-5f) }
    }

    @Test
    fun scoreUsesSpreadAndThreshold() {
        val refs = listOf(vec("r1"), vec("r2"), vec("r3"))
        val c = SignatureScoring.centroid(refs)
        val spread = SignatureScoring.spread(refs)
        val expectedSpread = (SignatureScoring.distance(refs[0], refs[1]) +
            SignatureScoring.distance(refs[0], refs[2]) + SignatureScoring.distance(refs[1], refs[2])) / 3f
        assertEquals(expectedSpread, spread, 1e-6f)

        val r0 = SignatureScoring.evaluate(refs, c, spread, vec("q_gen"), config(0f))
        assertEquals(r0.centroidDistance, r0.score, 1e-7f)
        val r5 = SignatureScoring.evaluate(refs, c, spread, vec("q_gen"), config(0.5f))
        assertEquals(r5.centroidDistance - 0.5f * spread, r5.score, 1e-6f)
        assertEquals(r5.score <= 0.5f, r5.isAccepted)
        assertEquals(1, r5.closestReferenceIndex) // d_each_gen = [0.227, 0.254, 0.256]
    }

    @Test
    fun twoOutcomesOnlyWithFiftyPercentAtTheThreshold() {
        assertEquals(50f, SignatureScoring.similarity(0.5f, 0.5f, 10f), 1e-4f)
        assertTrue(SignatureScoring.similarity(0.3f, 0.5f, 10f) > 85f)
        // boundary: exactly at the threshold the decision is ACCEPT (score <= threshold), just above it REJECT
        val refs = listOf(floatArrayOf(1f, 0f), floatArrayOf(1f, 0f), floatArrayOf(1f, 0f))
        val q = floatArrayOf(0f, 1f)
        val d = SignatureScoring.distance(refs[0], q)
        val cfg = config().copy(threshold = d)
        val accepted = SignatureScoring.evaluate(refs, refs[0], 0f, q, cfg)
        assertTrue(accepted.isAccepted)
        assertEquals("ACCEPTED", accepted.statusText)
        val rejected = SignatureScoring.evaluate(refs, refs[0], 0f, q, cfg.copy(threshold = d - 1e-4f))
        assertFalse(rejected.isAccepted)
        assertEquals("REJECTED", rejected.statusText)
    }
}
