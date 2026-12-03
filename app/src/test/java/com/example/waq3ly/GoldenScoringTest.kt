package com.example.waq3ly

import com.example.waq3ly.ml.ModelConfig
import com.example.waq3ly.ml.SignatureScoring
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

/**
 * Given the TFLite embeddings the notebook exported (golden/), the Kotlin decision must reproduce the notebook's
 * expected.json exactly. Installed by tools/install_model.py; skipped until then.
 */
class GoldenScoringTest {

    private fun resource(name: String) = javaClass.classLoader!!.getResourceAsStream("golden/$name")

    @Test
    fun decisionsMatchTheNotebook() {
        val embStream = resource("embeddings.json")
        assumeTrue("golden vectors not installed (run tools/install_model.py)", embStream != null)
        val emb = JSONObject(embStream!!.bufferedReader().readText()).getJSONObject("embeddings")
        val expected = JSONObject(resource("expected.json")!!.bufferedReader().readText())
        val config = ModelConfig.fromJson(File("src/main/assets/config.json").readText())
        assertEquals("app config.json and golden vectors come from different exports",
            expected.getDouble("threshold").toFloat(), config.threshold, 1e-4f)

        fun vec(n: String) = emb.getJSONArray(n).let { a -> FloatArray(a.length()) { a.getDouble(it).toFloat() } }
        val refs = listOf(vec("ref1"), vec("ref2"), vec("ref3"))
        val centroid = SignatureScoring.centroid(refs)
        val spread = SignatureScoring.spread(refs)
        assertEquals(expected.getDouble("spread").toFloat(), spread, 1e-4f)

        val queries = expected.getJSONObject("queries")
        for (q in queries.keys()) {
            val e = queries.getJSONObject(q)
            val r = SignatureScoring.evaluate(refs, centroid, spread, vec(q), config)
            assertEquals("$q d_centroid", e.getDouble("d_centroid").toFloat(), r.centroidDistance, 1e-4f)
            assertEquals("$q score", e.getDouble("score").toFloat(), r.score, 1e-4f)
            assertEquals("$q similarity", e.getDouble("similarity").toFloat(), r.similarityPercentage, 0.05f)
            assertEquals("$q decision", e.getBoolean("accepted"), r.isAccepted)
            val each = e.getJSONArray("d_each")
            for (i in 0 until 3) assertEquals(each.getDouble(i).toFloat(), r.referenceDistances[i], 1e-4f)
        }
    }

    /** The reference check flags a "genuine" slot that holds someone else's signature or a forgery. */
    @Test
    fun referenceCheckFlagsTheOddOneOut() {
        val embStream = resource("embeddings.json")
        assumeTrue("golden vectors not installed (run tools/install_model.py)", embStream != null)
        val emb = JSONObject(embStream!!.bufferedReader().readText()).getJSONObject("embeddings")
        val config = ModelConfig.fromJson(File("src/main/assets/config.json").readText())
        fun vec(n: String) = emb.getJSONArray(n).let { a -> FloatArray(a.length()) { a.getDouble(it).toFloat() } }

        val genuine = SignatureScoring.checkReferences(listOf(vec("ref1"), vec("ref2"), vec("ref3")), config)
        println("genuine references: scores ${genuine.scores} (threshold ${config.threshold})")
        assertTrue("three genuine signatures of one writer must agree: ${genuine.scores}", genuine.consistent)

        for (odd in listOf("query_other_writer", "query_forged")) {
            val c = SignatureScoring.checkReferences(listOf(vec("ref1"), vec("ref2"), vec(odd)), config)
            println("$odd in slot 3: scores ${c.scores}")
            assertEquals("$odd in slot 3 must be the one flagged", listOf(3), c.mismatched)
        }
    }
}
