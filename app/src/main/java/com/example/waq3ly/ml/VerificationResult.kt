package com.example.waq3ly.ml

import kotlin.math.exp
import kotlin.math.sqrt

/**
 * Bank-style decision: exactly two outcomes, ACCEPTED if score <= threshold, otherwise REJECTED.
 *
 * @param score d_centroid - lambda * referenceSpread (what is compared with the threshold)
 * @param similarityPercentage 100 / (1 + exp(k * (score - threshold))): 50 % exactly at the threshold
 * @param referenceDistances distance of the query to Reference 1..3
 * @param closestReferenceIndex 1-based index of the closest reference
 * @param targetFar bank policy of the model (max share of skilled forgeries accepted), null for older configs
 */
data class VerificationResult(
    val isAccepted: Boolean,
    val score: Float,
    val centroidDistance: Float,
    val referenceSpread: Float,
    val scoreLambda: Float,
    val threshold: Float,
    val similarityPercentage: Float,
    val referenceDistances: List<Float>,
    val closestReferenceIndex: Int,
    val modelVersion: String,
    val targetFar: Float? = null,
    /** Tested reliability of the model (held-out writers), null for older configs. */
    val testForgeriesAccepted: Float? = null,
    val testGenuineRejected: Float? = null,
    val testWriters: Int? = null
) {
    val statusText: String get() = if (isAccepted) "ACCEPTED" else "REJECTED"
}

/**
 * Result of [SignatureScoring.checkReferences].
 * @param scores per reference (in slot order): its score against the other references
 */
data class ReferenceCheck(val scores: List<Float>, val threshold: Float) {
    /** 1-based numbers of the references that the others would reject. */
    val mismatched: List<Int> get() = scores.indices.filter { scores[it] > threshold }.map { it + 1 }
    val consistent: Boolean get() = mismatched.isEmpty()
}

/** The decision math, identical to the notebook. Pure Kotlin so it is unit-tested against the golden vectors. */
object SignatureScoring {
    fun l2Normalize(v: FloatArray): FloatArray {
        var s = 0.0
        for (x in v) s += x.toDouble() * x
        val norm = maxOf(sqrt(s), 1e-12)
        return FloatArray(v.size) { (v[it] / norm).toFloat() }
    }

    fun distance(a: FloatArray, b: FloatArray): Float {
        var s = 0.0
        for (i in a.indices) { val d = (a[i] - b[i]).toDouble(); s += d * d }
        return sqrt(s).toFloat()
    }

    /** L2-normalized mean of the reference embeddings. */
    fun centroid(refs: List<FloatArray>): FloatArray {
        val dim = refs[0].size
        val mean = FloatArray(dim) { i -> refs.sumOf { it[i].toDouble() }.toFloat() / refs.size }
        return l2Normalize(mean)
    }

    /** Mean pairwise distance between the reference embeddings. */
    fun spread(refs: List<FloatArray>): Float {
        var total = 0.0; var count = 0
        for (a in refs.indices) for (b in a + 1 until refs.size) { total += distance(refs[a], refs[b]); count++ }
        return if (count == 0) 0f else (total / count).toFloat()
    }

    fun similarity(score: Float, threshold: Float, k: Float): Float =
        (100.0 / (1.0 + exp(k.toDouble() * (score - threshold)))).toFloat()

    /**
     * Do the genuine references agree with each other? Each reference is checked like a questioned signature against
     * the other two: score = ||e_i - centroid(others)|| - lambda * distance(others). A reference whose score is above the
     * threshold would have been REJECTED by the other two (wrong photo, another person, or an unusual signature).
     */
    fun checkReferences(refs: List<FloatArray>, config: ModelConfig): ReferenceCheck {
        require(refs.size >= 3) { "need at least 3 references" }
        val scores = refs.indices.map { i ->
            val others = refs.filterIndexed { j, _ -> j != i }
            distance(centroid(others), refs[i]) - config.scoreLambda * spread(others)
        }
        return ReferenceCheck(scores, config.threshold)
    }

    fun evaluate(
        refs: List<FloatArray>, centroid: FloatArray, spread: Float, query: FloatArray, config: ModelConfig
    ): VerificationResult {
        val d = distance(centroid, query)
        val score = d - config.scoreLambda * spread
        val sim = similarity(score, config.threshold, config.similarityK)
        val refDists = refs.map { distance(it, query) }
        return VerificationResult(
            isAccepted = score <= config.threshold,
            score = score,
            centroidDistance = d,
            referenceSpread = spread,
            scoreLambda = config.scoreLambda,
            threshold = config.threshold,
            similarityPercentage = sim,
            referenceDistances = refDists,
            closestReferenceIndex = refDists.indices.minBy { refDists[it] } + 1,
            modelVersion = config.modelVersion,
            targetFar = config.targetFar,
            testForgeriesAccepted = config.testForgeriesAccepted,
            testGenuineRejected = config.testGenuineRejected,
            testWriters = config.testWriters
        )
    }
}
