package com.example.waq3ly.ml

import android.content.Context
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel

/**
 * On-device embedding + decision. The TFLite interpreter is not thread-safe, so every call goes through [lock].
 */
class SignatureVerifier(context: Context, val config: ModelConfig = ModelConfig.load(context)) : AutoCloseable {

    /** Embeddings of the 3 references plus what the decision needs, computed once per reference set. */
    class Enrollment(val embeddings: List<FloatArray>, val centroid: FloatArray, val spread: Float)

    val preprocessor = SignaturePreprocessor(config.preprocessing, config.inputHeight, config.inputWidth)

    private val lock = Mutex()
    private val closeLock = Any()
    @Volatile private var interpreter: Interpreter? = Interpreter(
        loadModel(context, config.modelFilename),
        Interpreter.Options().apply { setNumThreads(4) }
    )
    private val input: ByteBuffer = ByteBuffer
        .allocateDirect(config.inputHeight * config.inputWidth * 4)
        .order(ByteOrder.nativeOrder())

    private fun loadModel(context: Context, filename: String): ByteBuffer {
        val fd = context.assets.openFd(filename)
        FileInputStream(fd.fileDescriptor).use { stream ->
            return stream.channel.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength)
        }
    }

    /** Canvas (0..255, ink bright) -> L2-normalized embedding. */
    suspend fun embed(canvas: IntArray): FloatArray = lock.withLock {
        withContext(Dispatchers.Default) {
            require(canvas.size == config.inputHeight * config.inputWidth) { "unexpected canvas size" }
            input.rewind()
            for (v in canvas) input.putFloat(v.toFloat())
            input.rewind()
            val out = Array(1) { FloatArray(config.embeddingDim) }
            // close() can be called from the main thread (ViewModel.onCleared) while this runs: it takes the same
            // monitor, so the interpreter is never closed in the middle of run().
            synchronized(closeLock) {
                val itp = interpreter ?: throw IllegalStateException("Verifier has been closed")
                itp.run(input, out)
            }
            SignatureScoring.l2Normalize(out[0])
        }
    }

    suspend fun enroll(referenceCanvases: List<IntArray>): Enrollment {
        require(referenceCanvases.size == 3) { "exactly 3 references are required" }
        val embeddings = referenceCanvases.map { embed(it) }
        return Enrollment(embeddings, SignatureScoring.centroid(embeddings), SignatureScoring.spread(embeddings))
    }

    suspend fun verify(enrollment: Enrollment, queryCanvas: IntArray): VerificationResult {
        val q = embed(queryCanvas)
        return SignatureScoring.evaluate(enrollment.embeddings, enrollment.centroid, enrollment.spread, q, config)
    }

    /** Waits for an inference in progress (at most one model run) before closing. */
    override fun close() = synchronized(closeLock) {
        interpreter?.close()
        interpreter = null
    }
}
