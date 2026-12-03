package com.example.waq3ly

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.util.Log
import com.example.waq3ly.ui.viewmodel.MAX_UPSCALE
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.example.waq3ly.ml.BitmapUtils
import com.example.waq3ly.ml.SignatureVerifier
import kotlinx.coroutines.runBlocking
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import kotlin.math.abs

/**
 * On-device check of the whole pipeline against the notebook export (installed by tools/install_model.py):
 *  1. TFLite on the Python canvases reproduces the Python embeddings.
 *  2. Raw golden image (test assets) -> Kotlin preprocessing -> TFLite -> decision matches expected.json.
 */
@RunWith(AndroidJUnit4::class)
class GoldenOnDeviceTest {

    private val testAssets = InstrumentationRegistry.getInstrumentation().context.assets
    private val appContext = InstrumentationRegistry.getInstrumentation().targetContext
    private val names = listOf("ref1", "ref2", "ref3", "query_genuine", "query_forged", "query_other_writer")

    private fun hasGolden() = runCatching { testAssets.open("golden/expected.json").close() }.isSuccess

    @Test
    fun tfliteMatchesPythonEmbeddings(): Unit = runBlocking {
        assumeTrue(hasGolden())
        val emb = JSONObject(testAssets.open("golden/embeddings.json").bufferedReader().readText()).getJSONObject("embeddings")
        SignatureVerifier(appContext).use { v ->
            for (n in names) {
                val bmp = testAssets.open("golden/${n}_canvas.png").use { BitmapFactory.decodeStream(it) }
                val canvas = BitmapUtils.argbPixels(bmp).map { it and 0xFF }.toIntArray()
                val e = v.embed(canvas)
                val ref = emb.getJSONArray(n)
                var maxDiff = 0f
                for (i in e.indices) maxDiff = maxOf(maxDiff, abs(e[i] - ref.getDouble(i).toFloat()))
                assertTrue("$n: max embedding diff $maxDiff", maxDiff < 1e-3f)
            }
        }
    }

    @Test
    fun rawSamplesGiveTheNotebookDecisions(): Unit = runBlocking {
        assumeTrue(hasGolden())
        val expected = JSONObject(testAssets.open("golden/expected.json").bufferedReader().readText()).getJSONObject("queries")
        SignatureVerifier(appContext).use { v ->
            fun canvasOf(file: String): IntArray {
                val bmp = BitmapUtils.decodeSampled({ testAssets.open("golden/$file") })!!
                return v.preprocessor.preprocessArgb(BitmapUtils.argbPixels(bmp), bmp.width, bmp.height).canvas
            }
            val enrollment = v.enroll(listOf(canvasOf("ref1.png"), canvasOf("ref2.png"), canvasOf("ref3.png")))
            for (q in listOf("query_genuine", "query_forged", "query_other_writer")) {
                val r = v.verify(enrollment, canvasOf("$q.png"))
                val e = expected.getJSONObject(q)
                assertEquals("$q decision", e.getBoolean("accepted"), r.isAccepted)
                assertEquals("$q score", e.getDouble("score").toFloat(), r.score, 0.02f)
            }
        }
    }

    /**
     * Camera path: 12 MP JPEGs stored rotated with EXIF orientation 6, blue ink (dark and everyday ballpoint) on grey
     * shadowed paper (tools/make_camera_fixtures.py). Along the app's flow (subsampled EXIF-rotated decoding, suggested
     * signature box, crop-first, Kotlin preprocessing) the decisions must match what Python computes the same way, and a
     * too-small signature must be refused.
     */
    @Test
    fun cameraPhotosGiveTheSameDecisions(): Unit = runBlocking {
        assumeTrue(hasGolden() && runCatching { testAssets.open("golden/camera_expected.json").close() }.isSuccess)
        val cases = JSONObject(testAssets.open("golden/camera_expected.json").bufferedReader().readText()).getJSONObject("cases")
        SignatureVerifier(appContext).use { v ->
            fun decode(file: String): Bitmap {
                val bmp = BitmapUtils.decodeSampled({ testAssets.open("golden/$file") })!!
                if (file.endsWith(".jpg")) {
                    assertTrue("$file: EXIF rotation not applied (${bmp.width}x${bmp.height})", bmp.width > bmp.height)
                    assertTrue("$file: photo not subsampled (${bmp.width}px)", bmp.width in 1600..2400)
                }
                return bmp
            }
            fun preprocess(bmp: Bitmap) = v.preprocessor.preprocessArgb(BitmapUtils.argbPixels(bmp), bmp.width, bmp.height)

            val enrollment = v.enroll(listOf("ref1.png", "ref2.png", "ref3.png").map { preprocess(decode(it)).canvas })
            for (name in listOf("camera_genuine", "camera_forged", "camera_genuine_ballpoint", "camera_forged_ballpoint")) {
                val e = cases.getJSONObject(name)
                val full = decode("$name.jpg")
                // crop screen: the suggested box (whole photo, 800 px working size) must match Python's
                val box = BitmapUtils.signatureRect(preprocess(full))
                val pyBox = e.getJSONArray("crop_rect")
                val boxDiff = listOf(box.left, box.top, box.right, box.bottom).withIndex()
                    .maxOf { (i, x) -> abs(x - pyBox.getDouble(i)) }
                Log.i("GoldenOnDeviceTest", "$name suggested box $box (python $pyBox)")
                assertTrue("$name suggested box $box vs python $pyBox", boxDiff < 0.02)
                // confirming it: crop-first, then the model input is the crop's preprocessing (ViewModel.process)
                val src = BitmapUtils.crop(full, box)
                val p = preprocess(src)
                assertTrue("$name upscale ${p.upscale}", p.upscale <= MAX_UPSCALE)
                if (e.getDouble("signature_fraction_of_width") >= 0.5) {
                    // display auto-crop: the signature fills ~60 % of the photo width -> ~70-80 % of the photo, not all
                    val crop = BitmapUtils.cropToSignature(src, p)
                    val wFrac = crop.width.toFloat() / full.width
                    val hFrac = crop.height.toFloat() / full.height
                    Log.i("GoldenOnDeviceTest", "$name auto-crop ${crop.width}x${crop.height} of ${full.width}x${full.height}")
                    assertTrue("$name crop width fraction $wFrac", wFrac in 0.6f..0.9f)
                    assertTrue("$name crop height fraction $hFrac", hFrac < 0.6f)
                }
                val r = v.verify(enrollment, p.canvas)
                Log.i("GoldenOnDeviceTest", "$name: app score ${r.score} vs python ${e.getDouble("score")}, upscale ${p.upscale}")
                assertEquals("$name decision", e.getBoolean("accepted"), r.isAccepted)
                assertEquals("$name score", e.getDouble("score").toFloat(), r.score, 0.05f)
            }
            val smallPhoto = decode("camera_genuine_small.jpg")
            val small = preprocess(BitmapUtils.crop(smallPhoto, BitmapUtils.signatureRect(preprocess(smallPhoto))))
            Log.i("GoldenOnDeviceTest", "camera_genuine_small: upscale ${small.upscale}")
            assertTrue("a signature filling ~6% of the photo width must be refused (upscale ${small.upscale})",
                small.upscale > MAX_UPSCALE)
        }
    }
}
