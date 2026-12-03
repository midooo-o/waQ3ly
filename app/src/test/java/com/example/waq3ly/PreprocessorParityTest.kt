package com.example.waq3ly

import com.example.waq3ly.ml.CropRect
import com.example.waq3ly.ml.PreprocessingParams
import com.example.waq3ly.ml.SignaturePreprocessor
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.io.InputStream
import javax.imageio.ImageIO
import kotlin.math.abs

/**
 * Compares the Kotlin preprocessing with the notebook's Python/OpenCV `preprocess()` on the fixtures in
 * src/test/resources/parity (regenerate with tools/make_parity_fixtures.py).
 */
class PreprocessorParityTest {

    /** The notebook's PREPROC (parity/params.json, written by tools/make_parity_fixtures.py). */
    private val pre: SignaturePreprocessor = res("params.json").use { s ->
        val o = JSONObject(s.bufferedReader().readText())
        SignaturePreprocessor(PreprocessingParams.fromJson(o), o.optInt("input_height", 128), o.optInt("input_width", 256))
    }

    /** Decodes a PNG to non-premultiplied ARGB like Bitmap.getPixels (raw samples, no colour-space conversion). */
    private fun readArgb(stream: InputStream): Triple<IntArray, Int, Int> {
        val img = ImageIO.read(stream)
        val r = img.raster
        val w = img.width; val h = img.height
        val px = IntArray(w * h)
        for (y in 0 until h) for (x in 0 until w) {
            val (rr, gg, bb, aa) = when (r.numBands) {
                1 -> r.getSample(x, y, 0).let { listOf(it, it, it, 255) }
                2 -> r.getSample(x, y, 0).let { listOf(it, it, it, r.getSample(x, y, 1)) }
                3 -> listOf(r.getSample(x, y, 0), r.getSample(x, y, 1), r.getSample(x, y, 2), 255)
                else -> listOf(r.getSample(x, y, 0), r.getSample(x, y, 1), r.getSample(x, y, 2), r.getSample(x, y, 3))
            }
            px[y * w + x] = (aa shl 24) or (rr shl 16) or (gg shl 8) or bb
        }
        return Triple(px, w, h)
    }

    private fun readGray(stream: InputStream): IntArray {
        val img = ImageIO.read(stream)
        return IntArray(img.width * img.height) { img.raster.getSample(it % img.width, it / img.width, 0) }
    }

    private fun cases(): List<String> {
        val dir = File(javaClass.classLoader!!.getResource("parity")!!.toURI())
        return dir.listFiles()!!.map { it.name }.filter { it.endsWith("_expected.png") }
            .map { it.removeSuffix("_expected.png") }.sorted()
    }

    private fun res(name: String) = javaClass.classLoader!!.getResourceAsStream("parity/$name")!!

    /** Manual crop of a case (`<name>.roi.json`: [left, top, right, bottom] fractions), null if none. */
    private fun roiOf(name: String): CropRect? =
        javaClass.classLoader!!.getResourceAsStream("parity/$name.roi.json")?.use { s ->
            val a = JSONArray(s.bufferedReader().readText())
            CropRect(a.getDouble(0), a.getDouble(1), a.getDouble(2), a.getDouble(3))
        }

    @Test
    fun kotlinCanvasMatchesPython() {
        val names = cases()
        assertTrue("no parity fixtures found", names.isNotEmpty())
        for (name in names) {
            val (argb, w, h) = res("$name.png").use { readArgb(it) }
            val expected = res("${name}_expected.png").use { readGray(it) }
            val result = pre.preprocessArgb(argb, w, h, roiOf(name))
            val actual = result.canvas
            assertEquals(expected.size, actual.size)

            var sumAbs = 0.0; var maxAbs = 0; var within2 = 0; var inkMismatch = 0
            for (i in expected.indices) {
                val d = abs(expected[i] - actual[i])
                sumAbs += d; maxAbs = maxOf(maxAbs, d)
                if (d <= 2) within2++
                if ((expected[i] > 0) != (actual[i] > 0)) inkMismatch++
            }
            val mean = sumAbs / expected.size
            val frac2 = within2.toDouble() / expected.size
            // Binary ink: OpenCV's fixed-point Gaussian vs our float one can flip one edge pixel of the ink mask, which moves
            // the crop box by 1 px and rescales the signature by ~0.2 %. That is the same signature for the model. A case
            // that fails the strict pixel check is accepted only if (1) Python's crop box (<name>.box.json) and ours differ
            // by at most 1 px on every side, (2) every ink pixel has ink within 1 px in the other canvas, and (3) the
            // amounts of ink agree within 2 %. A real off-by-one (padding, centring, a wrong box) fails (1) or (2).
            val pyBox = boxOf(name)
            val ktBox = intArrayOf(result.inkLeft, result.inkTop, result.inkWidth, result.inkHeight)
            val boxDiff = pyBox.indices.maxOf { abs(pyBox[it] - ktBox[it]) }
            val shift = inkWithin1px(expected, actual)
            val inkE = expected.count { it >= 128 }; val inkA = actual.count { it >= 128 }
            println(String.format("%-24s mean|diff| %.3f  max %3d  within±2 %.4f  ink-mask mismatch %d px  " +
                "ink within 1px %.4f  ink %d/%d  box diff %d px", name, mean, maxAbs, frac2, inkMismatch, shift, inkE, inkA, boxDiff))
            val strict = mean < 1.0 && frac2 > 0.98
            val subPixelShift = boxDiff <= 1 && shift >= 0.999 && abs(inkE - inkA) <= 0.02 * maxOf(inkE, 1)
            assertTrue("$name: mean $mean, within±2 $frac2, box diff $boxDiff px, ink within 1 px $shift, ink $inkE vs $inkA",
                strict || subPixelShift)
        }
    }

    /** The ink box (left, top, width, height) the notebook's preprocess() fitted into the canvas. */
    private fun boxOf(name: String): IntArray = res("$name.box.json").use { s ->
        val a = JSONArray(s.bufferedReader().readText())
        IntArray(4) { a.getInt(it) }
    }

    /** A dark mark far from the signature is still model input (v4 has no smart crop), but it must not enlarge the
     *  signature box that drives the suggested crop, the auto-cropped photo and the "signature too small" check. */
    @Test
    fun strayMarkDoesNotInflateTheSignatureBox() {
        val (argb, w, h) = res("synthetic_photo.png").use { readArgb(it) }
        val r = pre.preprocessArgb(argb, w, h)
        assertTrue("the far mark is part of the model input (ink box from x=${r.inkLeft})",
            r.inkLeft < 0.1 * r.workingWidth)
        assertTrue("the signature box must start at the signature (x=${r.cropLeft} of ${r.workingWidth})",
            r.cropLeft > 0.15 * r.workingWidth)
        assertTrue("the signature box is smaller than the ink box", r.cropWidth < r.inkWidth)
    }

    /** Smallest share (both directions) of ink pixels (>= 128) that have ink within 1 px in the other canvas. */
    private fun inkWithin1px(a: IntArray, b: IntArray, w: Int = pre.outWidth, h: Int = pre.outHeight): Double {
        fun share(src: IntArray, other: IntArray): Double {
            var ink = 0; var ok = 0
            for (y in 0 until h) for (x in 0 until w) {
                if (src[y * w + x] < 128) continue
                ink++
                var hit = false
                for (dy in -1..1) for (dx in -1..1) {
                    val yy = y + dy; val xx = x + dx
                    if (yy in 0 until h && xx in 0 until w && other[yy * w + xx] >= 128) hit = true
                }
                if (hit) ok++
            }
            return if (ink == 0) 1.0 else ok.toDouble() / ink
        }
        return minOf(share(a, b), share(b, a))
    }

    /** A ruled notebook page: without a crop the page itself is the "signature"; the manual crop keeps the signature. */
    @Test
    fun manualCropIsolatesTheSignatureOnRuledPaper() {
        val (argb, w, h) = res("synthetic_lined_page.png").use { readArgb(it) }
        val whole = pre.preprocessArgb(argb, w, h)
        val cropped = pre.preprocessArgb(argb, w, h, roiOf("synthetic_lined_cropped"))
        assertTrue("without crop the ink box should span the page (${whole.cropHeight}/${whole.workingHeight})",
            whole.cropHeight > 0.8 * whole.workingHeight)
        assertTrue("with crop the ink box should be the signature (${cropped.cropHeight}/${whole.workingHeight})",
            cropped.cropHeight < 0.12 * whole.workingHeight)
        assertTrue(cropped.cropLeft >= (0.33 * cropped.workingWidth).toInt())
        // a crop covering the whole image is the training pipeline
        val full = pre.preprocessArgb(argb, w, h, CropRect.FULL)
        assertTrue(full.canvas.contentEquals(whole.canvas))
    }

    @Test
    fun blankPaperHasNoInk() {
        // clean scan-like paper, and a dark grainy textured phone crop with a shadow edge (the ink-adaptive floor must
        // not turn its noise into "ink": the app must still say "No signature found")
        for (name in listOf("synthetic_blank", "synthetic_blank_noisy_photo")) {
            val (argb, w, h) = res("$name.png").use { readArgb(it) }
            val r = pre.preprocessArgb(argb, w, h)
            assertFalse("$name has ink (${r.inkPixels} px)", r.hasInk)
        }
        val (argb, w, h) = res("synthetic_blank.png").use { readArgb(it) }
        assertTrue("clean blank paper: canvas not empty", pre.preprocessArgb(argb, w, h).canvas.all { it == 0 })
    }
}
