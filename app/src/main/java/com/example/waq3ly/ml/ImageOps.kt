package com.example.waq3ly.ml

import kotlin.math.ceil
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min

/**
 * Pure-Kotlin re-implementations of the OpenCV operations used by the notebook's `preprocess()`.
 * Images are row-major IntArray with values 0..255. No Android dependencies, so they run in JVM unit tests.
 */
object ImageOps {

    /** cv2.cvtColor(BGR2GRAY) fixed-point weights for 8-bit images (yuv_shift = 14). */
    fun grayOf(r: Int, g: Int, b: Int): Int = (r * 4899 + g * 9617 + b * 1868 + (1 shl 13)) shr 14

    /**
     * ARGB (non-premultiplied, as returned by Bitmap.getPixels) -> uint8 gray.
     * Transparent pixels are composited on white exactly like the notebook's `to_gray`.
     */
    fun argbToGray(argb: IntArray): IntArray = IntArray(argb.size) { i ->
        val p = argb[i]
        onWhite(grayOf((p shr 16) and 0xFF, (p shr 8) and 0xFF, p and 0xFF), (p ushr 24) and 0xFF)
    }

    /**
     * ARGB -> uint8 darkest colour channel, min(R, G, B), composited on white like [argbToGray]. Coloured ink (blue
     * ballpoint) keeps its contrast against the paper; on gray pixels it equals the luminance exactly.
     */
    fun argbToDarkest(argb: IntArray): IntArray = IntArray(argb.size) { i ->
        val p = argb[i]
        onWhite(min(min((p shr 16) and 0xFF, (p shr 8) and 0xFF), p and 0xFF), (p ushr 24) and 0xFF)
    }

    /** A value with alpha [a] over white paper, as the notebook's `to_gray` does (float32, +0.5, truncated). */
    private fun onWhite(v: Int, a: Int): Int = if (a == 255) v else {
        val af = a / 255f
        (v * af + 255f * (1f - af) + 0.5f).toInt().coerceIn(0, 255)
    }

    private fun round8u(v: Double): Int = Math.rint(v).toInt().coerceIn(0, 255)

    // ------------------------------------------------------------------ resize

    private class AreaTab(val di: IntArray, val si: IntArray, val alpha: FloatArray)

    /** OpenCV computeResizeAreaTab. */
    private fun areaTab(ssize: Int, dsize: Int, scale: Double): AreaTab {
        val di = ArrayList<Int>(); val si = ArrayList<Int>(); val al = ArrayList<Float>()
        for (dx in 0 until dsize) {
            val fsx1 = dx * scale
            val fsx2 = fsx1 + scale
            val cellWidth = min(scale, ssize - fsx1)
            var sx1 = ceil(fsx1).toInt()
            var sx2 = floor(fsx2).toInt()
            sx2 = min(sx2, ssize - 1)
            sx1 = min(sx1, sx2)
            if (sx1 - fsx1 > 1e-3) { di += dx; si += sx1 - 1; al += ((sx1 - fsx1) / cellWidth).toFloat() }
            for (sx in sx1 until sx2) { di += dx; si += sx; al += (1.0 / cellWidth).toFloat() }
            if (fsx2 - sx2 > 1e-3) {
                di += dx; si += sx2; al += (min(min(fsx2 - sx2, 1.0), cellWidth) / cellWidth).toFloat()
            }
        }
        return AreaTab(di.toIntArray(), si.toIntArray(), al.toFloatArray())
    }

    /** cv2.resize(..., INTER_AREA) for downscaling (both scale factors >= 1). */
    fun resizeArea(src: IntArray, sw: Int, sh: Int, dw: Int, dh: Int): IntArray {
        if (sw == dw && sh == dh) return src.copyOf()
        val scaleX = 1.0 / (dw.toDouble() / sw)
        val scaleY = 1.0 / (dh.toDouble() / sh)
        if (scaleX < 1.0 || scaleY < 1.0) return resizeLinear(src, sw, sh, dw, dh)
        val xt = areaTab(sw, dw, scaleX)
        val yt = areaTab(sh, dh, scaleY)
        val dst = IntArray(dw * dh)
        val rowBuf = FloatArray(dw)
        val sum = FloatArray(dw)
        var prevDy = yt.di[0]
        for (j in yt.di.indices) {
            val dy = yt.di[j]
            if (dy != prevDy) {
                for (x in 0 until dw) { dst[prevDy * dw + x] = round8u(sum[x].toDouble()); sum[x] = 0f }
                prevDy = dy
            }
            rowBuf.fill(0f)
            val rowOff = yt.si[j] * sw
            for (k in xt.di.indices) rowBuf[xt.di[k]] += src[rowOff + xt.si[k]] * xt.alpha[k]
            val beta = yt.alpha[j]
            for (x in 0 until dw) sum[x] += beta * rowBuf[x]
        }
        for (x in 0 until dw) dst[prevDy * dw + x] = round8u(sum[x].toDouble())
        return dst
    }

    /** cv2.resize(..., INTER_LINEAR) with OpenCV's half-pixel convention (float approximation of its fixed point). */
    fun resizeLinear(src: IntArray, sw: Int, sh: Int, dw: Int, dh: Int): IntArray {
        if (sw == dw && sh == dh) return src.copyOf()
        val scaleX = sw.toDouble() / dw
        val scaleY = sh.toDouble() / dh
        val x0 = IntArray(dw); val fxArr = FloatArray(dw)
        for (dx in 0 until dw) {
            var fx = (dx + 0.5) * scaleX - 0.5
            var sx = floor(fx).toInt()
            fx -= sx
            if (sx < 0) { fx = 0.0; sx = 0 }
            if (sx >= sw - 1) { fx = 0.0; sx = sw - 1 }
            x0[dx] = sx; fxArr[dx] = fx.toFloat()
        }
        val dst = IntArray(dw * dh)
        for (dy in 0 until dh) {
            var fy = (dy + 0.5) * scaleY - 0.5
            var sy = floor(fy).toInt()
            fy -= sy
            if (sy < 0) { fy = 0.0; sy = 0 }
            if (sy >= sh - 1) { fy = 0.0; sy = sh - 1 }
            val sy2 = min(sy + 1, sh - 1)
            val wy = fy.toFloat()
            for (dx in 0 until dw) {
                val sx = x0[dx]; val sx2 = min(sx + 1, sw - 1); val wx = fxArr[dx]
                val top = src[sy * sw + sx] * (1f - wx) + src[sy * sw + sx2] * wx
                val bot = src[sy2 * sw + sx] * (1f - wx) + src[sy2 * sw + sx2] * wx
                dst[dy * dw + dx] = round8u((top * (1f - wy) + bot * wy).toDouble())
            }
        }
        return dst
    }

    // ------------------------------------------------------------------ blur / divide

    private fun reflect101(i: Int, n: Int): Int {
        if (n == 1) return 0
        var p = i
        while (p < 0 || p >= n) p = if (p < 0) -p else 2 * n - 2 - p
        return p
    }

    /** cv2.GaussianBlur(img, (k, k), 0) on uint8 with BORDER_REFLECT_101; result rounded to uint8. */
    fun gaussianBlur(src: IntArray, w: Int, h: Int, ksize: Int): IntArray {
        val r = ksize / 2
        val sigma = 0.3 * ((ksize - 1) * 0.5 - 1) + 0.8
        val kernel = DoubleArray(ksize) { i -> val x = (i - r).toDouble(); exp(-x * x / (2 * sigma * sigma)) }
        val ks = kernel.sum()
        val kf = FloatArray(ksize) { (kernel[it] / ks).toFloat() }

        // horizontal pass with a padded row so the inner loop has no branches
        val tmp = FloatArray(w * h)
        val padded = IntArray(w + 2 * r)
        for (y in 0 until h) {
            val off = y * w
            for (i in padded.indices) padded[i] = src[off + reflect101(i - r, w)]
            for (x in 0 until w) {
                var s = 0f
                for (k in 0 until ksize) s += padded[x + k] * kf[k]
                tmp[off + x] = s
            }
        }
        // vertical pass
        val rowIdx = IntArray(h + 2 * r) { reflect101(it - r, h) }
        val dst = IntArray(w * h)
        val acc = FloatArray(w)
        for (y in 0 until h) {
            acc.fill(0f)
            for (k in 0 until ksize) {
                val off = rowIdx[y + k] * w
                val c = kf[k]
                for (x in 0 until w) acc[x] += tmp[off + x] * c
            }
            for (x in 0 until w) dst[y * w + x] = round8u(acc[x].toDouble())
        }
        return dst
    }

    /** cv2.divide(img, bg, scale=255) on uint8 (0 where bg == 0). */
    fun divideScaled(img: IntArray, bg: IntArray, scale: Float = 255f): IntArray = IntArray(img.size) { i ->
        val b = bg[i]
        if (b == 0) 0 else round8u((img[i] * scale / b).toDouble())
    }

    /** cv2.medianBlur(img, 3) on uint8: median of the 3x3 neighbourhood, BORDER_REPLICATE (as OpenCV uses). */
    fun medianBlur3(src: IntArray, w: Int, h: Int): IntArray {
        val dst = IntArray(w * h)
        val win = IntArray(9)
        for (y in 0 until h) {
            val ys = intArrayOf(max(y - 1, 0) * w, y * w, min(y + 1, h - 1) * w)
            for (x in 0 until w) {
                val xl = max(x - 1, 0); val xr = min(x + 1, w - 1)
                var n = 0
                for (r in ys) { win[n++] = src[r + xl]; win[n++] = src[r + x]; win[n++] = src[r + xr] }
                // insertion sort of 9 values, then the middle one
                for (i in 1 until 9) {
                    val v = win[i]; var j = i - 1
                    while (j >= 0 && win[j] > v) { win[j + 1] = win[j]; j-- }
                    win[j + 1] = v
                }
                dst[y * w + x] = win[4]
            }
        }
        return dst
    }

    // ------------------------------------------------------------------ threshold

    /** OpenCV getThreshVal_Otsu_8u (returns the threshold level). */
    fun otsuThreshold(img: IntArray): Int {
        val hist = IntArray(256)
        for (v in img) hist[v]++
        val scale = 1.0 / img.size
        var mu = 0.0
        for (i in 0 until 256) mu += i * hist[i].toDouble()
        mu *= scale
        var mu1 = 0.0; var q1 = 0.0; var maxSigma = 0.0; var maxVal = 0
        val eps = 1.1920929e-7 // FLT_EPSILON
        for (i in 0 until 256) {
            val pI = hist[i] * scale
            mu1 *= q1
            q1 += pI
            val q2 = 1.0 - q1
            if (min(q1, q2) < eps || max(q1, q2) > 1.0 - eps) continue
            mu1 = (mu1 + i * pI) / q1
            val mu2 = (mu - q1 * mu1) / q2
            val sigma = q1 * q2 * (mu1 - mu2) * (mu1 - mu2)
            if (sigma > maxSigma) { maxSigma = sigma; maxVal = i }
        }
        return maxVal
    }

    // ------------------------------------------------------------------ morphology / components

    /** 8-connected components. Returns (label per pixel: 0 = background, areas indexed by label). */
    class Components(val labels: IntArray, val areas: IntArray) {
        val count: Int get() = areas.size - 1
    }

    fun connectedComponents(mask: BooleanArray, w: Int, h: Int): Components {
        val labels = IntArray(w * h)
        var parent = IntArray(64)
        var next = 1
        fun find(a: Int): Int {
            var r = a
            while (parent[r] != r) r = parent[r]
            var c = a
            while (parent[c] != r) { val n = parent[c]; parent[c] = r; c = n }
            return r
        }
        fun union(a: Int, b: Int): Int {
            val ra = find(a); val rb = find(b)
            if (ra == rb) return ra
            return if (ra < rb) { parent[rb] = ra; ra } else { parent[ra] = rb; rb }
        }
        for (y in 0 until h) {
            val off = y * w
            for (x in 0 until w) {
                val i = off + x
                if (!mask[i]) continue
                var l = 0
                if (y > 0) {
                    if (x > 0 && mask[i - w - 1]) l = labels[i - w - 1]
                    if (mask[i - w]) l = if (l == 0) labels[i - w] else union(l, labels[i - w])
                    if (x < w - 1 && mask[i - w + 1]) l = if (l == 0) labels[i - w + 1] else union(l, labels[i - w + 1])
                }
                if (x > 0 && mask[i - 1]) l = if (l == 0) labels[i - 1] else union(l, labels[i - 1])
                if (l == 0) {
                    if (next >= parent.size) parent = parent.copyOf(parent.size * 2)
                    parent[next] = next
                    l = next++
                }
                labels[i] = l
            }
        }
        // compact roots to 1..n and count areas
        val remap = IntArray(next)
        var n = 0
        for (l in 1 until next) { val r = find(l); if (remap[r] == 0) remap[r] = ++n }
        val areas = IntArray(n + 1)
        for (i in labels.indices) {
            val l = labels[i]
            if (l != 0) { val c = remap[find(l)]; labels[i] = c; areas[c]++ }
        }
        return Components(labels, areas)
    }

    /** cv2.dilate with an all-ones kh x kw rectangle, centred anchor, pixels outside the image ignored. */
    fun dilateRect(mask: BooleanArray, w: Int, h: Int, kh: Int, kw: Int): BooleanArray {
        val ax = kw / 2; val ay = kh / 2
        val horiz = BooleanArray(w * h)
        val prefix = IntArray(w + 1)
        for (y in 0 until h) {
            val off = y * w
            for (x in 0 until w) prefix[x + 1] = prefix[x] + if (mask[off + x]) 1 else 0
            for (x in 0 until w) {
                val lo = max(0, x - ax); val hi = min(w - 1, x - ax + kw - 1)
                horiz[off + x] = prefix[hi + 1] - prefix[lo] > 0
            }
        }
        val out = BooleanArray(w * h)
        val colPrefix = IntArray(h + 1)
        for (x in 0 until w) {
            for (y in 0 until h) colPrefix[y + 1] = colPrefix[y] + if (horiz[y * w + x]) 1 else 0
            for (y in 0 until h) {
                val lo = max(0, y - ay); val hi = min(h - 1, y - ay + kh - 1)
                out[y * w + x] = colPrefix[hi + 1] - colPrefix[lo] > 0
            }
        }
        return out
    }
}
