package com.example.waq3ly.ml

import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min

/** Rectangle as fractions (0..1) of the image: the user's manual crop. */
data class CropRect(val left: Double, val top: Double, val right: Double, val bottom: Double) {
    val width: Double get() = right - left
    val height: Double get() = bottom - top

    companion object {
        val FULL = CropRect(0.0, 0.0, 1.0, 1.0)
    }
}

/**
 * Port of the notebook's `preprocess()` (v2/v2.1). Every step mirrors the Python/OpenCV code,
 * including integer truncation of resized sizes and INTER_AREA downscaling, so the model sees the
 * same canvas on the phone as during training. Pure Kotlin: no Android types.
 */
class SignaturePreprocessor(
    private val params: PreprocessingParams = PreprocessingParams(),
    val outHeight: Int = 128,
    val outWidth: Int = 256
) {
    /**
     * All boxes are in the working-resolution image (after the 800 px cap).
     *
     * @param canvas outHeight x outWidth values in 0..255 (ink bright, paper 0), ready for the model
     * @param inkPixels number of pixels kept as ink (0 = no signature found)
     * @param minInkPixels fewer ink pixels than this (one minimal stroke blob) is noise, not a signature: when every
     *   blob is a speck the notebook keeps the raw mask, so a few grain pixels of a blank photo would otherwise become
     *   a "signature" scaled up to fill the canvas
     * @param cropLeft / cropTop / cropWidth / cropHeight the **signature** box: the main cluster of strokes (blobs far
     *   from it, e.g. a stain or a page edge, are left out). Used for the suggested crop, the auto-cropped photo and
     *   the "signature too small" check. With smart crop (v2/v3) it equals the ink box.
     * @param inkLeft / inkTop / inkWidth / inkHeight the box of all ink that was fitted into the canvas (model input)
     */
    class Result(
        val canvas: IntArray, val inkPixels: Int, val workingWidth: Int, val workingHeight: Int,
        val cropWidth: Int, val cropHeight: Int, private val innerWidth: Int, private val innerHeight: Int,
        val cropLeft: Int = 0, val cropTop: Int = 0,
        val inkLeft: Int = cropLeft, val inkTop: Int = cropTop, val inkWidth: Int = cropWidth, val inkHeight: Int = cropHeight,
        private val minInkPixels: Int = 1
    ) {
        val hasInk: Boolean get() = inkPixels > 0 && inkPixels >= minInkPixels
        val inkFraction: Float get() = inkPixels.toFloat() / (workingWidth * workingHeight)

        /**
         * Factor the signature would be enlarged by to fill the canvas. Every training image was shrunk (< 1); a value
         * above 1 means the signature occupies only a small part of the photo, so its strokes are low-resolution.
         * Measured on the signature box, so a stray mark far away cannot hide a too-small signature.
         */
        val upscale: Double get() = minOf(innerHeight.toDouble() / cropHeight, innerWidth.toDouble() / cropWidth)
    }

    private class Box(val left: Int, val top: Int, val width: Int, val height: Int, val pixels: Int)

    private fun boxOf(mask: BooleanArray, w: Int, h: Int): Box {
        var minX = w; var maxX = -1; var minY = h; var maxY = -1; var count = 0
        for (y in 0 until h) for (x in 0 until w) {
            if (mask[y * w + x]) {
                count++
                if (x < minX) minX = x
                if (x > maxX) maxX = x
                if (y < minY) minY = y
                if (y > maxY) maxY = y
            }
        }
        return if (count == 0) Box(0, 0, w, h, 0) else Box(minX, minY, maxX - minX + 1, maxY - minY + 1, count)
    }

    /** Ink of the main signature: blobs far from the largest cluster of strokes are dropped (dilation + size ratio). */
    private fun mainCluster(clean: BooleanArray, w: Int, h: Int): BooleanArray {
        val mcc = ImageOps.connectedComponents(ImageOps.dilateRect(clean, w, h, params.cropKernelH, params.cropKernelW), w, h)
        if (mcc.count == 0) return clean
        var maxArea = 0
        for (l in 1..mcc.count) maxArea = max(maxArea, mcc.areas[l])
        val minKeep = params.cropKeepRatio * maxArea
        return BooleanArray(clean.size) { val l = mcc.labels[it]; clean[it] && l != 0 && mcc.areas[l] >= minKeep }
    }

    /**
     * @param argb non-premultiplied ARGB pixels (Bitmap.getPixels).
     * @param roi manual crop: only ink inside it is kept (null = whole image, the training pipeline).
     */
    fun preprocessArgb(argb: IntArray, width: Int, height: Int, roi: CropRect? = null): Result =
        preprocessGray(if (params.darkestChannel) ImageOps.argbToDarkest(argb) else ImageOps.argbToGray(argb), width, height, roi)

    /**
     * The Otsu floor: fixed ([PreprocessingParams.otsuFloor]) unless [PreprocessingParams.inkFloorRef] > 0, then lowered
     * in proportion to the ink's contrast so faint (e.g. blue ballpoint) strokes are not cut into dashes. Integer rank,
     * no interpolation, so it matches tools/app_pipeline.py exactly.
     */
    private fun otsuFloor(inv: IntArray, otsu: Int): Double {
        val p = params
        if (p.inkFloorRef <= 0.0) return p.otsuFloor
        val lo = max(otsu, p.inkFloorCandidate).coerceIn(0, 256)
        val hist = IntArray(256)
        for (v in inv) hist[v]++
        var count = 0
        for (v in lo until 256) count += hist[v]
        if (count < p.inkFloorMinPixels) return p.otsuFloor
        val k = ((count - 1).toLong() * p.inkFloorPercentile / 100).toInt()   // rank of the ink level among candidates
        var seen = 0
        var level = 255
        for (v in lo until 256) {
            seen += hist[v]
            if (seen > k) { level = v; break }
        }
        if (level < p.inkFloorMinLevel) return p.otsuFloor   // noise (grain, paper texture), not faint ink
        return max(p.inkFloorMin, p.otsuFloor * min(1.0, level / p.inkFloorRef))
    }

    fun preprocessGray(gray0: IntArray, width: Int, height: Int, roi: CropRect? = null): Result {
        require(gray0.size == width * height) { "pixel count does not match size" }
        var img = gray0
        var w = width
        var h = height

        // 1. cap the longest side
        val scale = params.maxSide.toDouble() / max(h, w)
        if (scale < 1.0) {
            val nw = max(1, (w * scale).toInt())
            val nh = max(1, (h * scale).toInt())
            img = ImageOps.resizeArea(img, w, h, nw, nh)
            w = nw; h = nh
        }
        if (params.medianKsize == 3) img = ImageOps.medianBlur3(img, w, h)   // v4: camera noise, paper texture
        val n = w * h

        // 2. illumination normalization
        val ksize = max(params.bgMinKsize, (min(h, w) / params.bgKsizeDiv) or 1)
        val bg = ImageOps.gaussianBlur(img, w, h, ksize)
        val norm = ImageOps.divideScaled(img, bg)
        val inv = IntArray(n) { 255 - norm[it] }

        // 3. ink mask: Otsu with a floor (lowered for faint ink when inkFloorRef > 0)
        val otsu = ImageOps.otsuThreshold(inv)
        val thr = max(otsu.toDouble(), otsuFloor(inv, otsu))
        val rawMask = BooleanArray(n) { inv[it] >= thr }
        if (roi != null) {
            // manual crop: drop ink outside the selected rectangle (same rounding as the notebook)
            val x0 = floor(roi.left * w).toInt().coerceIn(0, w)
            val x1 = ceil(roi.right * w).toInt().coerceIn(0, w)
            val y0 = floor(roi.top * h).toInt().coerceIn(0, h)
            val y1 = ceil(roi.bottom * h).toInt().coerceIn(0, h)
            for (y in 0 until h) for (x in 0 until w) {
                if (x < x0 || x >= x1 || y < y0 || y >= y1) rawMask[y * w + x] = false
            }
        }

        // 4. remove speckles
        val cc = ImageOps.connectedComponents(rawMask, w, h)
        var clean = BooleanArray(n) { val l = cc.labels[it]; l != 0 && cc.areas[l] >= params.minCcArea }
        if (clean.none { it }) clean = rawMask

        // 5. the main signature (blobs far from it dropped). v2/v3 (smart crop): this IS the model input.
        //    v4: the model sees all ink; the main cluster only gives the signature box for the UI and the size check.
        val main = mainCluster(clean, w, h)
        if (params.smartCrop) clean = main

        // 6. keep ink only, crop to its bounding box
        val ink = boxOf(clean, w, h)
        val sig = if (params.smartCrop) ink else boxOf(main, w, h)
        val inkPixels = ink.pixels
        val cw = ink.width; val ch = ink.height
        val crop = if (inkPixels > 0) IntArray(cw * ch) { i ->
            val src = (ink.top + i / cw) * w + (ink.left + i % cw)
            if (!clean[src]) 0 else if (params.binaryInk) 255 else inv[src]   // v4: binary ink
        } else IntArray(n)

        // 7. fit into the canvas (minus the margin) keeping the aspect ratio, centred
        val innerH = outHeight - 2 * params.canvasPad
        val innerW = outWidth - 2 * params.canvasPad
        val s = min(innerH.toDouble() / ch, innerW.toDouble() / cw)
        val nh = max(1, (ch * s).toInt())
        val nw = max(1, (cw * s).toInt())
        val small = if (s < 1.0) ImageOps.resizeArea(crop, cw, ch, nw, nh)
                    else ImageOps.resizeLinear(crop, cw, ch, nw, nh)
        val canvas = IntArray(outHeight * outWidth)
        val y0 = (outHeight - nh) / 2
        val x0 = (outWidth - nw) / 2
        for (y in 0 until nh) System.arraycopy(small, y * nw, canvas, (y0 + y) * outWidth + x0, nw)
        return Result(canvas, inkPixels, w, h, sig.width, sig.height, innerW, innerH,
            cropLeft = sig.left, cropTop = sig.top,
            inkLeft = ink.left, inkTop = ink.top, inkWidth = ink.width, inkHeight = ink.height,
            minInkPixels = params.minCcArea)
    }
}
