package com.example.waq3ly.ml

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import androidx.exifinterface.media.ExifInterface
import java.io.InputStream
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.roundToInt

object BitmapUtils {

    /**
     * Preprocessing caps images at 800 px, so decoding a 12 MP photo at full size (~48 MB) only wastes memory.
     * We subsample by powers of two while the long side stays >= [minLongSide] (2x the cap), so the final
     * INTER_AREA step still does the real downscaling. Images that are already small (e.g. scans) are decoded as is.
     */
    fun decodeSampled(open: () -> InputStream?, minLongSide: Int = 1600): Bitmap? {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        // a bounds-only decode always returns null; the size is reported through `bounds`
        (open() ?: return null).use { BitmapFactory.decodeStream(it, null, bounds) }
        val longSide = max(bounds.outWidth, bounds.outHeight)
        if (longSide <= 0) return null
        var sample = 1
        while (longSide / (sample * 2) >= minLongSide) sample *= 2
        val opts = BitmapFactory.Options().apply {
            inSampleSize = sample
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        val bitmap = open()?.use { BitmapFactory.decodeStream(it, null, opts) } ?: return null
        return open()?.use { fixOrientation(bitmap, it) } ?: bitmap
    }

    /** Applies the EXIF orientation of camera photos. */
    fun fixOrientation(bitmap: Bitmap, exifStream: InputStream): Bitmap = try {
        val orientation = ExifInterface(exifStream)
            .getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL)
        val m = Matrix()
        when (orientation) {
            ExifInterface.ORIENTATION_ROTATE_90 -> m.postRotate(90f)
            ExifInterface.ORIENTATION_ROTATE_180 -> m.postRotate(180f)
            ExifInterface.ORIENTATION_ROTATE_270 -> m.postRotate(270f)
            ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> m.postScale(-1f, 1f)
            ExifInterface.ORIENTATION_FLIP_VERTICAL -> m.postScale(1f, -1f)
            ExifInterface.ORIENTATION_TRANSPOSE -> { m.postRotate(90f); m.postScale(-1f, 1f) }
            ExifInterface.ORIENTATION_TRANSVERSE -> { m.postRotate(270f); m.postScale(-1f, 1f) }
            else -> null
        }?.let { Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, m, true) } ?: bitmap
    } catch (e: Exception) {
        bitmap
    }

    fun argbPixels(bitmap: Bitmap): IntArray {
        // BitmapFactory never returns HARDWARE bitmaps unless asked to, so getPixels is always allowed here.
        val px = IntArray(bitmap.width * bitmap.height)
        bitmap.getPixels(px, 0, bitmap.width, 0, 0, bitmap.width, bitmap.height)
        return px
    }

    /**
     * The signature's bounding box found by the preprocessing, as fractions of the image, plus a margin of 10 % of the
     * signature size (at least 2 % of the image). Used for the display auto-crop and as the crop screen's starting box.
     */
    fun signatureRect(pre: SignaturePreprocessor.Result): CropRect {
        if (!pre.hasInk) return CropRect.FULL
        val ww = pre.workingWidth.toDouble()
        val wh = pre.workingHeight.toDouble()
        val m = maxOf(0.10 * maxOf(pre.cropWidth, pre.cropHeight), 0.02 * maxOf(ww, wh))
        return CropRect(
            ((pre.cropLeft - m) / ww).coerceIn(0.0, 1.0), ((pre.cropTop - m) / wh).coerceIn(0.0, 1.0),
            ((pre.cropLeft + pre.cropWidth + m) / ww).coerceIn(0.0, 1.0),
            ((pre.cropTop + pre.cropHeight + m) / wh).coerceIn(0.0, 1.0))
    }

    /** Cuts [rect] (fractions) out of [bitmap]. */
    fun crop(bitmap: Bitmap, rect: CropRect): Bitmap {
        val left = floor(rect.left * bitmap.width).toInt().coerceIn(0, bitmap.width)
        val top = floor(rect.top * bitmap.height).toInt().coerceIn(0, bitmap.height)
        val right = ceil(rect.right * bitmap.width).toInt().coerceIn(0, bitmap.width)
        val bottom = ceil(rect.bottom * bitmap.height).toInt().coerceIn(0, bitmap.height)
        if (right - left < 2 || bottom - top < 2) return bitmap
        if (left == 0 && top == 0 && right == bitmap.width && bottom == bitmap.height) return bitmap
        return Bitmap.createBitmap(bitmap, left, top, right - left, bottom - top)
    }

    /**
     * Automatic crop for display: [bitmap] cut to [signatureRect] of its own preprocessing [pre]. Only what the user
     * sees is cropped further; the model input is the preprocessing of [bitmap] (the user's confirmed crop of the photo).
     */
    fun cropToSignature(bitmap: Bitmap, pre: SignaturePreprocessor.Result): Bitmap = crop(bitmap, signatureRect(pre))

    /** Small copy for the UI so full-size images are not kept in memory. */
    fun thumbnail(bitmap: Bitmap, maxSide: Int = 640): Bitmap {
        val long = max(bitmap.width, bitmap.height)
        if (long <= maxSide) return bitmap
        val s = maxSide.toFloat() / long
        return Bitmap.createScaledBitmap(bitmap, (bitmap.width * s).roundToInt().coerceAtLeast(1),
            (bitmap.height * s).roundToInt().coerceAtLeast(1), true)
    }

    /** What the model sees, rendered as dark ink on white paper. */
    fun canvasPreview(canvas: IntArray, width: Int, height: Int): Bitmap {
        val px = IntArray(canvas.size) { val v = 255 - canvas[it].coerceIn(0, 255); (0xFF shl 24) or (v shl 16) or (v shl 8) or v }
        return Bitmap.createBitmap(px, width, height, Bitmap.Config.ARGB_8888)
    }
}
