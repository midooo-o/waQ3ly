package com.example.waq3ly.ui.components

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.systemGestureExclusion
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.ClipOp
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.clipRect
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import com.example.waq3ly.ml.CropRect
import com.example.waq3ly.ui.theme.*
import com.example.waq3ly.ui.viewmodel.CropRequest
import kotlin.math.abs
import kotlin.math.min

/** What a drag moves: a corner, an edge or the whole box. */
private enum class Handle { NONE, MOVE, LEFT, TOP, RIGHT, BOTTOM, TOP_LEFT, TOP_RIGHT, BOTTOM_LEFT, BOTTOM_RIGHT }

private const val MIN_SIZE = 0.04   // smallest box side, as a fraction of the photo

/**
 * Full-screen crop step shown after a photo is picked or taken: the user drags the box so it holds only the signature.
 * Only ink inside the box is used by the model (ruled lines, page edges and other text outside it are ignored).
 */
@Composable
fun CropDialog(request: CropRequest, onConfirm: (CropRect) -> Unit, onCancel: () -> Unit) {
    var rect by remember(request) { mutableStateOf(request.initial) }
    Dialog(onDismissRequest = onCancel, properties = DialogProperties(usePlatformDefaultWidth = false)) {
        Column(modifier = Modifier.fillMaxSize().background(Darkroom).systemBarsPadding().padding(16.dp)) {
            Text("Crop to the signature", color = Color.White, fontSize = 20.sp, fontFamily = DocumentSerif, fontWeight = FontWeight.SemiBold)
            Text(
                "Drag the corners so the box holds only the signature: no ruled lines, page edges, text or stamps.",
                color = Color(0xFFB9C1CC), fontSize = 13.sp, modifier = Modifier.padding(top = 4.dp, bottom = 12.dp)
            )
            // the crop area is excluded from Android's edge back gesture, which would otherwise take corner drags
            CropArea(request, rect, { rect = it }, Modifier.weight(1f).fillMaxWidth().systemGestureExclusion())
            Row(
                modifier = Modifier.fillMaxWidth().padding(top = 12.dp),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                TextButton(onClick = onCancel) { Text("Cancel", color = Color(0xFFB9C1CC)) }
                Spacer(Modifier.weight(1f))
                OutlinedButton(onClick = { rect = CropRect.FULL }, border = BorderStroke(1.dp, Color(0xFF8A94A3))) { Text("Whole photo", color = Color.White) }
                Button(
                    onClick = { onConfirm(rect) },
                    shape = RoundedCornerShape(10.dp),
                    colors = ButtonDefaults.buttonColors(containerColor = Color.White, contentColor = Ink)
                ) { Text("Use crop", fontWeight = FontWeight.SemiBold) }
            }
        }
    }
}

@Composable
private fun CropArea(request: CropRequest, rect: CropRect, onChange: (CropRect) -> Unit, modifier: Modifier) {
    val image = remember(request.image) { request.image.asImageBitmap() }
    var box by remember { mutableStateOf(IntSize.Zero) }
    val touch = with(LocalDensity.current) { 24.dp.toPx() }
    val handleRadius = with(LocalDensity.current) { 7.dp.toPx() }
    val stroke = with(LocalDensity.current) { 2.dp.toPx() }
    val current by rememberUpdatedState(rect)
    val change by rememberUpdatedState(onChange)

    // where the photo is drawn: fitted and centred, inset by the touch radius so handles on the photo's border
    // are still inside the touch area
    val inner = IntSize((box.width - 2 * touch).toInt().coerceAtLeast(0), (box.height - 2 * touch).toInt().coerceAtLeast(0))
    val scale = if (inner.width == 0 || inner.height == 0) 0f
                else min(inner.width.toFloat() / image.width, inner.height.toFloat() / image.height)
    val dstSize = IntSize((image.width * scale).toInt(), (image.height * scale).toInt())
    val dstOffset = IntOffset((box.width - dstSize.width) / 2, (box.height - dstSize.height) / 2)
    val dw = dstSize.width.toFloat()
    val dh = dstSize.height.toFloat()
    val ox = dstOffset.x.toFloat()
    val oy = dstOffset.y.toFloat()

    Box(modifier = modifier.onSizeChanged { box = it }) {
        Canvas(
            modifier = Modifier.fillMaxSize().pointerInput(box, image) {
                var handle = Handle.NONE
                detectDragGestures(
                    onDragStart = { p -> handle = hit(current, p, ox, oy, dw, dh, touch) },
                    onDragEnd = { handle = Handle.NONE },
                    onDragCancel = { handle = Handle.NONE },
                    onDrag = { pointer, drag ->
                        if (handle != Handle.NONE && dw > 0 && dh > 0) {
                            pointer.consume()
                            change(moved(current, handle, drag.x / dw.toDouble(), drag.y / dh.toDouble()))
                        }
                    }
                )
            }
        ) {
            if (dw <= 0f || dh <= 0f) return@Canvas
            drawImage(image, dstOffset = dstOffset, dstSize = dstSize)
            val l = ox + rect.left.toFloat() * dw
            val t = oy + rect.top.toFloat() * dh
            val r = ox + rect.right.toFloat() * dw
            val b = oy + rect.bottom.toFloat() * dh
            val shade = Color.Black.copy(alpha = 0.6f)
            // darken everything outside the box (one shape, so there are no seams)
            clipRect(l, t, r, b, ClipOp.Difference) { drawRect(shade, Offset(ox, oy), Size(dw, dh)) }
            drawRect(Color.White, Offset(l, t), Size(r - l, b - t), style = Stroke(stroke))
            for (c in listOf(Offset(l, t), Offset(r, t), Offset(l, b), Offset(r, b),
                Offset((l + r) / 2, t), Offset((l + r) / 2, b), Offset(l, (t + b) / 2), Offset(r, (t + b) / 2))) {
                drawCircle(Color.White, handleRadius, c)
                drawCircle(Ink, handleRadius, c, style = Stroke(stroke))
            }
        }
    }
}

private fun hit(rect: CropRect, p: Offset, ox: Float, oy: Float, dw: Float, dh: Float, touch: Float): Handle {
    val l = ox + rect.left.toFloat() * dw
    val t = oy + rect.top.toFloat() * dh
    val r = ox + rect.right.toFloat() * dw
    val b = oy + rect.bottom.toFloat() * dh
    val nearL = abs(p.x - l) < touch
    val nearR = abs(p.x - r) < touch
    val nearT = abs(p.y - t) < touch
    val nearB = abs(p.y - b) < touch
    val inX = p.x > l - touch && p.x < r + touch
    val inY = p.y > t - touch && p.y < b + touch
    return when {
        nearL && nearT -> Handle.TOP_LEFT
        nearR && nearT -> Handle.TOP_RIGHT
        nearL && nearB -> Handle.BOTTOM_LEFT
        nearR && nearB -> Handle.BOTTOM_RIGHT
        nearL && inY -> Handle.LEFT
        nearR && inY -> Handle.RIGHT
        nearT && inX -> Handle.TOP
        nearB && inX -> Handle.BOTTOM
        p.x in l..r && p.y in t..b -> Handle.MOVE
        else -> Handle.NONE
    }
}

private fun moved(r: CropRect, h: Handle, dx: Double, dy: Double): CropRect {
    if (h == Handle.MOVE) {
        val x = dx.coerceIn(-r.left, 1.0 - r.right)
        val y = dy.coerceIn(-r.top, 1.0 - r.bottom)
        return CropRect(r.left + x, r.top + y, r.right + x, r.bottom + y)
    }
    var left = r.left; var top = r.top; var right = r.right; var bottom = r.bottom
    if (h == Handle.LEFT || h == Handle.TOP_LEFT || h == Handle.BOTTOM_LEFT)
        left = (left + dx).coerceIn(0.0, right - MIN_SIZE)
    if (h == Handle.RIGHT || h == Handle.TOP_RIGHT || h == Handle.BOTTOM_RIGHT)
        right = (right + dx).coerceIn(left + MIN_SIZE, 1.0)
    if (h == Handle.TOP || h == Handle.TOP_LEFT || h == Handle.TOP_RIGHT)
        top = (top + dy).coerceIn(0.0, bottom - MIN_SIZE)
    if (h == Handle.BOTTOM || h == Handle.BOTTOM_LEFT || h == Handle.BOTTOM_RIGHT)
        bottom = (bottom + dy).coerceIn(top + MIN_SIZE, 1.0)
    return CropRect(left, top, right, bottom)
}
