package com.example.waq3ly.ui.components

import android.content.ActivityNotFoundException
import android.content.Intent
import android.graphics.Bitmap
import android.net.Uri
import android.provider.MediaStore
import android.widget.Toast
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.example.waq3ly.R
import com.example.waq3ly.ui.theme.*
import com.example.waq3ly.ui.viewmodel.SlotState

@Composable
fun SignatureCard(
    title: String,
    slotKey: String,
    slotState: SlotState,
    isTestSlot: Boolean = false,
    /** The other genuine signatures would reject this one (reference check). */
    mismatch: Boolean = false,
    onImageSelected: (Uri) -> Unit,
    onRemoveImage: () -> Unit,
    onCrop: () -> Unit = {},
    modifier: Modifier = Modifier
) {
    val picker = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        if (uri != null) onImageSelected(uri)
    }
    val pick = { picker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)) }

    // Camera: the camera app writes the full-resolution photo into our cache file (not a low-res thumbnail).
    val context = LocalContext.current
    var pendingPhoto by rememberSaveable(slotKey) { mutableStateOf<String?>(null) }
    val camera = rememberLauncherForActivityResult(ActivityResultContracts.TakePicture()) { saved ->
        val uri = pendingPhoto?.let(Uri::parse)
        if (saved && uri != null) onImageSelected(uri)
    }
    val hasCamera = remember {
        Intent(MediaStore.ACTION_IMAGE_CAPTURE).resolveActivity(context.packageManager) != null
    }
    val takePhoto = {
        val uri = CameraFiles.photoUri(context, slotKey)
        pendingPhoto = uri.toString()
        try {
            camera.launch(uri)
        } catch (e: ActivityNotFoundException) {
            Toast.makeText(context, "No camera app found on this device", Toast.LENGTH_SHORT).show()
        }
    }

    val border = when {
        slotState.error != null -> BorderStroke(1.5.dp, StampRed)
        mismatch -> BorderStroke(1.5.dp, Caution)
        isTestSlot -> BorderStroke(1.5.dp, Ink)
        slotState.isReady -> BorderStroke(1.dp, InkSoft.copy(alpha = 0.5f))
        else -> BorderStroke(1.dp, Rule)
    }

    Card(
        modifier = modifier.fillMaxWidth(),
        shape = RoundedCornerShape(14.dp),
        border = border,
        colors = CardDefaults.cardColors(containerColor = if (isTestSlot) InkWash else Sheet)
    ) {
        Column(modifier = Modifier.fillMaxWidth().padding(start = 16.dp, end = 6.dp, top = 6.dp, bottom = 12.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth().heightIn(min = 48.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Column(modifier = Modifier.weight(1f)) {
                    Text(title, style = MaterialTheme.typography.titleSmall, color = Ink)
                    Status(slotState, mismatch)
                }
                if (!slotState.isEmpty && !slotState.isLoading) {
                    if (slotState.source != null) {
                        IconButton(onClick = onCrop) {
                            Icon(painterResource(R.drawable.ic_crop), "Crop again", tint = Ink, modifier = Modifier.size(20.dp))
                        }
                    }
                    IconButton(onClick = pick) {
                        Icon(painterResource(R.drawable.ic_add_photo), "Replace from gallery", tint = Ink,
                            modifier = Modifier.size(20.dp))
                    }
                    if (hasCamera) {
                        IconButton(onClick = takePhoto) {
                            Icon(painterResource(R.drawable.ic_camera), "Retake with camera", tint = Ink,
                                modifier = Modifier.size(20.dp))
                        }
                    }
                    TextButton(onClick = onRemoveImage) { Text("Remove", color = StampRed) }
                }
            }

            Column(modifier = Modifier.padding(end = 10.dp)) {
                when {
                    slotState.isLoading -> Box(
                        modifier = Modifier.fillMaxWidth().height(96.dp),
                        contentAlignment = Alignment.Center
                    ) { CircularProgressIndicator(modifier = Modifier.size(26.dp), strokeWidth = 2.5.dp, color = Ink) }

                    slotState.thumbnail != null -> Row(
                        modifier = Modifier.fillMaxWidth().padding(top = 4.dp),
                        horizontalArrangement = Arrangement.spacedBy(10.dp)
                    ) {
                        LabeledImage("Your photo", slotState.thumbnail, Modifier.weight(1f))
                        val preview = slotState.canvasPreview
                        if (preview != null) LabeledImage("What the model sees", preview, Modifier.weight(1f))
                    }

                    slotState.error == null -> {
                        SigningLine()
                        Row(
                            modifier = Modifier.fillMaxWidth().padding(top = 10.dp),
                            horizontalArrangement = Arrangement.spacedBy(10.dp)
                        ) {
                            SourceButton(R.drawable.ic_add_photo, "Choose photo", pick, Modifier.weight(1f))
                            if (hasCamera) SourceButton(R.drawable.ic_camera, "Take photo", takePhoto, Modifier.weight(1f))
                        }
                    }
                }

                slotState.warning?.let { Note(it, Caution, CautionWash) }
                slotState.error?.let { Note(it, StampRed, StampRedWash) }
            }
        }
    }
}

/** One short status line under the title, so the state is readable without relying on colour. */
@Composable
private fun Status(s: SlotState, mismatch: Boolean) {
    val (text, color) = when {
        s.isLoading -> "Reading the photo…" to InkSoft
        s.error != null -> "Needs attention" to StampRed
        mismatch -> "Looks different from the other two" to Caution
        s.isReady && s.warning != null -> "Ready, see the hint below" to Caution
        s.isReady -> "Ready" to StampGreen
        else -> "Not added yet" to InkFaint
    }
    Text(text, style = MaterialTheme.typography.bodySmall, color = color)
}

/** The empty slot looks like the line a signature goes on. */
@Composable
private fun SigningLine() {
    Box(
        modifier = Modifier
            .fillMaxWidth()
            .height(64.dp)
            .clip(RoundedCornerShape(10.dp))
            .background(Sheet)
            .border(1.dp, Rule, RoundedCornerShape(10.dp))
            .clearAndSetSemantics { }
    ) {
        Text("×", fontSize = 22.sp, color = InkFaint,
            modifier = Modifier.align(Alignment.BottomStart).padding(start = 14.dp, bottom = 12.dp))
        Canvas(modifier = Modifier.matchParentSize()) {
            val y = size.height - 18.dp.toPx()
            drawLine(InkFaint.copy(alpha = 0.6f), Offset(38.dp.toPx(), y), Offset(size.width - 16.dp.toPx(), y),
                strokeWidth = 1.dp.toPx())
        }
    }
}

@Composable
private fun SourceButton(icon: Int, label: String, onClick: () -> Unit, modifier: Modifier = Modifier) {
    OutlinedButton(
        onClick = onClick,
        modifier = modifier.height(46.dp),
        shape = RoundedCornerShape(12.dp),
        border = BorderStroke(1.dp, InkSoft.copy(alpha = 0.6f)),
        colors = ButtonDefaults.outlinedButtonColors(contentColor = Ink),
        contentPadding = PaddingValues(horizontal = 10.dp)
    ) {
        Icon(painterResource(icon), contentDescription = null, modifier = Modifier.size(18.dp))
        Spacer(Modifier.width(8.dp))
        Text(label, style = MaterialTheme.typography.labelLarge, maxLines = 1, softWrap = false,
            overflow = androidx.compose.ui.text.style.TextOverflow.Ellipsis)
    }
}

@Composable
private fun Note(text: String, color: Color, wash: Color) {
    Text(
        text,
        style = MaterialTheme.typography.bodySmall,
        color = color,
        modifier = Modifier
            .fillMaxWidth()
            .padding(top = 10.dp)
            .clip(RoundedCornerShape(8.dp))
            .background(wash)
            .padding(horizontal = 10.dp, vertical = 8.dp)
    )
}

@Composable
private fun LabeledImage(label: String, bitmap: Bitmap, modifier: Modifier = Modifier) {
    Column(modifier = modifier) {
        Text(label, style = MaterialTheme.typography.bodySmall, color = InkSoft, modifier = Modifier.padding(bottom = 4.dp))
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .height(78.dp)
                .clip(RoundedCornerShape(10.dp))
                .background(Sheet)
                .border(1.dp, Rule, RoundedCornerShape(10.dp))
                .padding(6.dp),
            contentAlignment = Alignment.Center
        ) {
            Image(bitmap = bitmap.asImageBitmap(), contentDescription = label, modifier = Modifier.fillMaxSize(),
                contentScale = ContentScale.Fit)
        }
    }
}
