package com.example.waq3ly.ui.screens

import android.graphics.Bitmap
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.tween
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.example.waq3ly.R
import com.example.waq3ly.ml.VerificationResult
import com.example.waq3ly.ui.theme.*
import com.example.waq3ly.ui.viewmodel.VerificationOutcome
import java.util.Locale
import kotlin.math.roundToInt

private fun f3(v: Float) = String.format(Locale.US, "%.3f", v)
private fun pct(v: Float) = "${(v * 100).roundToInt()}%"

@Composable
fun ResultsScreen(
    outcome: VerificationOutcome?,
    onCheckAnother: () -> Unit,
    onStartOver: () -> Unit,
    modifier: Modifier = Modifier
) {
    if (outcome == null) {
        Box(modifier = modifier.fillMaxSize().background(Paper), contentAlignment = Alignment.Center) {
            Text("No result yet. Add the signatures first.", color = InkSoft)
        }
        return
    }
    val r = outcome.result
    val stampColor = if (r.isAccepted) StampGreen else StampRed
    var showDetails by rememberSaveable { mutableStateOf(false) }

    Column(modifier = modifier.fillMaxSize().background(Paper).systemBarsPadding()) {
        Row(
            modifier = Modifier.fillMaxWidth().padding(start = 4.dp, end = 8.dp, top = 4.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            IconButton(onClick = onCheckAnother) {
                Icon(painterResource(R.drawable.ic_arrow_back), contentDescription = "Back to the signatures", tint = Ink,
                    modifier = Modifier.size(22.dp))
            }
            Text("Result", style = MaterialTheme.typography.headlineSmall, color = Ink)
        }

        Column(
            modifier = Modifier.weight(1f).verticalScroll(rememberScrollState()).padding(horizontal = 20.dp)
        ) {
            // the verdict
            Surface(
                modifier = Modifier.fillMaxWidth().padding(top = 8.dp),
                shape = RoundedCornerShape(16.dp),
                color = Sheet,
                border = BorderStroke(1.dp, Rule)
            ) {
                Column(
                    modifier = Modifier.fillMaxWidth().padding(horizontal = 20.dp, vertical = 28.dp),
                    horizontalAlignment = Alignment.CenterHorizontally
                ) {
                    Stamp(r.isAccepted)
                    Spacer(Modifier.height(26.dp))
                    Text("Match score ${r.similarityPercentage.roundToInt()}%",
                        style = MaterialTheme.typography.titleMedium, color = Ink)
                    Spacer(Modifier.height(6.dp))
                    Text(
                        if (r.isAccepted) "This signature matches the genuine signatures."
                        else "This signature does not match the genuine signatures closely enough.",
                        style = MaterialTheme.typography.bodyMedium,
                        color = InkSoft,
                        textAlign = TextAlign.Center
                    )
                    Spacer(Modifier.height(18.dp))
                    MatchMeter(r.similarityPercentage, stampColor)
                }
            }

            // the genuine references themselves did not agree: say so next to the verdict
            outcome.referenceCheck?.mismatched?.takeIf { it.isNotEmpty() }?.let { odd ->
                val which = if (odd.size == 1) "Genuine ${odd[0]} looks" else "Genuine ${odd.joinToString(" and ")} look"
                Surface(
                    modifier = Modifier.fillMaxWidth().padding(top = 12.dp),
                    shape = RoundedCornerShape(12.dp),
                    color = CautionWash,
                    border = BorderStroke(1.dp, Caution.copy(alpha = 0.35f))
                ) {
                    Text(
                        "$which different from the other genuine signatures, so this result is less reliable. " +
                            "Check that all three are real signatures of the same person.",
                        style = MaterialTheme.typography.bodyMedium, color = Caution, modifier = Modifier.padding(12.dp)
                    )
                }
            }

            // what was compared
            Text("Closest genuine signature", style = MaterialTheme.typography.titleMedium, color = Ink,
                modifier = Modifier.padding(top = 24.dp, bottom = 10.dp))
            Row(horizontalArrangement = Arrangement.spacedBy(10.dp), modifier = Modifier.fillMaxWidth()) {
                Compared("Checked signature", outcome.testPreview, Modifier.weight(1f))
                Compared("Genuine ${r.closestReferenceIndex}", outcome.referencePreviews[r.closestReferenceIndex - 1],
                    Modifier.weight(1f))
            }

            Reliability(r)

            TextButton(onClick = { showDetails = !showDetails }, modifier = Modifier.padding(top = 8.dp)) {
                Text(if (showDetails) "Hide technical details" else "Show technical details", color = Ink)
            }
            AnimatedVisibility(visible = showDetails) { Details(r) }
            Spacer(Modifier.height(16.dp))
        }

        HorizontalDivider(color = Rule)
        Column(modifier = Modifier.fillMaxWidth().padding(horizontal = 20.dp, vertical = 12.dp)) {
            Button(
                onClick = onCheckAnother,
                modifier = Modifier.fillMaxWidth().height(54.dp),
                shape = RoundedCornerShape(14.dp),
                colors = ButtonDefaults.buttonColors(containerColor = Ink, contentColor = Color.White)
            ) { Text("Check another signature", style = MaterialTheme.typography.labelLarge) }
            TextButton(onClick = onStartOver, modifier = Modifier.fillMaxWidth()) {
                Text("Start over with a new person", color = InkSoft)
            }
        }
    }
}

/** The verdict as a rubber stamp: lands once, slightly rotated, double border. */
@Composable
private fun Stamp(accepted: Boolean) {
    val color = if (accepted) StampGreen else StampRed
    val word = if (accepted) "ACCEPTED" else "REJECTED"
    val land = remember { Animatable(0f) }
    LaunchedEffect(accepted) { land.animateTo(1f, tween(durationMillis = 320, easing = FastOutSlowInEasing)) }
    Box(
        modifier = Modifier
            .semantics { contentDescription = "Verdict: ${word.lowercase()}" }
            .graphicsLayer {
                val p = land.value
                rotationZ = -6f
                scaleX = 1.3f - 0.3f * p
                scaleY = 1.3f - 0.3f * p
                alpha = p
            }
            .border(3.dp, color, RoundedCornerShape(10.dp))
            .padding(4.dp)
            .border(1.dp, color, RoundedCornerShape(7.dp))
            .padding(horizontal = 22.dp, vertical = 10.dp)
    ) {
        Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.clearAndSetSemantics { }) {
            Icon(
                painterResource(if (accepted) R.drawable.ic_check_circle else R.drawable.ic_cancel_circle),
                contentDescription = null, tint = color, modifier = Modifier.size(26.dp)
            )
            Spacer(Modifier.width(10.dp))
            Text(word, fontFamily = DocumentSerif, fontWeight = FontWeight.Bold, fontSize = 30.sp,
                letterSpacing = 3.sp, color = color)
        }
    }
}

/** Match score as a bar; the tick in the middle is the decision line (50 % = exactly at the threshold). */
@Composable
private fun MatchMeter(percent: Float, color: Color) {
    Column(modifier = Modifier.fillMaxWidth().clearAndSetSemantics { }) {
        Canvas(modifier = Modifier.fillMaxWidth().height(14.dp)) {
            val barH = 8.dp.toPx()
            val top = (size.height - barH) / 2
            val r = CornerRadius(barH / 2)
            drawRoundRect(Rule, Offset(0f, top), Size(size.width, barH), r)
            drawRoundRect(color, Offset(0f, top), Size(size.width * (percent / 100f).coerceIn(0.02f, 1f), barH), r)
            val x = size.width / 2
            drawLine(Ink, Offset(x, 0f), Offset(x, size.height), strokeWidth = 2.dp.toPx())
        }
        Text("Decision line at 50%", style = MaterialTheme.typography.bodySmall, color = InkFaint,
            textAlign = TextAlign.Center, modifier = Modifier.fillMaxWidth().padding(top = 4.dp))
    }
}

@Composable
private fun Compared(label: String, bitmap: Bitmap, modifier: Modifier = Modifier) {
    Column(modifier = modifier) {
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .height(88.dp)
                .clip(RoundedCornerShape(12.dp))
                .background(Sheet)
                .border(1.dp, Rule, RoundedCornerShape(12.dp))
                .padding(8.dp),
            contentAlignment = Alignment.Center
        ) {
            Image(bitmap.asImageBitmap(), contentDescription = label, modifier = Modifier.fillMaxSize(),
                contentScale = ContentScale.Fit)
        }
        Text(label, style = MaterialTheme.typography.bodySmall, color = InkSoft, modifier = Modifier.padding(top = 4.dp))
    }
}

/** How often the model is wrong, measured by the notebook on people it never saw. */
@Composable
private fun Reliability(r: VerificationResult) {
    val far = r.testForgeriesAccepted
    val frr = r.testGenuineRejected
    val body = if (far != null && frr != null) {
        val who = r.testWriters?.let { "$it people the model never saw" } ?: "people the model never saw"
        "Tested on $who: about ${pct(far)} of forgeries were accepted and ${pct(frr)} of genuine signatures " +
            "were refused. Use the stamp as a strong hint, not as proof."
    } else {
        "Use the stamp as a strong hint, not as proof: no automatic check is perfect."
    }
    Surface(
        modifier = Modifier.fillMaxWidth().padding(top = 24.dp),
        shape = RoundedCornerShape(14.dp),
        color = Paper,
        border = BorderStroke(1.dp, Rule)
    ) {
        Column(modifier = Modifier.padding(16.dp)) {
            Text("How reliable is this?", style = MaterialTheme.typography.titleSmall, color = Ink)
            Spacer(Modifier.height(4.dp))
            Text(body, style = MaterialTheme.typography.bodyMedium, color = InkSoft)
            Text("Model ${r.modelVersion}. Academic project.", style = MaterialTheme.typography.bodySmall,
                color = InkFaint, modifier = Modifier.padding(top = 8.dp))
        }
    }
}

@Composable
private fun Details(r: VerificationResult) {
    Surface(shape = RoundedCornerShape(14.dp), color = Sheet, border = BorderStroke(1.dp, Rule),
        modifier = Modifier.fillMaxWidth()) {
        Column(modifier = Modifier.padding(16.dp)) {
            DetailRow("Score (accepted if ≤ ${f3(r.threshold)})", f3(r.score), strong = true)
            DetailRow("Distance to the genuine centre", f3(r.centroidDistance))
            if (r.scoreLambda != 0f) DetailRow("Spread of the genuine signatures (× ${r.scoreLambda})", f3(r.referenceSpread))
            HorizontalDivider(modifier = Modifier.padding(vertical = 6.dp), color = Rule)
            r.referenceDistances.forEachIndexed { i, d ->
                val closest = i + 1 == r.closestReferenceIndex
                DetailRow("Distance to genuine ${i + 1}" + if (closest) " (closest)" else "", f3(d), strong = closest)
            }
        }
    }
}

@Composable
private fun DetailRow(label: String, value: String, strong: Boolean = false) {
    Row(modifier = Modifier.fillMaxWidth().padding(vertical = 4.dp), horizontalArrangement = Arrangement.SpaceBetween) {
        Text(label, style = MaterialTheme.typography.bodyMedium, color = if (strong) Ink else InkSoft,
            fontWeight = if (strong) FontWeight.SemiBold else FontWeight.Normal, modifier = Modifier.weight(1f))
        Text(value, style = MaterialTheme.typography.bodyMedium, color = if (strong) Ink else InkSoft,
            fontWeight = if (strong) FontWeight.SemiBold else FontWeight.Normal)
    }
}
