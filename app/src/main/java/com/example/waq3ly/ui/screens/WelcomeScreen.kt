package com.example.waq3ly.ui.screens

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.example.waq3ly.R
import com.example.waq3ly.ui.theme.*
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin

@Composable
fun WelcomeScreen(onStart: () -> Unit, modifier: Modifier = Modifier) {
    Column(
        modifier = modifier
            .fillMaxSize()
            .background(Paper)
            .systemBarsPadding()
    ) {
        Column(
            modifier = Modifier
                .weight(1f)
                .verticalScroll(rememberScrollState())
        ) {
            // cheque-style security pattern behind the logo
            Box(modifier = Modifier.fillMaxWidth().height(180.dp)) {
                Guilloche(Modifier.matchParentSize())
                Image(
                    painter = painterResource(R.drawable.ic_waq3ly_logo_ink),
                    contentDescription = null,
                    modifier = Modifier
                        .align(Alignment.BottomStart)
                        .padding(start = 24.dp)
                        .size(76.dp)
                )
            }
            Column(modifier = Modifier.padding(horizontal = 24.dp)) {
                Spacer(Modifier.height(16.dp))
                Text("waQ3ly", style = MaterialTheme.typography.displaySmall, color = Ink)
                Spacer(Modifier.height(8.dp))
                Text(
                    "Checks a handwritten signature against three signatures you know are genuine.",
                    style = MaterialTheme.typography.bodyLarge,
                    color = InkSoft
                )
                Spacer(Modifier.height(32.dp))
                Step(1, "Add three genuine signatures", "Photos or scans of the same person's real signature.")
                Step(2, "Add the signature to check", "The one you are not sure about.")
                Step(3, "Read the stamp", "Accepted or rejected, with a match score.", last = true)
                Spacer(Modifier.height(24.dp))
            }
        }
        Column(modifier = Modifier.padding(horizontal = 24.dp, vertical = 16.dp)) {
            Text(
                "Works offline. Photos never leave this phone.",
                style = MaterialTheme.typography.bodySmall,
                color = InkFaint,
                modifier = Modifier.padding(bottom = 12.dp)
            )
            Button(
                onClick = onStart,
                modifier = Modifier.fillMaxWidth().height(54.dp),
                shape = RoundedCornerShape(14.dp),
                colors = ButtonDefaults.buttonColors(containerColor = Ink, contentColor = Color.White)
            ) {
                Text("Start a verification", style = MaterialTheme.typography.labelLarge)
            }
        }
    }
}

/** One step of the flow: numbered because it is a real sequence. A thin rule links the steps. */
@Composable
private fun Step(number: Int, title: String, detail: String, last: Boolean = false) {
    Row(modifier = Modifier.fillMaxWidth().height(IntrinsicSize.Min)) {
        Column(horizontalAlignment = Alignment.CenterHorizontally) {
            Box(
                modifier = Modifier
                    .size(34.dp)
                    .border(BorderStroke(1.5.dp, Ink), CircleShape)
                    .clearAndSetSemantics { },
                contentAlignment = Alignment.Center
            ) {
                Text("$number", fontFamily = DocumentSerif, fontSize = 16.sp, color = Ink)
            }
            if (!last) {
                Box(modifier = Modifier.width(1.5.dp).weight(1f).background(Rule))
            }
        }
        Spacer(Modifier.width(16.dp))
        Column(modifier = Modifier.padding(top = 6.dp, bottom = if (last) 0.dp else 22.dp)) {
            Text(title, style = MaterialTheme.typography.titleSmall, color = Ink)
            Spacer(Modifier.height(2.dp))
            Text(detail, style = MaterialTheme.typography.bodyMedium, color = InkSoft)
        }
    }
}

/** Interlaced sine curves, like the security print on a cheque. Decorative only. */
@Composable
private fun Guilloche(modifier: Modifier) {
    Canvas(modifier = modifier.clearAndSetSemantics { }) {
        val stroke = Stroke(width = 1.dp.toPx())
        val lines = 14
        val steps = 160
        for (i in 0 until lines) {
            val path = Path()
            val phase = i * 0.42f
            val amp = size.height * (0.16f + 0.018f * i)
            for (s in 0..steps) {
                val t = s.toFloat() / steps
                val x = size.width * t
                val y = size.height * 0.42f +
                    amp * sin(2 * PI * 1.4 * t + phase).toFloat() * cos(PI * 0.9 * t + phase * 0.6).toFloat()
                if (s == 0) path.moveTo(x, y) else path.lineTo(x, y)
            }
            drawPath(path, color = Rule.copy(alpha = 0.9f), style = stroke)
        }
    }
}
