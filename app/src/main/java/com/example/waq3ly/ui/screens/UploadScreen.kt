package com.example.waq3ly.ui.screens

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import com.example.waq3ly.R
import com.example.waq3ly.ui.components.CropDialog
import com.example.waq3ly.ui.components.SignatureCard
import com.example.waq3ly.ui.theme.*
import com.example.waq3ly.ui.viewmodel.SignatureSlot
import com.example.waq3ly.ui.viewmodel.SignatureVerificationViewModel
import com.example.waq3ly.ui.viewmodel.VerificationUiState

@Composable
fun UploadScreen(
    uiState: VerificationUiState,
    viewModel: SignatureVerificationViewModel,
    onNavigateBack: () -> Unit,
    modifier: Modifier = Modifier
) {
    val total = SignatureSlot.entries.size
    val ready = SignatureSlot.entries.count { uiState.slot(it).isReady }

    Column(
        modifier = modifier
            .fillMaxSize()
            .background(Paper)
            .systemBarsPadding()
    ) {
        // top bar
        Row(
            modifier = Modifier.fillMaxWidth().padding(start = 4.dp, end = 8.dp, top = 4.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            IconButton(onClick = onNavigateBack) {
                Icon(painterResource(R.drawable.ic_arrow_back), contentDescription = "Back", tint = Ink,
                    modifier = Modifier.size(22.dp))
            }
            Text("New verification", style = MaterialTheme.typography.headlineSmall, color = Ink,
                modifier = Modifier.weight(1f))
            if (uiState.hasAnyImage) {
                TextButton(onClick = viewModel::clearAll) { Text("Clear all", color = InkSoft) }
            }
        }

        Column(
            modifier = Modifier
                .weight(1f)
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 20.dp)
        ) {
            Progress(ready, total)

            Section("Genuine signatures", "Three signatures you know are real, all from the same person.")
            val mismatched = uiState.referenceCheck?.mismatched.orEmpty()
            listOf(SignatureSlot.REF_1, SignatureSlot.REF_2, SignatureSlot.REF_3).forEachIndexed { i, slot ->
                SignatureCard(
                    title = slot.title,
                    slotKey = slot.name,
                    slotState = uiState.slot(slot),
                    mismatch = (i + 1) in mismatched,
                    onImageSelected = { viewModel.setImage(slot, it) },
                    onRemoveImage = { viewModel.removeImage(slot) },
                    onCrop = { viewModel.recrop(slot) }
                )
                Spacer(modifier = Modifier.height(10.dp))
            }
            ReferenceCheckNote(uiState)

            Section("Questioned signature", "The signature you want to verify against the three above.")
            SignatureCard(
                title = SignatureSlot.TEST.title,
                slotKey = SignatureSlot.TEST.name,
                slotState = uiState.slot(SignatureSlot.TEST),
                isTestSlot = true,
                onImageSelected = { viewModel.setImage(SignatureSlot.TEST, it) },
                onRemoveImage = { viewModel.removeImage(SignatureSlot.TEST) },
                onCrop = { viewModel.recrop(SignatureSlot.TEST) }
            )
            Spacer(modifier = Modifier.height(24.dp))
        }

        // pinned action
        HorizontalDivider(color = Rule)
        Column(modifier = Modifier.fillMaxWidth().background(Paper).padding(horizontal = 20.dp, vertical = 12.dp)) {
            // next to the button that caused it, so it is visible wherever the list is scrolled
            uiState.errorMessage?.let {
                Surface(
                    modifier = Modifier.fillMaxWidth().padding(bottom = 10.dp)
                        .semantics { liveRegion = LiveRegionMode.Polite },
                    shape = RoundedCornerShape(10.dp),
                    color = StampRedWash,
                    border = BorderStroke(1.dp, StampRed.copy(alpha = 0.4f))
                ) {
                    Text(it, color = StampRed, style = MaterialTheme.typography.bodyMedium, modifier = Modifier.padding(12.dp))
                }
            }
            Button(
                onClick = viewModel::verifySignatures,
                enabled = uiState.canVerify,
                modifier = Modifier.fillMaxWidth().height(54.dp),
                shape = RoundedCornerShape(14.dp),
                colors = ButtonDefaults.buttonColors(
                    containerColor = Ink,
                    contentColor = Color.White,
                    disabledContainerColor = Rule,
                    disabledContentColor = InkSoft
                )
            ) {
                when {
                    uiState.isProcessing -> {
                        CircularProgressIndicator(modifier = Modifier.size(20.dp), color = Color.White, strokeWidth = 2.dp)
                        Spacer(modifier = Modifier.width(10.dp))
                        Text("Comparing signatures…", style = MaterialTheme.typography.labelLarge)
                    }
                    uiState.canVerify -> Text("Verify signature", style = MaterialTheme.typography.labelLarge)
                    else -> {
                        val missing = total - ready
                        Text(if (missing == 1) "Add 1 more signature" else "Add $missing more signatures",
                            style = MaterialTheme.typography.labelLarge)
                    }
                }
            }
        }
    }

    uiState.cropRequest?.let { request ->
        CropDialog(request = request, onConfirm = viewModel::confirmCrop, onCancel = viewModel::cancelCrop)
    }
}

/** "2 of 4 signatures ready" with one segment per signature. */
@Composable
private fun Progress(ready: Int, total: Int) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .padding(top = 4.dp)
            .semantics(mergeDescendants = true) { contentDescription = "$ready of $total signatures ready" }
    ) {
        Text("$ready of $total signatures ready", style = MaterialTheme.typography.bodyMedium, color = InkSoft)
        Spacer(Modifier.height(8.dp))
        Row(horizontalArrangement = Arrangement.spacedBy(6.dp), modifier = Modifier.fillMaxWidth()) {
            repeat(total) { i ->
                Box(
                    modifier = Modifier
                        .weight(1f)
                        .height(5.dp)
                        .clip(RoundedCornerShape(3.dp))
                        .background(if (i < ready) Ink else Rule)
                )
            }
        }
    }
}

/**
 * Alert when the three genuine signatures do not agree with each other (one of them would be rejected by the other two):
 * a wrong photo, another person's signature, or an unusual one. Advisory: Verify still works.
 */
@Composable
private fun ReferenceCheckNote(uiState: VerificationUiState) {
    val check = uiState.referenceCheck
    val (text, color, wash) = when {
        uiState.checkingReferences -> Triple("Checking that the three genuine signatures match…", InkSoft, Sheet)
        check == null -> return
        check.consistent -> Triple("The three genuine signatures match each other.", StampGreen, StampGreenWash)
        check.mismatched.size == 1 -> Triple(
            "Genuine ${check.mismatched[0]} looks different from the other two. Make sure all three are real " +
                "signatures of the same person, or replace it. The result may be less reliable.", Caution, CautionWash)
        else -> Triple(
            "Genuine ${check.mismatched.joinToString(" and ")} look different from the others. The three signatures " +
                "may not be from the same person. Replace them before relying on the result.", Caution, CautionWash)
    }
    Surface(
        // announced by TalkBack when it appears or changes (the check finishes after the photos are added)
        modifier = Modifier.fillMaxWidth().padding(top = 2.dp).semantics { liveRegion = LiveRegionMode.Polite },
        shape = RoundedCornerShape(10.dp),
        color = wash,
        border = BorderStroke(1.dp, color.copy(alpha = 0.35f))
    ) {
        Text(text, style = MaterialTheme.typography.bodyMedium, color = color, modifier = Modifier.padding(12.dp))
    }
}

@Composable
private fun Section(title: String, subtitle: String) {
    Text(title, style = MaterialTheme.typography.titleMedium, color = Ink, modifier = Modifier.padding(top = 24.dp))
    Text(subtitle, style = MaterialTheme.typography.bodyMedium, color = InkSoft,
        modifier = Modifier.padding(top = 2.dp, bottom = 12.dp))
}
