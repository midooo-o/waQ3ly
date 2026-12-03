package com.example.waq3ly.ui.theme

import androidx.compose.ui.graphics.Color

// Paper and ink: the app looks like the document it checks. Signatures are dark ink on light paper,
// the verdict is a rubber stamp.

val Paper = Color(0xFFF1F4F2)          // cheque paper (cool, slightly green) - screen background
val Sheet = Color(0xFFFFFFFF)          // signature surfaces and cards
val Ink = Color(0xFF14213D)            // primary text and primary actions (navy ink)
val InkSoft = Color(0xFF4A5568)        // secondary text (>= 7:1 on Paper)
val InkFaint = Color(0xFF6B7484)       // hints, captions (>= 4.5:1 on Paper)
val Rule = Color(0xFFD3DAD6)           // borders and dividers
val InkWash = Color(0xFFE4E9F2)        // tint of the signature being checked

val StampGreen = Color(0xFF1E7B4E)     // ACCEPTED
val StampGreenWash = Color(0xFFE2F1E8)
val StampRed = Color(0xFFB3261E)       // REJECTED, errors
val StampRedWash = Color(0xFFF8E5E3)
val Caution = Color(0xFF7A5100)        // photo-quality hints
val CautionWash = Color(0xFFFBF0D9)

val Darkroom = Color(0xFF101418)       // crop screen: the photo is the focus
