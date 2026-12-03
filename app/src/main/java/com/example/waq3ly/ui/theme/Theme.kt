package com.example.waq3ly.ui.theme

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color

private val ColorScheme = lightColorScheme(
    primary = Ink,
    onPrimary = Color.White,
    primaryContainer = InkWash,
    onPrimaryContainer = Ink,
    secondary = InkSoft,
    onSecondary = Color.White,
    background = Paper,
    onBackground = Ink,
    surface = Sheet,
    onSurface = Ink,
    surfaceVariant = Paper,
    onSurfaceVariant = InkSoft,
    outline = Rule,
    error = StampRed,
    onError = Color.White
)

/** Light "paper and ink" theme. System bar icons are set dark in MainActivity (enableEdgeToEdge). */
@Composable
fun WaQ3lyTheme(content: @Composable () -> Unit) {
    MaterialTheme(colorScheme = ColorScheme, typography = Typography, content = content)
}
