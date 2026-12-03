package com.example.waq3ly

import android.graphics.Color
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.compose.BackHandler
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.viewModels
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.material3.Surface
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.example.waq3ly.ui.screens.ResultsScreen
import com.example.waq3ly.ui.screens.UploadScreen
import com.example.waq3ly.ui.screens.WelcomeScreen
import com.example.waq3ly.ui.theme.Paper
import com.example.waq3ly.ui.theme.WaQ3lyTheme
import com.example.waq3ly.ui.viewmodel.AppScreen
import com.example.waq3ly.ui.viewmodel.SignatureVerificationViewModel
import com.example.waq3ly.ui.viewmodel.VerificationOutcome

class MainActivity : ComponentActivity() {

    private val viewModel: SignatureVerificationViewModel by viewModels()

    override fun onCreate(savedInstanceState: Bundle?) {
        // light paper background: dark status / navigation bar icons on every Android version
        enableEdgeToEdge(
            statusBarStyle = SystemBarStyle.light(Color.TRANSPARENT, Color.TRANSPARENT),
            navigationBarStyle = SystemBarStyle.light(Color.TRANSPARENT, Color.TRANSPARENT)
        )
        super.onCreate(savedInstanceState)

        setContent {
            WaQ3lyTheme {
                Surface(modifier = Modifier.fillMaxSize(), color = Paper) {
                    SignatureVerificationApp(viewModel = viewModel)
                }
            }
        }
    }
}

@Composable
fun SignatureVerificationApp(viewModel: SignatureVerificationViewModel) {
    val uiState by viewModel.uiState.collectAsStateWithLifecycle()
    // the result screen keeps showing the last result while it fades out (the ViewModel clears it on "check another")
    val lastOutcome = remember { arrayOfNulls<VerificationOutcome>(1) }
    uiState.outcome?.let { lastOutcome[0] = it }

    BackHandler(enabled = uiState.currentScreen != AppScreen.WELCOME) {
        when (uiState.currentScreen) {
            AppScreen.RESULTS -> viewModel.resetVerification()
            AppScreen.UPLOAD -> viewModel.navigateTo(AppScreen.WELCOME)
            AppScreen.WELCOME -> Unit
        }
    }

    AnimatedContent(
        targetState = uiState.currentScreen,
        transitionSpec = { fadeIn(tween(220)) togetherWith fadeOut(tween(160)) },
        label = "screen"
    ) { screen ->
        when (screen) {
            AppScreen.WELCOME -> WelcomeScreen(onStart = { viewModel.navigateTo(AppScreen.UPLOAD) })

            AppScreen.UPLOAD -> UploadScreen(
                uiState = uiState,
                viewModel = viewModel,
                onNavigateBack = { viewModel.navigateTo(AppScreen.WELCOME) }
            )

            AppScreen.RESULTS -> ResultsScreen(
                outcome = uiState.outcome ?: lastOutcome[0],
                onCheckAnother = viewModel::resetVerification,
                onStartOver = viewModel::startOver
            )
        }
    }
}
