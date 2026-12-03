package com.example.waq3ly.ui.viewmodel

import android.app.Application
import android.graphics.Bitmap
import android.net.Uri
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.SavedStateHandle
import androidx.lifecycle.viewModelScope
import com.example.waq3ly.ml.BitmapUtils
import com.example.waq3ly.ml.CropRect
import com.example.waq3ly.ml.ModelConfig
import com.example.waq3ly.ml.ReferenceCheck
import com.example.waq3ly.ml.SignatureScoring
import com.example.waq3ly.ml.SignaturePreprocessor
import com.example.waq3ly.ml.SignatureVerifier
import com.example.waq3ly.ml.VerificationResult
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Deferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.Job
import kotlinx.coroutines.async
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.concurrent.atomic.AtomicLong

enum class SignatureSlot(val title: String) {
    REF_1("Genuine 1"), REF_2("Genuine 2"), REF_3("Genuine 3"), TEST("Signature to check")
}

enum class AppScreen { WELCOME, UPLOAD, RESULTS }

/**
 * One picked image. Only small bitmaps and the 128x256 model canvas are kept; the decoded photo is dropped.
 * [version] changes whenever the slot content changes (used to cache the reference enrollment).
 */
data class SlotState(
    val label: String? = null,
    val thumbnail: Bitmap? = null,
    val canvas: IntArray? = null,
    val canvasPreview: Bitmap? = null,
    val isLoading: Boolean = false,
    val error: String? = null,
    /** Image quality hint; the image is still usable. */
    val warning: String? = null,
    val version: Long = 0,
    /** Where the image came from (to crop it again) and the user's crop as fractions of the image. */
    val source: Uri? = null,
    val roi: CropRect? = null
) {
    val isReady: Boolean get() = canvas != null && error == null && !isLoading
    val isEmpty: Boolean get() = thumbnail == null && !isLoading && error == null
}

/** The crop screen: [image] is a display-size copy of the photo, [initial] the starting box (fractions). */
data class CropRequest(val slot: SignatureSlot, val image: Bitmap, val initial: CropRect)

data class VerificationOutcome(
    val result: VerificationResult,
    val referencePreviews: List<Bitmap>,
    val testPreview: Bitmap,
    /** Whether the three genuine references agreed with each other when this result was computed. */
    val referenceCheck: ReferenceCheck? = null
)

data class VerificationUiState(
    val currentScreen: AppScreen = AppScreen.WELCOME,
    val slots: Map<SignatureSlot, SlotState> = SignatureSlot.entries.associateWith { SlotState() },
    val isProcessing: Boolean = false,
    val outcome: VerificationOutcome? = null,
    val errorMessage: String? = null,
    val cropRequest: CropRequest? = null,
    /** Do the three genuine references agree? Null until all three are ready and checked. */
    val referenceCheck: ReferenceCheck? = null,
    val checkingReferences: Boolean = false
) {
    fun slot(s: SignatureSlot): SlotState = slots.getValue(s)
    val canVerify: Boolean get() = !isProcessing && slots.values.all { it.isReady }
    val hasAnyImage: Boolean get() = slots.values.any { !it.isEmpty }
}

/**
 * Largest enlargement of the signature into the 128x256 canvas that is still accepted. Training images were always
 * shrunk (< 1); typical phone photos measure 0.6-0.9; a signature filling ~12 % of a 12 MP photo needs ~3.1 and broke
 * the decision in testing (tools/make_camera_fixtures.py).
 */
const val MAX_UPSCALE = 1.5

private val REF_SLOTS = listOf(SignatureSlot.REF_1, SignatureSlot.REF_2, SignatureSlot.REF_3)
private const val KEY_SCREEN = "screen"
private const val TOO_LARGE = "This image is too large to process. Use a smaller photo or a screenshot of it."
private fun keyUri(slot: SignatureSlot) = "slot_${slot.name}_uri"
private fun keyRoi(slot: SignatureSlot) = "slot_${slot.name}_roi"

/**
 * [savedState] survives Android killing the app (common while the camera app is open on low-memory phones): the current
 * screen and each slot's photo + crop are stored there and the slots are rebuilt on restart.
 */
class SignatureVerificationViewModel(
    application: Application,
    private val savedState: SavedStateHandle
) : AndroidViewModel(application) {

    private val _uiState = MutableStateFlow(VerificationUiState())
    val uiState: StateFlow<VerificationUiState> = _uiState.asStateFlow()

    private val config: ModelConfig by lazy { ModelConfig.load(application) }
    private val preprocessor by lazy { SignaturePreprocessor(config.preprocessing, config.inputHeight, config.inputWidth) }

    /** Model loading starts immediately so the first "Verify" tap does not pay for it. */
    private val verifier: Deferred<SignatureVerifier> =
        viewModelScope.async(Dispatchers.Default) { SignatureVerifier(application, config) }

    private val versions = AtomicLong(0)
    private val loadJobs = mutableMapOf<SignatureSlot, Job>()
    private var verifyJob: Job? = null
    private var cachedEnrollment: Pair<List<Long>, SignatureVerifier.Enrollment>? = null

    /** Photo waiting on the crop screen; [previous] is restored if the user cancels. */
    private class PendingCrop(val slot: SignatureSlot, val uri: Uri, val label: String, val bitmap: Bitmap,
                              val previous: SlotState)
    private var pendingCrop: PendingCrop? = null

    // reference check state (declared before init{} so restore() can never see them uninitialized)
    private var refCheckJob: Job? = null
    private var checkedRefKey: List<Long>? = null
    private var pendingRefKey: List<Long>? = null

    init {
        // the app was restarted by Android (e.g. while the camera was open): bring back the screen and the photos
        savedState.get<String>(KEY_SCREEN)?.let { name ->
            val screen = runCatching { AppScreen.valueOf(name) }.getOrNull()
            // the result itself is not stored: a restored session continues on the upload screen
            if (screen != null) _uiState.update { it.copy(currentScreen = if (screen == AppScreen.RESULTS) AppScreen.UPLOAD else screen) }
        }
        for (slot in SignatureSlot.entries) {
            val uri = savedState.get<Uri>(keyUri(slot)) ?: continue
            val r = savedState.get<DoubleArray>(keyRoi(slot))
            restore(slot, uri, if (r != null && r.size == 4) CropRect(r[0], r[1], r[2], r[3]) else CropRect.FULL)
        }
    }

    /**
     * When all three references are ready, embeds them (the enrollment is cached, so Verify is faster afterwards) and
     * checks that they agree with each other. Called after every slot change.
     */
    private fun checkReferencesIfReady() {
        val refs = REF_SLOTS.map { _uiState.value.slot(it) }
        val key = refs.map { it.version }
        if (!refs.all { it.isReady }) {
            refCheckJob?.cancel()
            checkedRefKey = null
            if (_uiState.value.referenceCheck != null || _uiState.value.checkingReferences)
                _uiState.update { it.copy(referenceCheck = null, checkingReferences = false) }
            return
        }
        if (key == checkedRefKey || (refCheckJob?.isActive == true && pendingRefKey == key)) return
        refCheckJob?.cancel()
        pendingRefKey = key
        _uiState.update { it.copy(checkingReferences = true, referenceCheck = null) }
        refCheckJob = viewModelScope.launch {
            try {
                val v = verifier.await()
                val enrollment = cachedEnrollment?.takeIf { it.first == key }?.second
                    ?: v.enroll(refs.map { it.canvas!! }).also { cachedEnrollment = key to it }
                val check = SignatureScoring.checkReferences(enrollment.embeddings, v.config)
                if (REF_SLOTS.map { _uiState.value.slot(it).version } == key) {
                    checkedRefKey = key
                    _uiState.update { it.copy(referenceCheck = check, checkingReferences = false) }
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                checkedRefKey = key                                       // do not retry the same references forever
                _uiState.update { it.copy(checkingReferences = false) }   // the check is advisory: Verify still works
            } catch (e: OutOfMemoryError) {
                checkedRefKey = key
                _uiState.update { it.copy(checkingReferences = false) }
            }
        }
    }

    /** Stores what is needed to rebuild the session after Android kills the app, and re-checks the references. */
    private fun persist() {
        checkReferencesIfReady()
        val s = _uiState.value
        savedState[KEY_SCREEN] = s.currentScreen.name
        for (slot in SignatureSlot.entries) {
            val st = s.slot(slot)
            val roi = st.roi
            if (st.source != null && roi != null && st.error == null) {
                savedState[keyUri(slot)] = st.source
                savedState[keyRoi(slot)] = doubleArrayOf(roi.left, roi.top, roi.right, roi.bottom)
            } else {
                savedState.remove<Uri>(keyUri(slot))
                savedState.remove<DoubleArray>(keyRoi(slot))
            }
        }
    }

    /** Re-decodes a stored photo and processes it with its stored crop (no crop screen). */
    private fun restore(slot: SignatureSlot, uri: Uri, roi: CropRect) {
        val label = uri.lastPathSegment ?: "Selected image"
        val version = versions.incrementAndGet()
        updateSlot(slot) { SlotState(label = label, isLoading = true, version = version, source = uri, roi = roi) }
        val resolver = getApplication<Application>().contentResolver
        loadJobs[slot] = viewModelScope.launch {
            val bitmap = try {
                withContext(Dispatchers.Default) { BitmapUtils.decodeSampled({ resolver.openInputStream(uri) }) }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                null
            } catch (e: OutOfMemoryError) {
                null
            }
            if (bitmap == null) {
                updateSlot(slot) {
                    if (it.version == version) SlotState(label = label, version = version,
                        error = "This photo could not be opened again. Add it again.") else it
                }
                persist()
                return@launch
            }
            if (_uiState.value.slot(slot).version != version) return@launch   // replaced meanwhile
            loadJobs.remove(slot)                                              // process() starts its own job
            process(slot, label, uri, bitmap, roi)
        }
    }

    fun navigateTo(screen: AppScreen) {
        _uiState.update { it.copy(currentScreen = screen, errorMessage = null) }
        persist()
    }

    private fun updateSlot(slot: SignatureSlot, f: (SlotState) -> SlotState) =
        _uiState.update { it.copy(slots = it.slots + (slot to f(it.slot(slot)))) }

    /** A picked or captured photo: decode it, then let the user crop it to the signature (crop screen). */
    fun setImage(slot: SignatureSlot, uri: Uri) =
        prepareCrop(slot, uri, uri.lastPathSegment ?: "Selected image", initial = null)

    /** Opens the crop screen again for the slot's photo, starting from the current crop. */
    fun recrop(slot: SignatureSlot) {
        val s = _uiState.value.slot(slot)
        val uri = s.source ?: return
        prepareCrop(slot, uri, s.label ?: "Selected image", initial = s.roi)
    }

    private fun prepareCrop(slot: SignatureSlot, uri: Uri, label: String, initial: CropRect?) {
        cancelCrop()
        loadJobs[slot]?.cancel()
        val current = _uiState.value.slot(slot)
        val previous = if (current.isLoading) SlotState(version = versions.incrementAndGet()) else current
        val version = versions.incrementAndGet()
        updateSlot(slot) { SlotState(label = label, isLoading = true, version = version) }
        checkReferencesIfReady()                       // the slot is loading: no stale reference check on screen
        val resolver = getApplication<Application>().contentResolver
        loadJobs[slot] = viewModelScope.launch {
            try {
                val prepared = withContext(Dispatchers.Default) {
                    val bitmap = BitmapUtils.decodeSampled({ resolver.openInputStream(uri) })
                        ?: return@withContext null
                    // start from the box the automatic detection finds (the whole photo if it finds nothing)
                    val start = initial ?: BitmapUtils.signatureRect(
                        preprocessor.preprocessArgb(BitmapUtils.argbPixels(bitmap), bitmap.width, bitmap.height))
                    Triple(bitmap, BitmapUtils.thumbnail(bitmap, 1600), start)
                }
                if (prepared == null) {
                    updateSlot(slot) {
                        if (it.version == version) SlotState(label = label, error = "Could not read this image.", version = version)
                        else it
                    }
                    persist()
                    return@launch
                }
                val (bitmap, display, start) = prepared
                pendingCrop = PendingCrop(slot, uri, label, bitmap, previous)
                _uiState.update { it.copy(cropRequest = CropRequest(slot, display, start)) }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                updateSlot(slot) {
                    if (it.version == version) SlotState(label = label, version = version,
                        error = "Failed to load image: ${e.localizedMessage ?: e.javaClass.simpleName}") else it
                }
                persist()
            } catch (e: OutOfMemoryError) {
                updateSlot(slot) {
                    if (it.version == version) SlotState(label = label, version = version, error = TOO_LARGE) else it
                }
                persist()
            }
        }
    }

    /** The user confirmed the crop: only ink inside [rect] is used. */
    fun confirmCrop(rect: CropRect) {
        val p = pendingCrop ?: return
        pendingCrop = null
        _uiState.update { it.copy(cropRequest = null) }
        process(p.slot, p.label, p.uri, p.bitmap, rect)
    }

    /** The user left the crop screen: the slot goes back to what it showed before. */
    fun cancelCrop() {
        val p = pendingCrop ?: return
        pendingCrop = null
        _uiState.update { it.copy(cropRequest = null, slots = it.slots + (p.slot to p.previous)) }
        persist()
    }

    private fun process(slot: SignatureSlot, label: String, uri: Uri, bitmap: Bitmap, roi: CropRect) {
        loadJobs[slot]?.cancel()
        val version = versions.incrementAndGet()
        updateSlot(slot) { SlotState(label = label, isLoading = true, version = version, source = uri, roi = roi) }
        persist()
        loadJobs[slot] = viewModelScope.launch {
            val state = try {
                withContext(Dispatchers.Default) {
                    // Crop first: the model input is made from the crop at the decoded photo's resolution, so a signature
                    // covering part of the photo keeps its thin strokes instead of being shrunk with the whole photo to
                    // the 800 px working size (where the median filter erased them).
                    val src = BitmapUtils.crop(bitmap, roi)
                    val pre = preprocessor.preprocessArgb(BitmapUtils.argbPixels(src), src.width, src.height)
                    val thumb = BitmapUtils.thumbnail(BitmapUtils.cropToSignature(src, pre))   // auto-cropped for display
                    val preview = BitmapUtils.canvasPreview(pre.canvas, preprocessor.outWidth, preprocessor.outHeight)
                    val base = SlotState(label = label, thumbnail = thumb, version = version, source = uri, roi = roi)
                    when {
                        !pre.hasInk -> base.copy(
                            error = "No signature found in the selected area. Use a photo of dark ink on light paper.")
                        // Too few pixels on the signature: the model would see blurred blobs (a 3x-enlarged genuine
                        // signature scored worse than another writer in testing), so ask for a retake instead of deciding.
                        pre.upscale > MAX_UPSCALE -> base.copy(canvasPreview = preview,
                            error = "The signature is too small in this photo. Retake it closer so the signature fills most of the frame.")
                        else -> base.copy(canvas = pre.canvas, canvasPreview = preview, warning = qualityWarning(pre))
                    }
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                SlotState(label = label, error = "Failed to load image: ${e.localizedMessage ?: e.javaClass.simpleName}",
                    version = version, source = uri, roi = roi)
            } catch (e: OutOfMemoryError) {
                SlotState(label = label, error = TOO_LARGE, version = version, source = uri, roi = roi)
            }
            updateSlot(slot) { current -> if (current.version == version) state else current }
            persist()
        }
    }

    /** Photo-quality hints (the image is still used; the user is told how to get a more reliable result). */
    private fun qualityWarning(pre: SignaturePreprocessor.Result): String? = when {
        pre.upscale > 1.0 ->
            "The signature is rather small in this photo. Move closer so it fills most of the frame for a reliable result."
        pre.inkFraction > 0.3 ->
            "Large dark areas were detected (shadow or background?). Use plain white paper and even light."
        else -> null
    }

    fun removeImage(slot: SignatureSlot) {
        if (pendingCrop?.slot == slot) {
            pendingCrop = null
            _uiState.update { it.copy(cropRequest = null) }
        }
        loadJobs[slot]?.cancel()
        updateSlot(slot) { SlotState(version = versions.incrementAndGet()) }
        persist()
    }

    fun verifySignatures() {
        val state = _uiState.value
        if (!state.canVerify || verifyJob?.isActive == true) return
        val refs = listOf(SignatureSlot.REF_1, SignatureSlot.REF_2, SignatureSlot.REF_3).map { state.slot(it) }
        val test = state.slot(SignatureSlot.TEST)
        val allVersions = SignatureSlot.entries.map { state.slot(it).version }

        _uiState.update { it.copy(isProcessing = true, errorMessage = null) }
        verifyJob = viewModelScope.launch {
            try {
                val v = verifier.await()
                val key = refs.map { it.version }
                val enrollment = cachedEnrollment?.takeIf { it.first == key }?.second
                    ?: v.enroll(refs.map { it.canvas!! }).also { cachedEnrollment = key to it }
                val result = v.verify(enrollment, test.canvas!!)
                val outcome = VerificationOutcome(result, refs.map { it.canvasPreview!! }, test.canvasPreview!!,
                    referenceCheck = SignatureScoring.checkReferences(enrollment.embeddings, v.config))
                if (SignatureSlot.entries.map { _uiState.value.slot(it).version } != allVersions) {
                    // a photo changed meanwhile: no stale result, but say why nothing happened
                    _uiState.update { it.copy(isProcessing = false,
                        errorMessage = "A photo changed while comparing. Tap Verify again.") }
                    return@launch
                }
                _uiState.update { it.copy(isProcessing = false, outcome = outcome, currentScreen = AppScreen.RESULTS) }
                persist()
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                _uiState.update {
                    it.copy(isProcessing = false,
                        errorMessage = "Verification failed: ${e.localizedMessage ?: e.javaClass.simpleName}")
                }
            } catch (e: OutOfMemoryError) {
                _uiState.update { it.copy(isProcessing = false, errorMessage = "Verification failed: not enough memory.") }
            }
        }
    }

    /** Back to the upload screen keeping the photos (e.g. to check another signature against the same references). */
    fun resetVerification() {
        _uiState.update { it.copy(currentScreen = AppScreen.UPLOAD, outcome = null, errorMessage = null) }
        persist()
    }

    fun clearAll() = clearTo(AppScreen.UPLOAD)

    /** Removes every photo and returns to the welcome screen. */
    fun startOver() = clearTo(AppScreen.WELCOME)

    private fun clearTo(screen: AppScreen) {
        loadJobs.values.forEach { it.cancel() }
        loadJobs.clear()
        verifyJob?.cancel()
        refCheckJob?.cancel()
        checkedRefKey = null
        cachedEnrollment = null
        pendingCrop = null
        _uiState.update { VerificationUiState(currentScreen = screen) }
        persist()
    }

    @OptIn(ExperimentalCoroutinesApi::class)
    override fun onCleared() {
        super.onCleared()
        if (verifier.isCompleted && !verifier.isCancelled) runCatching { verifier.getCompleted().close() }
    }
}
