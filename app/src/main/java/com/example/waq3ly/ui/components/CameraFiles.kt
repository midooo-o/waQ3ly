package com.example.waq3ly.ui.components

import android.content.Context
import android.net.Uri
import androidx.core.content.FileProvider
import java.io.File

/** Where the camera app writes full-resolution photos: the app's private cache (see res/xml/file_paths.xml). */
object CameraFiles {
    private const val DIR = "camera"

    /** One file per signature slot, so photos never pile up; the slot is re-processed right after capture. */
    fun photoUri(context: Context, slotKey: String): Uri {
        val dir = File(context.cacheDir, DIR).apply { mkdirs() }
        val file = File(dir, "photo_$slotKey.jpg")
        return FileProvider.getUriForFile(context, "${context.packageName}.fileprovider", file)
    }
}
