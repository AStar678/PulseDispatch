package com.pulsedispatch.app

import android.annotation.SuppressLint
import android.os.Bundle
import android.view.View
import android.webkit.WebChromeClient
import android.webkit.WebResourceError
import android.webkit.WebResourceRequest
import android.webkit.WebSettings
import android.webkit.WebView
import android.webkit.WebViewClient
import androidx.appcompat.app.AppCompatActivity
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat

/**
 * 全屏横屏指挥大厅容器：
 * - 默认加载内置改造后的大厅页 (assets/hall/index.html)
 * - 如需连接电脑上运行的 PulseDispatch FastAPI 实时推理后端，
 *   将 USE_LIVE_FASTAPI 改为 true，并把 FASTAPI_URL 改为：
 *   - Android 模拟器访问本机：http://10.0.2.2:8000
 *   - 局域网真机/平板访问电脑：http://<电脑局域网IP>:8000
 *   （同时可将 assets/hall/index.html 覆盖到 PulseDispatch/demo/index.html）
 */
class HallActivity : AppCompatActivity() {

    companion object {
        private const val USE_LIVE_FASTAPI = false
        private const val FASTAPI_URL = "http://10.0.2.2:8000/"
        private const val LOCAL_HALL_ASSET = "file:///android_asset/hall/index.html"
    }

    private lateinit var webView: WebView

    @SuppressLint("SetJavaScriptEnabled")
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableImmersiveFullscreen()
        setContentView(R.layout.activity_hall)

        webView = findViewById(R.id.hallWebView)
        webView.setLayerType(View.LAYER_TYPE_HARDWARE, null)

        webView.settings.apply {
            javaScriptEnabled = true
            domStorageEnabled = true
            databaseEnabled = true
            useWideViewPort = true
            loadWithOverviewMode = true
            cacheMode = WebSettings.LOAD_DEFAULT
            mixedContentMode = WebSettings.MIXED_CONTENT_ALWAYS_ALLOW
            allowFileAccess = true
        }

        webView.webChromeClient = WebChromeClient()
        webView.webViewClient = object : WebViewClient() {
            override fun onReceivedError(
                view: WebView?,
                request: WebResourceRequest?,
                error: WebResourceError?
            ) {
                // 若连接电脑 FastAPI 失败，自动回退到本地离线大厅避免白屏
                if (request?.isForMainFrame == true && view?.url != LOCAL_HALL_ASSET) {
                    view?.loadUrl(LOCAL_HALL_ASSET)
                }
            }
        }

        webView.loadUrl(if (USE_LIVE_FASTAPI) FASTAPI_URL else LOCAL_HALL_ASSET)
    }

    private fun enableImmersiveFullscreen() {
        WindowCompat.setDecorFitsSystemWindows(window, false)
        val controller = WindowInsetsControllerCompat(window, window.decorView)
        controller.hide(WindowInsetsCompat.Type.systemBars())
        controller.systemBarsBehavior =
            WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
    }

    override fun onBackPressed() {
        if (this::webView.isInitialized && webView.canGoBack()) {
            webView.goBack()
        } else {
            super.onBackPressed()
        }
    }
}
