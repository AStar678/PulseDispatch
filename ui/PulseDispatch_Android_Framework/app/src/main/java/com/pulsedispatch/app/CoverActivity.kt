package com.pulsedispatch.app

import android.content.Intent
import android.os.Bundle
import android.widget.Button
import androidx.appcompat.app.AppCompatActivity

/**
 * 封面占位 Activity：
 * 如你本地已有封面页，无需改动封面，只需在原封面的“进入大厅”点击事件里调用：
 * startActivity(Intent(this, HallActivity::class.java))
 */
class CoverActivity : AppCompatActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_cover)

        findViewById<Button>(R.id.btnEnterHall).setOnClickListener {
            startActivity(Intent(this, HallActivity::class.java))
        }
    }
}
