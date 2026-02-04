package com.example.litertlm

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.runtime.LaunchedEffect
import androidx.lifecycle.viewmodel.compose.viewModel
import com.example.litertlm.presentation.LiteRtLmScreen
import com.example.litertlm.presentation.LiteRtLmViewModel

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()

        setContent {
            val autorun = intent.getBooleanExtra("autorun", false)
            val prompt = intent.getStringExtra("prompt")

            val vm: LiteRtLmViewModel = viewModel()

            LaunchedEffect(autorun, prompt) {
                if (!prompt.isNullOrBlank()) {
                    vm.onPromptChanged(prompt)
                }
                if (autorun) {
                    vm.run()
                }
            }

            LiteRtLmScreen(viewModel = vm)
        }
    }
}
