package com.example.litertlm.presentation

import android.app.Application
import android.util.Log
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.example.litertlm.data.LiteRtLmRepository
import com.example.litertlm.data.LiteRtLmRepositoryImpl
import com.example.litertlm.domain.RespondJsonToolSet
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.catch
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch

class LiteRtLmViewModel(app: Application) : AndroidViewModel(app) {
    private val tag = "LiteRTLM"

    private val _uiState = MutableStateFlow(LiteRtLmUiState())
    val uiState: StateFlow<LiteRtLmUiState> = _uiState.asStateFlow()

    private val repository: LiteRtLmRepository

    init {
        val modelFile = app.filesDir.resolve("model.litertlm")
        val modelPath = modelFile.absolutePath

        val toolSet = RespondJsonToolSet { paramsJson ->
            Log.d(tag, "Tool called: respondJson params=$paramsJson")
            _uiState.update { it.copy(toolCallJson = paramsJson) }
        }

        repository = LiteRtLmRepositoryImpl(app = app, toolSet = toolSet)
        _uiState.update { it.copy(modelPath = modelPath) }
    }

    fun onPromptChanged(newPrompt: String) {
        _uiState.update { it.copy(prompt = newPrompt) }
    }

    fun clearOutput() {
        _uiState.update { it.copy(output = "", toolCallJson = "", error = "") }
    }

    fun run() {
        val prompt = _uiState.value.prompt
        val modelPath = _uiState.value.modelPath

        clearOutput()

        if (modelPath.isBlank()) {
            _uiState.update { it.copy(error = "Model path is empty") }
            return
        }

        viewModelScope.launch(Dispatchers.IO) {
            Log.d(tag, "run: modelPath=$modelPath")
            Log.d(tag, "run: prompt=$prompt")
            _uiState.update { it.copy(isLoading = true, error = "") }

            repository.generate(modelPath = modelPath, prompt = prompt)
                .catch { e ->
                    Log.e(tag, "generate failed", e)
                    _uiState.update { it.copy(isLoading = false, error = e.message.orEmpty()) }
                }
                .collect { chunk ->
                    Log.d(tag, "chunk=${chunk.take(80)}")
                    _uiState.update { it.copy(output = it.output + chunk) }
                }

            _uiState.update { it.copy(isLoading = false) }
        }
    }

    override fun onCleared() {
        super.onCleared()
        repository.close()
    }
}
