package com.example.litertlm.presentation

data class LiteRtLmUiState(
    val modelPath: String = "",
    val prompt: String = "Call respond_json with ok=true and message=\"hello\". Return only one function call.",
    val output: String = "",
    val toolCallJson: String = "",
    val isLoading: Boolean = false,
    val error: String = "",
)
