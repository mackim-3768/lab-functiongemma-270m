package com.example.litertlm.presentation

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.unit.dp

@Composable
fun LiteRtLmScreen(viewModel: LiteRtLmViewModel) {
    val state by viewModel.uiState.collectAsState()

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Text(
            text = "Model: ${state.modelPath}",
            style = MaterialTheme.typography.bodySmall,
        )

        OutlinedTextField(
            value = state.prompt,
            onValueChange = viewModel::onPromptChanged,
            label = { Text("User Prompt") },
            modifier = Modifier.fillMaxWidth(),
            keyboardOptions = KeyboardOptions.Default.copy(imeAction = ImeAction.Default),
            minLines = 3,
        )

        Button(
            onClick = viewModel::run,
            enabled = !state.isLoading,
            modifier = Modifier.fillMaxWidth(),
        ) {
            Text("Run")
        }

        if (state.isLoading) {
            CircularProgressIndicator()
        }

        if (state.error.isNotBlank()) {
            Text(
                text = "Error: ${state.error}",
                color = MaterialTheme.colorScheme.error,
            )
        }

        Text("Model Output", style = MaterialTheme.typography.titleMedium)
        Text(text = state.output.ifBlank { "(empty)" })

        Text("Tool Call JSON", style = MaterialTheme.typography.titleMedium)
        Text(text = state.toolCallJson.ifBlank { "(empty)" })
    }
}
