package com.example.litertlm.data

import kotlinx.coroutines.flow.Flow

interface LiteRtLmRepository {
    fun generate(modelPath: String, prompt: String): Flow<String>
    fun close()
}
